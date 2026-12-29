// The VST3 plugin: applies one of three networks to every channel.
#include "Cleaner96.h"
#include "Emphasis.h"
#include "Pictures.h"
#include "ProQ.h"
#include "Reaper.h"
#include "Transients.h"
#include <BinaryData.h>
#include <juce_audio_utils/juce_audio_utils.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

class Plugin final : public juce::AudioProcessor
{
public:
    Plugin()
        : AudioProcessor (BusesProperties().withInput ("Input", juce::AudioChannelSet::stereo())
                                           .withOutput ("Output", juce::AudioChannelSet::stereo()))
    {
        static_assert (BinaryData::network_binSize == Network::numWeights * 4);
        static_assert (BinaryData::gentle_binSize == Network::numWeights * 4);
        static_assert (BinaryData::gentler_binSize == Network::numWeights * 4);
        std::memcpy (weights[0].data(), BinaryData::network_bin, sizeof weights[0]);
        std::memcpy (weights[1].data(), BinaryData::gentle_bin, sizeof weights[1]);
        std::memcpy (weights[2].data(), BinaryData::gentler_bin, sizeof weights[2]);
        addParameter (bypass = new juce::AudioParameterBool ({ "bypass", 1 }, "Bypass", false));
        addParameter (listen = new juce::AudioParameterBool ({ "listen", 1 }, "Delta", false,
            juce::AudioParameterBoolAttributes().withStringFromValueFunction ([this] (bool on, int)
            {
                return juce::String (inReaper.searching ? Reaper::mark : on ? "On" : "Off");
            })));
        addParameter (mode = new juce::AudioParameterChoice ({ "mode", 1 }, "Mode", { "Normal", "Gentle", "Gentler" }, 0));
        addParameter (strength = new juce::AudioParameterFloat ({ "strength", 1 }, "Strength",
            juce::NormalisableRange<float> (0.0f, 100.0f, 1.0f), 100.0f,
            juce::AudioParameterFloatAttributes().withLabel ("%")));
        addParameter (pause = new juce::AudioParameterFloat ({ "pause", 1 }, "Pause threshold",
            juce::NormalisableRange<float> (-60.0f, -10.0f, 1.0f), -30.0f,
            juce::AudioParameterFloatAttributes().withLabel ("dB")));
        juce::NormalisableRange<float> hertz (30.0f, 20000.0f, 1.0f);
        hertz.setSkewForCentre (775.0f);
        addParameter (low = new juce::AudioParameterFloat ({ "low", 1 }, "Low limit", hertz, 30.0f,
            juce::AudioParameterFloatAttributes().withLabel ("Hz")));
        addParameter (high = new juce::AudioParameterFloat ({ "high", 1 }, "High limit", hertz, 20000.0f,
            juce::AudioParameterFloatAttributes().withLabel ("Hz")));
        addParameter (attack = new juce::AudioParameterFloat ({ "attack", 1 }, "Attack",
            juce::NormalisableRange<float> (0.0f, 50.0f, 1.0f), 0.0f,
            juce::AudioParameterFloatAttributes().withLabel ("ms")));
        addParameter (freeze = new juce::AudioParameterBool ({ "freeze", 1 }, "Freeze", false));
        addParameter (emphasisGain = new juce::AudioParameterFloat ({ "emphasis_gain", 1 }, "Emphasis gain",
            juce::NormalisableRange<float> (0.0f, 10.0f, 0.1f), 0.0f,
            juce::AudioParameterFloatAttributes().withLabel ("dB")));
        addParameter (emphasisFrequency = new juce::AudioParameterFloat ({ "emphasis_frequency", 1 }, "Emphasis frequency", hertz, 1000.0f,
            juce::AudioParameterFloatAttributes().withLabel ("Hz")));
        juce::NormalisableRange<float> width (0.3f, 20.0f, 0.01f);
        width.setSkewForCentre (2.5f);
        addParameter (emphasisQ = new juce::AudioParameterFloat ({ "emphasis_q", 1 }, "Emphasis Q", width, 1.0f));
    }

    void prepareToPlay (double rate, int) override
    {
        const bool doubled = std::abs (rate - 96000.0) < 1.0;
        works = doubled || std::abs (rate - 48000.0) < 1.0;
        channels.clear();
        numChannels = juce::jmin (2, getTotalNumInputChannels());
        if (works)
            for (int c = 0; c < numChannels; ++c)
            {
                auto& r = reductions[(size_t) c];
                if (doubled)
                    channels.push_back (std::make_unique<Channel<Cleaner96>> (weights, r));
                else
                    channels.push_back (std::make_unique<Channel<Cleaner>> (weights, r));
            }
        if (works)
            transients.prepare (rate, doubled ? Cleaner96::delay : Cleaner::delay);
        samplesPerMs = (float) (rate / 1000.0);
        setLatencySamples (doubled ? Cleaner96::delay : works ? Cleaner::delay : 0);
    }

    void releaseResources() override {}

    void reset() override
    {
        for (auto& c : channels)
            c->reset();
        if (works)
            transients.reset();
    }

    using AudioProcessor::processBlock;
    using AudioProcessor::processBlockBypassed;

    void processBlock (juce::AudioBuffer<float>& audio, juce::MidiBuffer&) override
    {
        process (audio, bypass->get());
    }

    void processBlockBypassed (juce::AudioBuffer<float>& audio, juce::MidiBuffer&) override
    {
        process (audio, true);
    }

    bool isBusesLayoutSupported (const BusesLayout& layout) const override
    {
        const auto in = layout.getMainInputChannelSet();
        return in == layout.getMainOutputChannelSet()
            && (in == juce::AudioChannelSet::mono() || in == juce::AudioChannelSet::stereo());
    }

    juce::AudioProcessorParameter* getBypassParameter() const override { return bypass; }
    // "Delta" is not saved, so a project never opens or renders with it by accident.
    void getStateInformation (juce::MemoryBlock& state) override
    {
        juce::MemoryOutputStream out (state, false);
        out.writeBool (bypass->get());
        out.writeFloat (100.0f);  // the place of Mix, which older versions had
        out.writeFloat (strength->get());
        out.writeByte ((char) mode->getIndex());
        out.writeFloat (pause->get());
        out.writeFloat (low->get());
        out.writeFloat (high->get());
        out.writeFloat (attack->get());
        out.writeBool (freeze->get());
        if (freeze->get())  // the frozen reduction too, or the project would sound different later
            for (auto& r : reductions)
            {
                out.writeBool (r.holding);
                for (auto& gain : r.held)
                    out.writeFloat (gain);
            }
        out.writeInt (windowWidth);
        out.writeInt (windowHeight);
        for (auto* p : { emphasisGain, emphasisFrequency, emphasisQ })
            out.writeFloat (p->get());
    }
    void setStateInformation (const void* data, int size) override
    {
        juce::MemoryInputStream in (data, (size_t) juce::jmax (0, size), false);
        if (size >= 1)
            *bypass = in.readBool();
        if (size >= 5)
            in.readFloat();  // Mix, which older versions had
        *strength = size >= 9 ? in.readFloat() : 100.0f;
        const int network = size >= 10 ? in.readByte() : 0;
        *mode = network == 1 || network == 2 ? network : 0;
        *pause = size >= 14 ? in.readFloat() : -30.0f;
        *low = size >= 18 ? in.readFloat() : 30.0f;
        *high = size >= 22 ? in.readFloat() : 20000.0f;
        *attack = size >= 26 ? in.readFloat() : 0.0f;
        *freeze = size >= 27 && in.readBool();
        if (freeze->get())
            readFrozen (in);
        if (in.getNumBytesRemaining() >= 8)
        {
            windowWidth = in.readInt();
            // Versions before 0.5.0 had no emphasis, so their windows were lower.
            windowHeight = in.readInt() + (in.getNumBytesRemaining() >= 12 ? 0 : emphasisHeight);
        }
        const bool complete = in.getNumBytesRemaining() >= 12;
        *emphasisGain = complete ? in.readFloat() : 0.0f;
        *emphasisFrequency = complete ? in.readFloat() : 1000.0f;
        *emphasisQ = complete ? in.readFloat() : 1.0f;
    }
    void readFrozen (juce::MemoryInputStream& in)
    {
        const juce::ScopedLock noAudio (getCallbackLock());
        const bool complete = in.getNumBytesRemaining() >= 2 * (1 + 4 * Reduction::bins);
        for (auto& r : reductions)
        {
            const bool held = complete && in.readBool();
            if (complete)
                for (auto& gain : r.held)
                {
                    const float g = in.readFloat();
                    gain = std::isfinite (g) ? juce::jlimit (0.001f, 1.0f, g) : 1.0f;
                }
            r.holding = held;
        }
    }

    void updateTrackProperties (const TrackProperties& track) override
    {
        const juce::ScopedLock lock (trackLock);
        trackName = track.name.value_or (juce::String());
    }
    juce::String getTrackName() const
    {
        const juce::ScopedLock lock (trackLock);
        return trackName;
    }

    // The frozen reduction as you hear it: with Strength and the limits.
    Curve frozenCurve() const
    {
        Curve curve {};
        const int count = numChannels;
        int held = 0;
        for (int c = 0; c < count; ++c)
            if (reductions[(size_t) c].holding)
            {
                ++held;
                for (int b = 0; b < Reduction::bins; ++b)
                {
                    const float amount = strength->get() / 100.0f * partInRange ((float) b * 48000.0f / 2048.0f, low->get(), high->get());
                    const float gain = std::pow (reductions[(size_t) c].held[b].load(), amount);
                    curve[(size_t) b] -= 20.0f * std::log10 (juce::jmax (0.001f, gain));
                }
            }
        for (auto& db : curve)
            db /= (float) juce::jmax (1, held);
        return curve;
    }

    const juce::String getName() const override { return "De-Staticer"; }
    double getTailLengthSeconds() const override { return Cleaner::delay / 48000.0; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;
    juce::VST3ClientExtensions* getVST3ClientExtensions() override { return &inReaper; }

    Reaper inReaper;

    juce::AudioParameterBool* bypass = nullptr;
    juce::AudioParameterBool* listen = nullptr;
    juce::AudioParameterChoice* mode = nullptr;
    juce::AudioParameterFloat* strength = nullptr;
    juce::AudioParameterFloat* pause = nullptr;
    juce::AudioParameterFloat* low = nullptr;
    juce::AudioParameterFloat* high = nullptr;
    juce::AudioParameterFloat* attack = nullptr;
    juce::AudioParameterBool* freeze = nullptr;
    juce::AudioParameterFloat* emphasisGain = nullptr;
    juce::AudioParameterFloat* emphasisFrequency = nullptr;
    juce::AudioParameterFloat* emphasisQ = nullptr;
    static constexpr int emphasisHeight = 134;  // of its part of the window
    std::atomic<bool> works { true };
    std::atomic<int> windowWidth { 680 }, windowHeight { 578 + emphasisHeight };

    // For the window. The frozen reduction lives here too, so it survives a stop of the DAW.
    std::array<Reduction, 2> reductions;
    std::atomic<int> numChannels { 2 };
    std::atomic<float> emphasisPeak { 0.0f };  // the highest since the window looked, 1 is 0 dB
    std::atomic<bool> letThrough { false };  // the start of a note passed without reduction

private:
    using Weights = std::array<std::array<float, Network::numWeights>, 3>;  // normal, gentle and gentler

    struct Settings
    {
        float wet, strength, pause, low, high;
        bool listening, freeze;
        int network;
        Bell emphasis;
    };

    void process (juce::AudioBuffer<float>& audio, bool bypassed)
    {
        const juce::ScopedNoDenormals noDenormals;
        if (channels.empty())
            return;
        const Settings settings { bypassed ? 0.0f : 1.0f, strength->get() / 100.0f, pause->get(),
                                  low->get(), high->get(), listen->get() && ! bypassed, freeze->get(), mode->getIndex(),
                                  { emphasisGain->get(), emphasisFrequency->get(), emphasisQ->get() } };
        const int hold = juce::roundToInt (attack->get() * samplesPerMs);
        const int count = juce::jmin (audio.getNumChannels(), (int) channels.size());
        std::array<float, piece> gates;
        for (int start = 0; start < audio.getNumSamples(); start += piece)
        {
            const int n = juce::jmin (piece, audio.getNumSamples() - start);
            const float* inputs[2] {};
            for (int c = 0; c < count; ++c)
                inputs[c] = audio.getReadPointer (c, start);
            for (int i = 0; i < n; ++i)
                gates[(size_t) i] = transients.next (inputs, count, i, hold);
            if (*std::min_element (gates.begin(), gates.begin() + n) < 0.5f)
                letThrough = true;
            for (int c = 0; c < count; ++c)
            {
                const float peak = channels[(size_t) c]->process (audio.getWritePointer (c, start), n, gates.data(), settings);
                if (settings.emphasis.gain > 0.0f && peak > emphasisPeak)
                    emphasisPeak = peak;
            }
        }
    }

    static constexpr int piece = 256;  // samples that are processed in one go

    struct AnyChannel
    {
        virtual ~AnyChannel() = default;
        virtual void reset() = 0;
        // Returns the peak of the sound that the network gets.
        virtual float process (float* samples, int count, const float* gates, const Settings&) = 0;
    };

    // All networks, plus the untouched sound with the same delay, for the bypass and the attack.
    // Only the chosen network works. After a change the new one first listens for a while,
    // because it has to get to know the sound. Then the sound fades over to it.
    template <typename Engine>
    struct Channel final : AnyChannel
    {
        Channel (const Weights& w, Reduction& r) : engines { Engine (w[0].data()), Engine (w[1].data()), Engine (w[2].data()) }, reduction (r) {}
        void reset() override
        {
            for (auto& e : engines)
                e.reset();
            emphasis.reset();
            dry.fill (0.0f);
            place = 0;
            started = changing = false;
            fade = 0.0f;
        }
        float process (float* samples, int n, const float* gates, const Settings& s) override
        {
            if (! started)
                active = s.network;
            started = true;
            if (! changing && s.network != active)
            {
                changing = true;
                heard = 0;
                next = s.network;
                engines[next].reset();
            }
            for (int e = 0; e < 3; ++e)
            {
                engines[e].setReduction (&reduction, e == active);
                engines[e].setStrength (s.strength);
                engines[e].setPause (s.pause);
                engines[e].setRange (s.low, s.high);
                engines[e].setFreeze (s.freeze);
            }
            std::copy (samples, samples + n, clean.begin());
            const float peak = emphasis.louder (clean.data(), n, s.emphasis);
            if (changing)
                std::copy (clean.begin(), clean.begin() + n, other.begin());
            engines[active].process (clean.data(), n);
            if (changing)
                fadeOver (n, s.network);
            emphasis.quieter (clean.data(), n);
            for (int i = 0; i < n; ++i)
            {
                const float old = std::exchange (dry[(size_t) place], samples[i]);
                place = (place + 1) % Engine::delay;
                move (wet, s.wet);
                move (removed, s.listening ? 1.0f : 0.0f);
                const float result = old + wet * gates[i] * (clean[(size_t) i] - old);
                samples[i] = result + removed * (old - 2.0f * result);  // at 1: old - result
            }
            return peak;
        }
        void fadeOver (int n, int wanted)
        {
            engines[next].process (other.data(), n);
            heard = juce::jmin (heard + n, 2 * Engine::rate);
            const bool ready = heard == 2 * Engine::rate && wanted == next;
            for (int i = 0; i < n; ++i)
            {
                move (fade, ready ? 1.0f : 0.0f);
                clean[(size_t) i] += fade * (other[(size_t) i] - clean[(size_t) i]);
            }
            if (fade >= 1.0f)
                active = next;
            if (fade >= 1.0f || (fade <= 0.0f && wanted != next))  // done, or no longer wanted
            {
                changing = false;
                fade = 0.0f;
            }
        }
        static void move (float& value, float target)  // slowly, so there is no click
        {
            value += juce::jlimit (-0.001f, 0.001f, target - value);
        }
        Engine engines[3];
        Reduction& reduction;
        Emphasis emphasis { (double) Engine::rate, Engine::delay, piece };
        std::array<float, Engine::delay> dry {};
        std::array<float, piece> clean {}, other {};
        int place = 0, active = 0, next = 0, heard = 0;
        bool started = false, changing = false;
        float wet = 1.0f, removed = 0.0f, fade = 0.0f;
    };

    juce::CriticalSection trackLock;
    juce::String trackName;
    Weights weights {};
    std::vector<std::unique_ptr<AnyChannel>> channels;
    Transients transients;
    float samplesPerMs = 48.0f;
};

class Editor final : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit Editor (Plugin& p)
        : AudioProcessorEditor (p), plugin (p), bypassLink (*p.bypass, button), listenLink (*p.listen, listenButton),
          freezeLink (*p.freeze, freezeButton), strengthLink (*p.strength, strength),
          attackLink (*p.attack, attack), lowLink (*p.low, low), highLink (*p.high, high),
          pauseLink (*p.pause, pause), emphasisGainLink (*p.emphasisGain, emphasisGain),
          emphasisFrequencyLink (*p.emphasisFrequency, emphasisFrequency), emphasisQLink (*p.emphasisQ, emphasisQ), modeLink (*p.mode, modeBox)
    {
        for (juce::Component* c : std::initializer_list<juce::Component*> { &button, &listenButton, &freezeButton, &modeBox,
                                                                            &modeTitle, &picture, &emphasis, &meter, &message, &exportButton })
            addAndMakeVisible (c);
        listenButton.setTooltip ("You hear only what is removed.");
        const auto addSlider = [this] (juce::Slider& slider, juce::Label& title, const char* unit, double normal, const char* help)
        {
            addAndMakeVisible (slider);
            addAndMakeVisible (title);
            slider.setTextValueSuffix (unit);
            slider.setDoubleClickReturnValue (true, normal);
            slider.setTooltip (help);
        };
        addSlider (attack, attackTitle, " ms", 0.0, "The start of every note passes without reduction for this long. 0 switches it off.");
        addSlider (strength, strengthTitle, " %", 100.0, "Makes every correction weaker, in dB.");
        addSlider (emphasisFrequency, emphasisFrequencyTitle, " Hz", 1000.0, "The middle of the emphasis.");
        addSlider (emphasisGain, emphasisGainTitle, " dB", 0.0, "Makes this area louder for the network, so it finds more there. "
                                                               "Afterwards the area gets exactly as much quieter. 0 switches it off.");
        addSlider (emphasisQ, emphasisQTitle, "", 1.0, "How narrow the emphasis is. The mouse wheel over the picture does the same.");
        for (auto* s : { &emphasisFrequency, &emphasisGain, &emphasisQ })
            s->setTextBoxStyle (juce::Slider::TextBoxRight, false, 66, 20);
        pause.setDoubleClickReturnValue (true, -30.0);
        freezeButton.setClickingTogglesState (true);
        freezeButton.setColour (juce::TextButton::buttonOnColourId, colours::blue);
        freezeButton.setTooltip ("Keeps the reduction as the curve shows it, until you switch it off.");
        exportButton.setTooltip ("Up to 3 dips that come close to the frozen reduction, for a normal equalizer. Needs Freeze.");
        exportButton.onClick = [this] { showExports(); };
        message.setJustificationType (juce::Justification::centred);
        const int width = plugin.windowWidth, height = plugin.windowHeight;  // resized() changes them
        setResizable (true, true);
        setResizeLimits (640, 440 + Plugin::emphasisHeight, 2400, 1600);
        setSize (juce::jlimit (640, 2400, width), juce::jlimit (440 + Plugin::emphasisHeight, 1600, height));
        timerCallback();
        startTimerHz (30);
    }
    void paint (juce::Graphics& g) override
    {
        g.fillAll (getLookAndFeel().findColour (juce::ResizableWindow::backgroundColourId));
    }
    void resized() override
    {
        plugin.windowWidth = getWidth();
        plugin.windowHeight = getHeight();
        auto area = getLocalBounds().reduced (16);
        auto top = area.removeFromTop (32);
        button.setBounds (top.removeFromLeft (90));
        listenButton.setBounds (top.removeFromLeft (80));
        freezeButton.setBounds (top.removeFromRight (150));
        top.removeFromRight (12);
        modeTitle.setBounds (top.removeFromLeft (50));
        modeBox.setBounds (top);
        area.removeFromTop (10);
        meter.setBounds (area.removeFromTop (72));
        area.removeFromTop (8);
        auto last = area.removeFromBottom (26);
        exportButton.setBounds (last.removeFromRight (100));
        message.setBounds (last);
        auto sliders = area.removeFromBottom (2 * 30 + 6).withTrimmedBottom (6);
        area.removeFromBottom (8);
        auto part = area.removeFromBottom (Plugin::emphasisHeight).withTrimmedTop (8);
        auto row = part.removeFromBottom (26);
        const int third = row.getWidth() / 3;
        for (auto& [title, slider] : std::initializer_list<std::pair<juce::Label*, juce::Slider*>> {
                 { &emphasisFrequencyTitle, &emphasisFrequency }, { &emphasisGainTitle, &emphasisGain }, { &emphasisQTitle, &emphasisQ } })
        {
            auto place = row.removeFromLeft (third);
            title->setBounds (place.removeFromLeft (slider == &emphasisQ ? 26 : 44));
            slider->setBounds (place);
        }
        emphasis.setBounds (part.withTrimmedBottom (4));
        picture.setBounds (area);  // gets all the space that is left
        for (auto& [title, slider] : std::initializer_list<std::pair<juce::Label*, juce::Slider*>> {
                 { &attackTitle, &attack }, { &strengthTitle, &strength } })
        {
            auto line = sliders.removeFromTop (30);
            title->setBounds (line.removeFromLeft (80));
            slider->setBounds (line);
        }
    }

private:
    void timerCallback() override
    {
        const bool frozen = plugin.freeze->get(), holding = plugin.reductions[0].holding;
        picture.update (plugin.works ? plugin.numChannels.load() : 0, plugin.bypass->get(), frozen && holding,
                        plugin.strength->get() / 100.0f);
        meter.update (plugin.reductions, plugin.numChannels);
        emphasis.update (plugin.emphasisPeak.exchange (0.0f));
        freezeButton.setButtonText (! frozen ? "Freeze" : holding ? "Frozen" : "Freeze: listening...");
        light = plugin.letThrough.exchange (false) ? 4 : juce::jmax (0, light - 1);
        attackTitle.setColour (juce::Label::textColourId, light > 0 ? colours::amber : colours::text);
        const auto curve = frozen && holding ? plugin.frozenCurve() : Curve {};
        if (curve != dipsOf)
        {
            dipsOf = curve;
            dips = findDips (curve);
            picture.setDips (dips);
        }
        exportButton.setEnabled (! dips.empty());
        noteTime = juce::jmax (0, noteTime - 1);
        message.setText (noteTime > 0 ? note : plugin.works ? "Working. Delay: 64 ms"
                                                            : "Not working: set the project to 48 or 96 kHz",
                         juce::dontSendNotification);
    }
    void show (const juce::String& text)
    {
        note = text;
        noteTime = 10 * 30;
    }
    void showExports()
    {
        juce::PopupMenu menu;
        if (plugin.inReaper.isHere())
        {
            menu.addItem ("To FabFilter Pro-Q 4", [this] { addEqualizer (Reaper::Equalizer::proQ); });
            menu.addItem ("To ReaEQ", [this] { addEqualizer (Reaper::Equalizer::reaEQ); });
            menu.addSeparator();
        }
        menu.addItem ("Save as Pro-Q 4 preset", [this]
        {
            const auto file = ProQ::save (dips, plugin.getTrackName());
            show (file == juce::File() ? "Not saved. Is this folder there? " + ProQ::folder().getFullPathName()
                                       : "Saved in Pro-Q 4 under De-Staticer: " + file.getFileNameWithoutExtension());
        });
        menu.showMenuAsync (juce::PopupMenu::Options().withTargetComponent (exportButton).withDeletionCheck (*this));
    }
    // Later, not inside the click: Reaper may close this window when it adds a plugin.
    void addEqualizer (Reaper::Equalizer kind)
    {
        juce::MessageManager::callAsync ([window = juce::Component::SafePointer<Editor> (this), kind]
        {
            if (window == nullptr)
                return;
            const auto problem = window->plugin.inReaper.add (kind, std::vector<Dip> (window->dips));
            if (window != nullptr)
                window->show (problem.isEmpty() ? "The equalizer is behind this plugin, which is now bypassed" : problem);
        });
    }
    struct ModeBox final : juce::ComboBox  // needs its choices before it is linked
    {
        ModeBox() { addItemList ({ "Normal: removes the most", "Gentle: protects the music",
                                  "Gentler: hardly touches the music" }, 1); }
    };
    struct Slider final : juce::Slider
    {
        Slider() : juce::Slider (LinearHorizontal, TextBoxRight) {}
    };
    Plugin& plugin;
    int light = 0;
    juce::ToggleButton button { "Bypass" }, listenButton { "Delta" };
    juce::TextButton freezeButton { "Freeze" }, exportButton { "Export..." };
    std::vector<Dip> dips;  // of the frozen reduction
    Curve dipsOf {};
    juce::String note;
    int noteTime = 0;
    Slider attack, strength;
    Slider emphasisFrequency, emphasisGain, emphasisQ;
    Slider low, high, pause;  // never shown: they connect the lines in the pictures to the settings
    ReductionPicture picture { plugin.reductions, low, high };
    PauseMeter meter { pause };
    EmphasisPicture emphasis { emphasisFrequency, emphasisGain, emphasisQ };
    juce::TooltipWindow tooltips { this };
    juce::Label strengthTitle { {}, "Strength" },
                attackTitle { {}, "Attack" }, modeTitle { {}, "Mode" }, message,
                emphasisFrequencyTitle { {}, "Freq" }, emphasisGainTitle { {}, "Gain" }, emphasisQTitle { {}, "Q" };
    ModeBox modeBox;
    juce::ButtonParameterAttachment bypassLink, listenLink, freezeLink;
    juce::SliderParameterAttachment strengthLink, attackLink, lowLink, highLink, pauseLink,
                                  emphasisGainLink, emphasisFrequencyLink, emphasisQLink;
    juce::ComboBoxParameterAttachment modeLink;
};

juce::AudioProcessorEditor* Plugin::createEditor() { return new Editor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Plugin(); }
