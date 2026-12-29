// The VST3 plugin: applies one of two networks to every channel.
#include "Cleaner96.h"
#include "Pictures.h"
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
        std::memcpy (weights[0].data(), BinaryData::network_bin, sizeof weights[0]);
        std::memcpy (weights[1].data(), BinaryData::gentle_bin, sizeof weights[1]);
        addParameter (bypass = new juce::AudioParameterBool ({ "bypass", 1 }, "Bypass", false));
        addParameter (listen = new juce::AudioParameterBool ({ "listen", 1 }, "Listen to removed", false));
        addParameter (mode = new juce::AudioParameterChoice ({ "mode", 1 }, "Mode", { "Normal", "Gentle" }, 0));
        addParameter (strength = new juce::AudioParameterFloat ({ "strength", 1 }, "Strength",
            juce::NormalisableRange<float> (0.0f, 100.0f, 1.0f), 100.0f,
            juce::AudioParameterFloatAttributes().withLabel ("%")));
        addParameter (pause = new juce::AudioParameterFloat ({ "pause", 1 }, "Pause threshold",
            juce::NormalisableRange<float> (-60.0f, -10.0f, 1.0f), -30.0f,
            juce::AudioParameterFloatAttributes().withLabel ("dB")));
        addParameter (mix = new juce::AudioParameterFloat ({ "mix", 1 }, "Mix",
            juce::NormalisableRange<float> (0.0f, 100.0f, 1.0f), 100.0f,
            juce::AudioParameterFloatAttributes().withLabel ("%")));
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
    // "Listen to removed" is not saved, so a project never opens or renders with it by accident.
    void getStateInformation (juce::MemoryBlock& state) override
    {
        juce::MemoryOutputStream out (state, false);
        out.writeBool (bypass->get());
        out.writeFloat (mix->get());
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
    }
    void setStateInformation (const void* data, int size) override
    {
        juce::MemoryInputStream in (data, (size_t) juce::jmax (0, size), false);
        if (size >= 1)
            *bypass = in.readBool();
        *mix = size >= 5 ? in.readFloat() : 100.0f;  // older versions had no mix
        *strength = size >= 9 ? in.readFloat() : 100.0f;
        *mode = size >= 10 && in.readByte() == 1 ? 1 : 0;
        *pause = size >= 14 ? in.readFloat() : -30.0f;
        *low = size >= 18 ? in.readFloat() : 30.0f;
        *high = size >= 22 ? in.readFloat() : 20000.0f;
        *attack = size >= 26 ? in.readFloat() : 0.0f;
        *freeze = size >= 27 && in.readBool();
        if (! freeze->get())
            return;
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

    juce::AudioParameterBool* bypass = nullptr;
    juce::AudioParameterBool* listen = nullptr;
    juce::AudioParameterChoice* mode = nullptr;
    juce::AudioParameterFloat* strength = nullptr;
    juce::AudioParameterFloat* mix = nullptr;
    juce::AudioParameterFloat* pause = nullptr;
    juce::AudioParameterFloat* low = nullptr;
    juce::AudioParameterFloat* high = nullptr;
    juce::AudioParameterFloat* attack = nullptr;
    juce::AudioParameterBool* freeze = nullptr;
    std::atomic<bool> works { true };

    // For the window. The frozen reduction lives here too, so it survives a stop of the DAW.
    std::array<Reduction, 2> reductions;
    std::atomic<int> numChannels { 2 };
    std::atomic<bool> letThrough { false };  // the start of a note passed without reduction

private:
    using Weights = std::array<std::array<float, Network::numWeights>, 2>;  // normal and gentle

    struct Settings
    {
        float wet, strength, pause, low, high;
        bool listening, freeze;
        int network;
    };

    void process (juce::AudioBuffer<float>& audio, bool bypassed)
    {
        const juce::ScopedNoDenormals noDenormals;
        if (channels.empty())
            return;
        const Settings settings { bypassed ? 0.0f : mix->get() / 100.0f, strength->get() / 100.0f, pause->get(),
                                  low->get(), high->get(), listen->get() && ! bypassed, freeze->get(), mode->getIndex() };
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
                channels[(size_t) c]->process (audio.getWritePointer (c, start), n, gates.data(), settings);
        }
    }

    static constexpr int piece = 256;  // samples that are processed in one go

    struct AnyChannel
    {
        virtual ~AnyChannel() = default;
        virtual void reset() = 0;
        virtual void process (float* samples, int count, const float* gates, const Settings&) = 0;
    };

    // Both networks, plus the untouched sound with the same delay, for the mix and the bypass.
    // Only the chosen network works. After a change the new one first listens for a while,
    // because it has to get to know the sound. Then the sound fades over to it.
    template <typename Engine>
    struct Channel final : AnyChannel
    {
        Channel (const Weights& w, Reduction& r) : engines { Engine (w[0].data()), Engine (w[1].data()) }, reduction (r) {}
        void reset() override
        {
            for (auto& e : engines)
                e.reset();
            dry.fill (0.0f);
            place = 0;
            started = changing = false;
            fade = 0.0f;
        }
        void process (float* samples, int n, const float* gates, const Settings& s) override
        {
            if (! started)
                active = s.network;
            started = true;
            if (! changing && s.network != active)
            {
                changing = true;
                heard = 0;
                engines[1 - active].reset();
            }
            for (int e = 0; e < 2; ++e)
            {
                engines[e].setReduction (&reduction, e == active);
                engines[e].setStrength (s.strength);
                engines[e].setPause (s.pause);
                engines[e].setRange (s.low, s.high);
                engines[e].setFreeze (s.freeze);
            }
            std::copy (samples, samples + n, clean.begin());
            engines[active].process (clean.data(), n);
            if (changing)
                fadeOver (samples, n, s.network);
            for (int i = 0; i < n; ++i)
            {
                const float old = std::exchange (dry[(size_t) place], samples[i]);
                place = (place + 1) % Engine::delay;
                move (wet, s.wet);
                move (removed, s.listening ? 1.0f : 0.0f);
                const float result = old + wet * gates[i] * (clean[(size_t) i] - old);
                samples[i] = result + removed * (old - 2.0f * result);  // at 1: old - result
            }
        }
        void fadeOver (const float* samples, int n, int wanted)
        {
            std::copy (samples, samples + n, other.begin());
            engines[1 - active].process (other.data(), n);
            heard = juce::jmin (heard + n, 2 * Engine::rate);
            const bool ready = heard == 2 * Engine::rate && wanted != active;
            for (int i = 0; i < n; ++i)
            {
                move (fade, ready ? 1.0f : 0.0f);
                clean[(size_t) i] += fade * (other[(size_t) i] - clean[(size_t) i]);
            }
            if (fade >= 1.0f)
                active = 1 - active;
            if (fade >= 1.0f || (fade <= 0.0f && wanted == active))
            {
                changing = false;
                fade = 0.0f;
            }
        }
        static void move (float& value, float target)  // slowly, so there is no click
        {
            value += juce::jlimit (-0.001f, 0.001f, target - value);
        }
        Engine engines[2];
        Reduction& reduction;
        std::array<float, Engine::delay> dry {};
        std::array<float, piece> clean {}, other {};
        int place = 0, active = 0, heard = 0;
        bool started = false, changing = false;
        float wet = 1.0f, removed = 0.0f, fade = 0.0f;
    };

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
          freezeLink (*p.freeze, freezeButton), strengthLink (*p.strength, strengthKnob), mixLink (*p.mix, mixKnob),
          attackLink (*p.attack, attackKnob), lowLink (*p.low, lowKnob), highLink (*p.high, highKnob),
          pauseLink (*p.pause, pauseSlider), modeLink (*p.mode, modeBox)
    {
        for (juce::Component* c : std::initializer_list<juce::Component*> { &button, &listenButton, &freezeButton, &modeBox,
                                                                            &modeTitle, &picture, &pauseTitle, &pauseSlider, &meter, &message })
            addAndMakeVisible (c);
        const auto addKnob = [this] (juce::Slider& knob, juce::Label& title, const char* unit, double normal, const char* help)
        {
            addAndMakeVisible (knob);
            addAndMakeVisible (title);
            title.setJustificationType (juce::Justification::centred);
            knob.setTextValueSuffix (unit);
            knob.setDoubleClickReturnValue (true, normal);
            knob.setTooltip (help);
        };
        addKnob (strengthKnob, strengthTitle, " %", 100.0, "Makes every correction weaker, in dB.");
        addKnob (mixKnob, mixTitle, " %", 100.0, "Adds the original sound. 100 % is only the cleaned sound.");
        addKnob (attackKnob, attackTitle, " ms", 0.0, "The start of every note passes without reduction for this long. 0 switches it off.");
        addKnob (lowKnob, lowTitle, " Hz", 30.0, "Nothing is reduced below this frequency. You can also move the line in the picture.");
        addKnob (highKnob, highTitle, " Hz", 20000.0, "Nothing is reduced above this frequency. You can also move the line in the picture.");
        pauseSlider.setTextValueSuffix (" dB");
        pauseSlider.setDoubleClickReturnValue (true, -30.0);
        pauseSlider.setTooltip ("Sound this much quieter than the music is a pause. "
                                "It is cleaned, but the plugin does not learn from it.");
        freezeButton.setClickingTogglesState (true);
        freezeButton.setColour (juce::TextButton::buttonOnColourId, colours::blue);
        freezeButton.setTooltip ("Keeps the average reduction of the last 3 seconds, until you switch it off.");
        message.setJustificationType (juce::Justification::centred);
        setSize (680, 610);
        timerCallback();
        startTimerHz (30);
    }
    void paint (juce::Graphics& g) override
    {
        g.fillAll (getLookAndFeel().findColour (juce::ResizableWindow::backgroundColourId));
    }
    void resized() override
    {
        auto area = getLocalBounds().reduced (16);
        auto top = area.removeFromTop (32);
        button.setBounds (top.removeFromLeft (90));
        listenButton.setBounds (top.removeFromLeft (155));
        freezeButton.setBounds (top.removeFromRight (150));
        top.removeFromRight (12);
        modeTitle.setBounds (top.removeFromLeft (50));
        modeBox.setBounds (top);
        area.removeFromTop (10);
        picture.setBounds (area.removeFromTop (300));
        area.removeFromTop (8);
        message.setBounds (area.removeFromBottom (24));
        auto bottom = area.removeFromBottom (28);
        pauseTitle.setBounds (bottom.removeFromLeft (120));
        pauseSlider.setBounds (bottom);
        meter.setBounds (area.removeFromBottom (42));
        area.removeFromBottom (6);
        const int width = area.getWidth() / 5;
        for (auto& [title, knob] : std::initializer_list<std::pair<juce::Label*, juce::Slider*>> {
                 { &lowTitle, &lowKnob }, { &highTitle, &highKnob }, { &attackTitle, &attackKnob },
                 { &strengthTitle, &strengthKnob }, { &mixTitle, &mixKnob } })
        {
            auto place = area.removeFromLeft (width);
            title->setBounds (place.removeFromTop (20));
            knob->setBounds (place);
        }
    }

private:
    void timerCallback() override
    {
        const bool frozen = plugin.freeze->get(), holding = plugin.reductions[0].holding;
        picture.update (plugin.works ? plugin.numChannels.load() : 0, plugin.bypass->get(), frozen && holding);
        meter.update (plugin.reductions, plugin.numChannels);
        freezeButton.setButtonText (! frozen ? "Freeze" : holding ? "Frozen" : "Freeze: listening...");
        light = plugin.letThrough.exchange (false) ? 4 : juce::jmax (0, light - 1);
        attackTitle.setColour (juce::Label::textColourId, light > 0 ? colours::amber : colours::text);
        message.setText (plugin.works ? "Working. Delay: 64 ms"
                                      : "Not working: set the project to 48 or 96 kHz",
                         juce::dontSendNotification);
    }
    struct ModeBox final : juce::ComboBox  // needs its choices before it is linked
    {
        ModeBox() { addItemList ({ "Normal: removes the most", "Gentle: protects the music" }, 1); }
    };
    struct Knob final : juce::Slider
    {
        Knob() : Slider (RotaryHorizontalVerticalDrag, TextBoxBelow) {}
    };
    Plugin& plugin;
    int light = 0;
    juce::ToggleButton button { "Bypass" }, listenButton { "Listen to removed" };
    juce::TextButton freezeButton { "Freeze" };
    Knob strengthKnob, mixKnob, attackKnob, lowKnob, highKnob;
    juce::Slider pauseSlider { juce::Slider::LinearHorizontal, juce::Slider::TextBoxRight };
    ReductionPicture picture { plugin.reductions, lowKnob, highKnob };
    PauseMeter meter { pauseSlider };
    juce::TooltipWindow tooltips { this };
    juce::Label pauseTitle { {}, "Pause threshold" }, strengthTitle { {}, "Strength" }, mixTitle { {}, "Mix" },
                attackTitle { {}, "Attack" }, lowTitle { {}, "Low limit" }, highTitle { {}, "High limit" },
                modeTitle { {}, "Mode" }, message;
    ModeBox modeBox;
    juce::ButtonParameterAttachment bypassLink, listenLink, freezeLink;
    juce::SliderParameterAttachment strengthLink, mixLink, attackLink, lowLink, highLink, pauseLink;
    juce::ComboBoxParameterAttachment modeLink;
};

juce::AudioProcessorEditor* Plugin::createEditor() { return new Editor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Plugin(); }
