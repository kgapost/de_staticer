// The VST3 plugin: applies one of three networks to every channel.
#include "Cleaner96.h"
#include <BinaryData.h>
#include <juce_audio_utils/juce_audio_utils.h>
#include <array>
#include <atomic>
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
        addParameter (listen = new juce::AudioParameterBool ({ "listen", 1 }, "Listen to removed", false));
        addParameter (mode = new juce::AudioParameterChoice ({ "mode", 1 }, "Mode", { "Normal", "Gentle", "Gentler" }, 0));
        addParameter (strength = new juce::AudioParameterFloat ({ "strength", 1 }, "Strength",
            juce::NormalisableRange<float> (0.0f, 100.0f, 1.0f), 100.0f,
            juce::AudioParameterFloatAttributes().withLabel ("%")));
        addParameter (pause = new juce::AudioParameterFloat ({ "pause", 1 }, "Pause threshold",
            juce::NormalisableRange<float> (-60.0f, -10.0f, 1.0f), -30.0f,
            juce::AudioParameterFloatAttributes().withLabel ("dB")));
        addParameter (mix = new juce::AudioParameterFloat ({ "mix", 1 }, "Mix",
            juce::NormalisableRange<float> (0.0f, 100.0f, 1.0f), 100.0f,
            juce::AudioParameterFloatAttributes().withLabel ("%")));
    }

    void prepareToPlay (double rate, int) override
    {
        const bool doubled = std::abs (rate - 96000.0) < 1.0;
        works = doubled || std::abs (rate - 48000.0) < 1.0;
        channels.clear();
        if (works)
            for (int c = 0; c < getTotalNumInputChannels(); ++c)
            {
                if (doubled)
                    channels.push_back (std::make_unique<Channel<Cleaner96>> (weights));
                else
                    channels.push_back (std::make_unique<Channel<Cleaner>> (weights));
            }
        setLatencySamples (doubled ? Cleaner96::delay : works ? Cleaner::delay : 0);
    }

    void releaseResources() override {}

    void reset() override
    {
        for (auto& c : channels)
            c->reset();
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
    }
    void setStateInformation (const void* data, int size) override
    {
        juce::MemoryInputStream in (data, (size_t) juce::jmax (0, size), false);
        if (size >= 1)
            *bypass = in.readBool();
        *mix = size >= 5 ? in.readFloat() : 100.0f;  // older versions had no mix
        *strength = size >= 9 ? in.readFloat() : 100.0f;
        const int network = size >= 10 ? in.readByte() : 0;
        *mode = network == 1 || network == 2 ? network : 0;
        *pause = size >= 14 ? in.readFloat() : -30.0f;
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
    std::atomic<bool> works { true };

private:
    using Weights = std::array<std::array<float, Network::numWeights>, 3>;  // normal, gentle and gentler

    struct Settings
    {
        float wet, strength, pause;
        bool listening;
        int network;
    };

    void process (juce::AudioBuffer<float>& audio, bool bypassed)
    {
        const juce::ScopedNoDenormals noDenormals;
        const Settings settings { bypassed ? 0.0f : mix->get() / 100.0f, strength->get() / 100.0f, pause->get(),
                                  listen->get() && ! bypassed, mode->getIndex() };
        for (int c = 0; c < juce::jmin (audio.getNumChannels(), (int) channels.size()); ++c)
            channels[(size_t) c]->process (audio.getWritePointer (c), audio.getNumSamples(), settings);
    }

    struct AnyChannel
    {
        virtual ~AnyChannel() = default;
        virtual void reset() = 0;
        virtual void process (float* samples, int count, const Settings&) = 0;
    };

    // All networks, plus the untouched sound with the same delay, for the mix and the bypass.
    // Only the chosen network works. After a change the new one first listens for a while,
    // because it has to get to know the sound. Then the sound fades over to it.
    template <typename Engine>
    struct Channel final : AnyChannel
    {
        explicit Channel (const Weights& w) : engines { Engine (w[0].data()), Engine (w[1].data()), Engine (w[2].data()) } {}
        void reset() override
        {
            for (auto& e : engines)
                e.reset();
            dry.fill (0.0f);
            place = 0;
            started = changing = false;
            fade = 0.0f;
        }
        void process (float* samples, int count, const Settings& s) override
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
            for (auto& e : engines)
            {
                e.setStrength (s.strength);
                e.setPause (s.pause);
            }
            while (count > 0)
            {
                const int n = juce::jmin (count, (int) clean.size());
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
                    const float result = old + wet * (clean[(size_t) i] - old);
                    samples[i] = result + removed * (old - 2.0f * result);  // at 1: old - result
                }
                samples += n;
                count -= n;
            }
        }
        void fadeOver (const float* samples, int n, int wanted)
        {
            std::copy (samples, samples + n, other.begin());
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
        std::array<float, Engine::delay> dry {};
        std::array<float, 256> clean {}, other {};
        int place = 0, active = 0, next = 0, heard = 0;
        bool started = false, changing = false;
        float wet = 1.0f, removed = 0.0f, fade = 0.0f;
    };

    Weights weights {};
    std::vector<std::unique_ptr<AnyChannel>> channels;
};

class Editor final : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit Editor (Plugin& p) : AudioProcessorEditor (p), plugin (p), bypassLink (*p.bypass, button), listenLink (*p.listen, listenButton), strengthLink (*p.strength, strengthKnob), mixLink (*p.mix, mixKnob),
          pauseLink (*p.pause, pauseSlider), modeLink (*p.mode, modeBox)
    {
        addAndMakeVisible (button);
        addAndMakeVisible (listenButton);
        addAndMakeVisible (modeBox);
        addAndMakeVisible (modeTitle);
        for (auto* knob : { &strengthKnob, &mixKnob })
        {
            addAndMakeVisible (knob);
            knob->setTextValueSuffix (" %");
            knob->setDoubleClickReturnValue (true, 100.0);
        }
        for (auto* title : { &strengthTitle, &mixTitle })
        {
            addAndMakeVisible (title);
            title->setJustificationType (juce::Justification::centred);
        }
        addAndMakeVisible (pauseTitle);
        addAndMakeVisible (pauseSlider);
        pauseSlider.setTextValueSuffix (" dB");
        pauseSlider.setDoubleClickReturnValue (true, -30.0);
        pauseSlider.setTooltip ("Sound this much quieter than the music is a pause. "
                                "It is cleaned, but the plugin does not learn from it.");
        addAndMakeVisible (message);
        message.setJustificationType (juce::Justification::centred);
        setSize (320, 320);
        timerCallback();
        startTimerHz (4);
    }
    void paint (juce::Graphics& g) override
    {
        g.fillAll (getLookAndFeel().findColour (juce::ResizableWindow::backgroundColourId));
    }
    void resized() override
    {
        auto area = getLocalBounds().reduced (16);
        auto top = area.removeFromTop (32);
        button.setBounds (top.removeFromLeft (110));
        listenButton.setBounds (top);
        auto row = area.removeFromTop (36).withTrimmedBottom (8);
        modeTitle.setBounds (row.removeFromLeft (60));
        modeBox.setBounds (row);
        message.setBounds (area.removeFromBottom (32));
        auto bottom = area.removeFromBottom (36).withTrimmedTop (8);
        pauseTitle.setBounds (bottom.removeFromLeft (110));
        pauseSlider.setBounds (bottom);
        auto left = area.removeFromLeft (area.getWidth() / 2);
        strengthTitle.setBounds (left.removeFromTop (24));
        strengthKnob.setBounds (left);
        mixTitle.setBounds (area.removeFromTop (24));
        mixKnob.setBounds (area);
    }

private:
    void timerCallback() override
    {
        message.setText (plugin.works ? "Working. Delay: 64 ms"
                                      : "Not working: set the project to 48 or 96 kHz",
                         juce::dontSendNotification);
    }
    struct ModeBox final : juce::ComboBox  // needs its choices before it is linked
    {
        ModeBox() { addItemList ({ "Normal: removes the most", "Gentle: protects the music",
                                  "Gentler: hardly touches the music" }, 1); }
    };
    Plugin& plugin;
    juce::ToggleButton button { "Bypass" }, listenButton { "Listen to removed" };
    juce::Slider strengthKnob { juce::Slider::RotaryHorizontalVerticalDrag, juce::Slider::TextBoxBelow };
    juce::Slider mixKnob { juce::Slider::RotaryHorizontalVerticalDrag, juce::Slider::TextBoxBelow };
    juce::Slider pauseSlider { juce::Slider::LinearHorizontal, juce::Slider::TextBoxRight };
    juce::TooltipWindow tooltips { this };
    juce::Label pauseTitle { {}, "Pause threshold" };
    juce::Label strengthTitle { {}, "Strength" }, mixTitle { {}, "Mix" }, modeTitle { {}, "Mode" }, message;
    ModeBox modeBox;
    juce::ButtonParameterAttachment bypassLink, listenLink;
    juce::SliderParameterAttachment strengthLink, mixLink, pauseLink;
    juce::ComboBoxParameterAttachment modeLink;
};

juce::AudioProcessorEditor* Plugin::createEditor() { return new Editor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Plugin(); }
