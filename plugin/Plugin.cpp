// The VST3 plugin: loads the network and applies it to every channel. Nothing else.
#include "Cleaner.h"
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
        static_assert (BinaryData::elaborate_binSize == Network::numWeights * 4);
        std::memcpy (weights.data(), BinaryData::elaborate_bin, sizeof weights);
        addParameter (bypass = new juce::AudioParameterBool ({ "bypass", 1 }, "Bypass", false));
    }

    void prepareToPlay (double rate, int) override
    {
        works = std::abs (rate - 48000.0) < 1.0;
        channels.clear();
        if (works)
            for (int c = 0; c < getTotalNumInputChannels(); ++c)
                channels.push_back (std::make_unique<Channel> (weights.data()));
        setLatencySamples (works ? Cleaner::delay : 0);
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
        const juce::ScopedNoDenormals noDenormals;
        for (int c = 0; c < juce::jmin (audio.getNumChannels(), (int) channels.size()); ++c)
            channels[(size_t) c]->process (audio.getWritePointer (c), audio.getNumSamples(), bypass->get());
    }

    void processBlockBypassed (juce::AudioBuffer<float>& audio, juce::MidiBuffer&) override
    {
        const juce::ScopedNoDenormals noDenormals;
        for (int c = 0; c < juce::jmin (audio.getNumChannels(), (int) channels.size()); ++c)
            channels[(size_t) c]->process (audio.getWritePointer (c), audio.getNumSamples(), true);
    }

    bool isBusesLayoutSupported (const BusesLayout& layout) const override
    {
        const auto in = layout.getMainInputChannelSet();
        return in == layout.getMainOutputChannelSet()
            && (in == juce::AudioChannelSet::mono() || in == juce::AudioChannelSet::stereo());
    }

    juce::AudioProcessorParameter* getBypassParameter() const override { return bypass; }
    void getStateInformation (juce::MemoryBlock& state) override
    {
        juce::MemoryOutputStream (state, false).writeBool (bypass->get());
    }
    void setStateInformation (const void* data, int size) override
    {
        if (size > 0)
            *bypass = juce::MemoryInputStream (data, (size_t) size, false).readBool();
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
    std::atomic<bool> works { true };

private:
    // The network, plus the untouched sound with the same delay for the bypass.
    struct Channel
    {
        explicit Channel (const float* w) : cleaner (w) {}
        void reset()
        {
            cleaner.reset();
            dry.fill (0.0f);
            place = 0;
        }
        void process (float* samples, int count, bool bypassed)
        {
            const float target = bypassed ? 0.0f : 1.0f;
            while (count > 0)
            {
                const int n = juce::jmin (count, (int) clean.size());
                std::copy (samples, samples + n, clean.begin());
                cleaner.process (clean.data(), n);
                for (int i = 0; i < n; ++i)
                {
                    const float old = std::exchange (dry[(size_t) place], samples[i]);
                    place = (place + 1) % Cleaner::delay;
                    wet += juce::jlimit (-0.001f, 0.001f, target - wet);  // no click
                    samples[i] = old + wet * (clean[(size_t) i] - old);
                }
                samples += n;
                count -= n;
            }
        }
        Cleaner cleaner;
        std::array<float, Cleaner::delay> dry {};
        std::array<float, 256> clean {};
        int place = 0;
        float wet = 1.0f;
    };

    std::array<float, Network::numWeights> weights {};
    std::vector<std::unique_ptr<Channel>> channels;
};

class Editor final : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit Editor (Plugin& p) : AudioProcessorEditor (p), plugin (p), attachment (*p.bypass, button)
    {
        addAndMakeVisible (button);
        addAndMakeVisible (message);
        message.setJustificationType (juce::Justification::centred);
        setSize (320, 120);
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
        button.setBounds (area.removeFromTop (32));
        message.setBounds (area);
    }

private:
    void timerCallback() override
    {
        message.setText (plugin.works ? "Working. Delay: 64 ms"
                                      : "Not working: set the project to 48000 Hz",
                         juce::dontSendNotification);
    }
    Plugin& plugin;
    juce::ToggleButton button { "Bypass" };
    juce::Label message;
    juce::ButtonParameterAttachment attachment;
};

juce::AudioProcessorEditor* Plugin::createEditor() { return new Editor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Plugin(); }
