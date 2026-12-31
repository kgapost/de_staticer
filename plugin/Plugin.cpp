// The VST3 plugin: applies one of three networks, or one of three methods without, to every channel.
#include "Cleaner96.h"
#include "Emphasis.h"
#include "Fill.h"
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
#include <tuple>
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
        addParameter (mode = new juce::AudioParameterChoice ({ "mode", 1 }, "Mode", { "Neural Normal", "Neural Gentle", "Neural Gentler", "Peaks", "Variance", "Covariance" }, 0));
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
        const juce::StringArray bandNames { "low shelf", "bell 1", "bell 2", "bell 3", "high shelf" };
        for (size_t b = 0; b < emphasis.size(); ++b)
        {
            const auto normal = normalBands()[b];
            const auto name = bandNames[(int) b], id = "emphasis_" + name.replaceCharacter (' ', '_') + "_";
            const bool isBell = normal.kind == Band::bell;
            juce::NormalisableRange<float> width (0.3f, isBell ? 20.0f : 2.0f, 0.01f);
            width.setSkewForCentre (isBell ? 2.5f : 0.7f);
            auto& band = emphasis[b];
            addParameter (band.gain = new juce::AudioParameterFloat ({ id + "gain", 1 }, "Emphasis " + name + " gain",
                juce::NormalisableRange<float> (lowestGain, highestGain, 0.1f), normal.gain, juce::AudioParameterFloatAttributes().withLabel ("dB")));
            addParameter (band.frequency = new juce::AudioParameterFloat ({ id + "frequency", 1 }, "Emphasis " + name + " frequency",
                hertz, normal.frequency, juce::AudioParameterFloatAttributes().withLabel ("Hz")));
            addParameter (band.q = new juce::AudioParameterFloat ({ id + "q", 1 }, "Emphasis " + name + " Q", width, normal.q));
        }
        addParameter (listenFill = new juce::AudioParameterBool ({ "listen_fill", 1 }, "Listen to fill", false));
        const auto percent = [this] (const char* id, const char* name, float normal, float most = 100.0f)
        {
            auto* p = new juce::AudioParameterFloat ({ id, 1 }, name, juce::NormalisableRange<float> (0.0f, most, 1.0f), normal,
                                                     juce::AudioParameterFloatAttributes().withLabel ("%"));
            addParameter (p);
            return p;
        };
        fillDrive = percent ("fill_drive", "Fill drive", 0.0f, 200.0f);  // 0: no fill
        fillAmount = percent ("fill_amount", "Fill amount", 100.0f);
        fillTone = percent ("fill_tone", "Fill tone", 50.0f);
        fillMemory = percent ("fill_memory", "Fill memory", 50.0f);
        fillSmooth = percent ("fill_smooth", "Fill smooth", 50.0f);
        fillWidth = percent ("fill_width", "Fill width", 0.0f);
        fillMovement = percent ("fill_movement", "Fill movement", 0.0f, 200.0f);
        addParameter (fillLows = new juce::AudioParameterFloat ({ "fill_lows", 1 }, "Fill low shelf",
            juce::NormalisableRange<float> (-8.0f, 8.0f, 0.1f), 0.0f,
            juce::AudioParameterFloatAttributes().withLabel ("dB")));
        const juce::StringArray qualities { "Light", "High", "Highest" };  // 1, 2 and 4 times 48 kHz
        addParameter (fillPlayback = new juce::AudioParameterChoice ({ "fill_playback", 1 }, "Fill quality for playback", qualities, 1));
        addParameter (fillRendering = new juce::AudioParameterChoice ({ "fill_rendering", 1 }, "Fill quality for rendering", qualities, 2));
        addParameter (function = new juce::AudioParameterChoice ({ "function", 1 }, "Function", { "Remove static", "Equalizer", "Saturator" }, 0));
        addParameter (autoGain = new juce::AudioParameterBool ({ "auto_gain", 1 }, "Auto gain", true));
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
                    channels.push_back (std::make_unique<Channel<Cleaner96>> (weights, r, fillMemories[(size_t) c], c));
                else
                    channels.push_back (std::make_unique<Channel<Cleaner>> (weights, r, fillMemories[(size_t) c], c));
            }
        if (works)
            transients.prepare (rate, doubled ? Cleaner96::delay : Cleaner::delay);
        samplesPerMs = (float) (rate / 1000.0);
        setLatencySamples (doubled ? Cleaner96::delay + 2 * Fill::delay : works ? Cleaner::delay + Fill::delay : 0);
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
    // "Delta" and "Listen to fill" are not saved, so a project never opens or renders with them by
    // accident. A state with another mark is ignored: change it together with the order in here.
    static constexpr int stateMark = 0x33745344;  // "DSt3". plugin_settings.py looks for it.
    std::vector<juce::AudioParameterFloat*> numbers() const
    {
        std::vector<juce::AudioParameterFloat*> all { strength, pause, low, high, attack, fillDrive, fillAmount, fillTone,
                                                      fillLows, fillMemory, fillSmooth, fillWidth, fillMovement };
        for (auto& band : emphasis)
            all.insert (all.end(), { band.gain, band.frequency, band.q });
        return all;
    }
    void getStateInformation (juce::MemoryBlock& state) override
    {
        const juce::ScopedLock noAudio (getCallbackLock());
        juce::MemoryOutputStream out (state, false);
        out.writeInt (stateMark);
        out.writeBool (freeze->get());
        if (freeze->get())  // the frozen reduction too, or the project would sound different later
            for (auto& r : reductions)
            {
                out.writeBool (r.holding);
                for (auto& gain : r.held)
                    out.writeFloat (gain);
            }
        if (freeze->get())  // and what belongs to it
            for (size_t c = 0; c < reductions.size(); ++c)
            {
                const auto& m = fillMemories[c];
                out.writeBool (m.held);
                out.writeFloat (m.loudness);
                for (auto* values : { m.usual, m.steady })
                    for (int b = 0; b < Reduction::bins; ++b)
                        out.writeFloat (values[b]);
                for (auto& power : reductions[c].heldPower)
                    out.writeFloat (power);
            }
        for (auto* p : numbers())
            out.writeFloat (p->get());
        for (auto* p : { mode, fillPlayback, fillRendering, function })
            out.writeByte ((char) p->getIndex());
        for (bool on : { bypass->get(), autoGain->get(), fillOpen.load() })
            out.writeBool (on);
        out.writeFloat (makeup);
        for (int n : { windowWidth.load(), windowHeight.load(), proQBands.load() })
            out.writeInt (n);
    }
    void setStateInformation (const void* data, int size) override
    {
        juce::MemoryInputStream in (data, (size_t) juce::jmax (0, size), false);
        if (in.readInt() != stateMark)
            return;
        const bool frozen = in.readBool();
        const auto rest = (juce::int64) (4 * numbers().size() + 4 + 3 + 4 + 3 * 4);
        if (in.getNumBytesRemaining() != rest + (frozen ? 2 * (1 + 4 * Reduction::bins) + 2 * (1 + 4 + 3 * 4 * Reduction::bins) : 0))
            return;  // damaged
        *freeze = frozen;  // first, or the audio thread would let go of it again
        readFrozen (in, frozen);
        const auto number = [&in] (float normal) { const float v = in.readFloat(); return std::isfinite (v) ? v : normal; };
        for (auto* p : numbers())
            *p = number (p->get());
        for (auto* p : { mode, fillPlayback, fillRendering, function })
            *p = juce::jlimit (0, p->choices.size() - 1, (int) in.readByte());
        *bypass = in.readBool();
        *autoGain = in.readBool();
        fillOpen = in.readBool();
        makeup = juce::jlimit (0.25f, 4.0f, number (1.0f));
        windowWidth = in.readInt();
        windowHeight = in.readInt();
        proQBands = in.readInt();
    }
    bool isFilling() const { return fillDrive->get() > 0.0f; }
    void readFrozen (juce::MemoryInputStream& in, bool frozen)
    {
        const juce::ScopedLock noAudio (getCallbackLock());
        const auto number = [&in] (float least, float most, float normal)
        {
            const float v = in.readFloat();
            return std::isfinite (v) ? juce::jlimit (least, most, v) : normal;
        };
        for (auto& r : reductions)
        {
            r.holding = false;
            if (! frozen)
                continue;
            const bool held = in.readBool();
            for (auto& gain : r.held)
                gain = number (0.001f, 1.0f, 1.0f);
            r.holding = held;
        }
        for (size_t c = 0; c < reductions.size(); ++c)
        {
            auto& m = fillMemories[c];
            m.held = frozen && in.readBool();
            if (! frozen)
                continue;
            m.loudness = number (1e-10f, 1e6f, 0.01f);
            for (int b = 0; b < Reduction::bins; ++b)
                m.usual[b] = number (0.0f, 1e12f, 0.0f);
            for (int b = 0; b < Reduction::bins; ++b)
                m.steady[b] = number (-12.0f, 0.0f, 0.0f);
            for (auto& power : reductions[c].heldPower)
                power = number (0.0f, 1e12f, 0.0f);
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

    Bands bands() const
    {
        auto all = normalBands();
        for (size_t b = 0; b < all.size(); ++b)
            all[b] = { all[b].kind, emphasis[b].gain->get(), emphasis[b].frequency->get(), emphasis[b].q->get() };
        return all;
    }

    // The frozen reduction as you hear it: with Strength, the limits and the emphasis.
    Curve frozenCurve() const
    {
        Curve curve {};
        Amounts now;
        now.set (strength->get() / 100.0f, low->get(), high->get(), bands());
        const int count = numChannels;
        int held = 0;
        for (int c = 0; c < count; ++c)
            if (reductions[(size_t) c].holding)
            {
                ++held;
                for (int b = 0; b < Reduction::bins; ++b)
                    curve[(size_t) b] += juce::jmin (60.0f, now.applied[b] * reductions[(size_t) c].shown (b));
            }
        for (auto& db : curve)
            db /= (float) juce::jmax (1, held);
        return curve;
    }

    const juce::String getName() const override { return "De-Staticer"; }
    double getTailLengthSeconds() const override { return (Cleaner::delay + Fill::delay) / 48000.0; }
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
    struct EmphasisBand { juce::AudioParameterFloat *gain = nullptr, *frequency = nullptr, *q = nullptr; };
    std::array<EmphasisBand, std::tuple_size<Bands>::value> emphasis;  // low shelf, three bells, high shelf
    std::atomic<int> preview { -1 };  // the band that one hears alone. Only while the window is open, and never in a render.
    juce::AudioParameterBool* listenFill = nullptr;
    juce::AudioParameterFloat* fillAmount = nullptr;
    juce::AudioParameterFloat* fillDrive = nullptr;
    juce::AudioParameterFloat* fillTone = nullptr;
    juce::AudioParameterFloat* fillMemory = nullptr;
    juce::AudioParameterFloat* fillSmooth = nullptr;
    juce::AudioParameterFloat* fillWidth = nullptr;
    juce::AudioParameterFloat* fillLows = nullptr;
    juce::AudioParameterFloat* fillMovement = nullptr;
    juce::AudioParameterChoice* fillPlayback = nullptr;
    juce::AudioParameterChoice* fillRendering = nullptr;
    enum Function { removeStatic, equalizer, saturator };
    juce::AudioParameterChoice* function = nullptr;
    juce::AudioParameterBool* autoGain = nullptr;
    std::atomic<float> makeup { 1.0f };  // the auto gain
    std::atomic<bool> fillOpen { false };  // its part of the window
    std::atomic<int> proQBands { 0 };  // the bands in Pro-Q that are ours, one bit each, see Reaper::add()
    std::atomic<float> fillPeak { 0.0f };  // the highest since the window looked
    std::atomic<bool> works { true };
    std::atomic<int> windowWidth { 680 }, windowHeight { 724 };

    // For the window. The frozen reduction lives here too, so it survives a stop of the DAW.
    std::array<Reduction, 2> reductions;
    std::array<FillMemory, 2> fillMemories;
    std::atomic<int> numChannels { 2 };
    std::atomic<float> emphasisPeak { 0.0f };  // of the sound with the emphasis as an equalizer: the highest since the window looked, 1 is 0 dB
    std::atomic<bool> letThrough { false };  // the start of a note passed without reduction

private:
    using Weights = std::array<std::array<float, Network::numWeights>, 3>;  // normal, gentle and gentler

    struct Settings
    {
        float wet, pause;
        bool listening;
        int network, function;
        Bands emphasis;
        const float* amounts;
        FillSettings fill;
        bool listenFill;
        int preview;
        float gainFrom, gainTo;
    };
    struct Peaks { float emphasis, fill; };

    void process (juce::AudioBuffer<float>& audio, bool bypassed)
    {
        const juce::ScopedNoDenormals noDenormals;
        if (channels.empty())
            return;
        const int job = bypassed ? removeStatic : function->getIndex();
        amounts.set (strength->get() / 100.0f, low->get(), high->get(), bands());
        Settings settings { bypassed ? 0.0f : 1.0f, pause->get(), listen->get() && ! bypassed, mode->getIndex(), job, bands(), amounts.applied, {},
                            listenFill->get() && isFilling() && job == removeStatic && ! bypassed,
                            bypassed || isNonRealtime() ? -1 : preview.load(), gainNow, gainNow };
        auto& f = settings.fill;
        f.whole = function->getIndex() == saturator;
        f.on = ! bypassed && (f.whole || (job == removeStatic && isFilling() && strength->get() > 0.0f));
        f.amount = fillAmount->get() / 100.0f;
        f.drive = fillDrive->get() / 100.0f;
        f.tone = fillTone->get() / 100.0f;
        f.memory = fillMemory->get() / 100.0f;
        f.smooth = fillSmooth->get() / 100.0f;
        f.width = fillWidth->get() / 100.0f;
        f.quality = 1 << (isNonRealtime() ? fillRendering : fillPlayback)->getIndex();
        f.amounts = amounts.wanted;
        f.lows = fillLows->get();
        f.movement = fillMovement->get() / 100.0f;
        // The movement of the fill belongs to the place in the song, so every render is the same.
        juce::int64 time = 0;
        if (auto* host = getPlayHead())
            if (const auto now = host->getPosition(); now.hasValue() && now->getIsPlaying() && now->getTimeInSamples().hasValue())
            {
                settings.fill.playing = true;
                time = *now->getTimeInSamples();
            }
        const int hold = juce::roundToInt (attack->get() * samplesPerMs);
        const int count = juce::jmin (audio.getNumChannels(), (int) channels.size());
        Reduction::freeze (reductions, count, freeze->get(), amounts.applied);
        std::array<float, piece> gates;
        for (int start = 0; start < audio.getNumSamples(); start += piece)
        {
            const int n = juce::jmin (piece, audio.getNumSamples() - start);
            settings.fill.time = time + start;
            const float* inputs[2] {};
            for (int c = 0; c < count; ++c)
                inputs[c] = audio.getReadPointer (c, start);
            for (int i = 0; i < n; ++i)
                gates[(size_t) i] = transients.next (inputs, count, i, hold);
            if (*std::min_element (gates.begin(), gates.begin() + n) < 0.5f)
                letThrough = true;
            settings.gainFrom = gainNow;
            settings.gainTo = gainNow = nextGain (n, count, job, ! bypassed && autoGain->get() && job != saturator);
            for (int c = 0; c < count; ++c)
            {
                const auto peak = channels[(size_t) c]->process (audio.getWritePointer (c, start), n, gates.data(), settings);
                if (peak.emphasis > emphasisPeak)
                    emphasisPeak = peak.emphasis;
                if (peak.fill > fillPeak)
                    fillPeak = peak.fill;
            }
        }
    }

    // The auto gain moves slowly, so it does not follow the notes. With Freeze and as an equalizer it
    // stands still, and only follows the settings.
    float nextGain (int samples, int count, int job, bool on)
    {
        const float ms = (float) samples / samplesPerMs;
        if ((sinceMakeup += samples) >= 1024)
        {
            sinceMakeup = 0;
            const bool still = reductions[0].holding || job == equalizer;
            const float wanted = still || reductions[0].heard >= Reduction::neededBlocks ? makeupGain (reductions, count, amounts, job == equalizer) : 0.0f;
            if (wanted > 0.0f)
                makeup = makeup * std::pow (wanted / makeup, 1.0f - std::exp (-1024.0f / samplesPerMs / (still ? 60.0f : 1000.0f)));
        }
        const float target = on ? makeup.load() : 1.0f, next = target + (gainNow - target) * std::exp (-ms / 20.0f);
        return std::abs (next - target) < 1e-5f ? target : next;
    }

    static constexpr int piece = 256;  // samples that are processed in one go

    struct AnyChannel
    {
        virtual ~AnyChannel() = default;
        virtual void reset() = 0;
        // Returns the peaks of the equalizer and of the fill.
        virtual Peaks process (float* samples, int count, const float* gates, const Settings&) = 0;
    };

    // All networks and other methods, plus the untouched sound with the same delay, for the bypass and the attack.
    // Only the chosen one works. After a change the new one first listens for a while,
    // because it has to get to know the sound. Then the sound fades over to it.
    template <typename Engine>
    struct Channel final : AnyChannel
    {
        Channel (const Weights& w, Reduction& r, FillMemory& m, int number)
            : engines { Engine (w[0].data()), Engine (w[1].data()), Engine (w[2].data()),
                       Engine (Finder::peaks), Engine (Finder::variance), Engine (Finder::covariance) }, reduction (r), memory (m), filler (Engine::rate / 48000, number) {}
        void reset() override
        {
            for (auto& e : engines)
                e.reset();
            area.reset();
            filler.reset();
            filled = 0.0f;
            dry.fill (0.0f);
            place = 0;
            started = changing = false;
            fade = 0.0f;
            settling = 0;
        }
        Peaks process (float* samples, int n, const float* gates, const Settings& s) override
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
            for (int e = 0; e < modes; ++e)
            {
                engines[e].setReduction (&reduction, e == active);
                engines[e].setPause (s.pause);
                engines[e].setAmounts (s.amounts);
            }
            std::copy (samples, samples + n, clean.begin());
            if (changing)
                std::copy (clean.begin(), clean.begin() + n, other.begin());
            engines[active].process (clean.data(), n);
            if (changing)
                fadeOver (n, s.network);
            for (int i = 0; i < n; ++i)
            {
                const float old = std::exchange (dry[(size_t) place], samples[i]);
                place = (place + 1) % Engine::delay;
                move (wet, s.wet);
                before[(size_t) i] = old;
                shares[(size_t) i] = wet * gates[i];
                clean[(size_t) i] = old + shares[(size_t) i] * (clean[(size_t) i] - old);
            }

            // Before it is switched off, gets another quality or does something else, the fill fades out.
            // Afterwards it is silent for a moment. It also works while it is not heard, so it already
            // knows the music when one switches it on or presses Freeze.
            auto f = s.fill;
            const bool same = f.quality == quality && f.whole == whole;
            if (! same && filled <= 0.0f)
            {
                quality = f.quality;
                whole = f.whole;
                settling = (Fill::delay + Fill::window) * (Engine::rate / 48000);
            }
            else
                settling = juce::jmax (0, settling - n);
            const bool wanted = f.on && same && settling == 0;
            f.quality = quality;
            f.whole = whole;
            f.keep = &memory;
            f.curve = reduction.holding ? reduction.applied : nullptr;
            f.on = whole || s.fill.on || filled > 0.0f || ! (f.curve != nullptr && memory.held);
            if (f.drive > 0.0f)
                lastDrive = f.drive;
            f.drive = lastDrive;
            const float most = whole ? f.amount * juce::jmin (1.0f, 10.0f * s.fill.drive) : 1.0f;
            filler.process (before.data(), clean.data(), shares.data(), holes.data(), n, f);

            const bool equalizes = s.function == equalizer;
            if (equalizes && equalized <= 0.0f)
                equalize.reset();
            if (equalizes || equalized > 0.0f)
            {
                std::copy (before.begin(), before.begin() + n, other.begin());
                equalize.process (other.data(), n, s.emphasis);
            }
            Peaks peaks { 0.0f, 0.0f };
            for (int i = 0; i < n; ++i)
            {
                move (filled, wanted ? 1.0f : 0.0f);
                move (share, most);
                move (equalized, equalizes ? 1.0f : 0.0f);
                move (removed, s.listening ? 1.0f : 0.0f);
                move (alone, s.listenFill ? 1.0f : 0.0f);
                const float gain = s.gainFrom + (s.gainTo - s.gainFrom) * (float) (i + 1) / (float) n;
                float result = clean[(size_t) i], add = filled * holes[(size_t) i];
                if (whole)
                {
                    const float mixed = before[(size_t) i] + share * (holes[(size_t) i] - before[(size_t) i]);  // without drive: the input
                    result += filled * (mixed - result);
                    add = 0.0f;
                }
                if (equalized > 0.0f)
                {
                    result += equalized * (other[(size_t) i] - result);
                    peaks.emphasis = juce::jmax (peaks.emphasis, std::abs (gain * other[(size_t) i]));
                }
                peaks.fill = juce::jmax (peaks.fill, std::abs (gain * add));
                samples[i] = gain * (result + add);
                samples[i] += removed * (before[(size_t) i] - result - samples[i]);  // at 1: only what is removed
                samples[i] += alone * (gain * add - samples[i]);
                before[(size_t) i] -= removed * result;  // for the preview: what comes in, or in Delta what is removed
            }
            area.process (before.data(), samples, n, s.preview, s.emphasis);
            return peaks;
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
        static constexpr int modes = 6;
        Engine engines[modes];
        Reduction& reduction;
        FillMemory& memory;
        Equalizer equalize { (double) Engine::rate };
        Preview area { (double) Engine::rate };
        std::array<float, Engine::delay> dry {};
        Fill filler;
        std::array<float, piece> clean {}, other {}, before {}, holes {}, shares {};
        int place = 0, active = 0, next = 0, heard = 0;
        bool started = false, changing = false;
        float wet = 1.0f, removed = 0.0f, fade = 0.0f, filled = 0.0f, alone = 0.0f, equalized = 0.0f, share = 1.0f, lastDrive = 0.5f;
        int quality = 2, settling = 0;
        bool whole = false;
    };

    juce::CriticalSection trackLock;
    juce::String trackName;
    Weights weights {};
    std::vector<std::unique_ptr<AnyChannel>> channels;
    Transients transients;
    Amounts amounts;
    float samplesPerMs = 48.0f, gainNow = 1.0f;
    int sinceMakeup = 0;
};

class Editor final : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit Editor (Plugin& p)
        : AudioProcessorEditor (p), plugin (p), bypassLink (*p.bypass, button), listenLink (*p.listen, listenButton),
          freezeLink (*p.freeze, freezeButton), strengthLink (*p.strength, strength),
          attackLink (*p.attack, attack), lowLink (*p.low, low), highLink (*p.high, high),
          pauseLink (*p.pause, pause),
          listenFillLink (*p.listenFill, listenFillButton),
          fillAmountLink (*p.fillAmount, fillAmount), fillDriveLink (*p.fillDrive, fillDrive), fillToneLink (*p.fillTone, fillTone),
          fillMemoryLink (*p.fillMemory, fillMemory), fillSmoothLink (*p.fillSmooth, fillSmooth), fillWidthLink (*p.fillWidth, fillWidth), fillLowsLink (*p.fillLows, fillLows),
          fillMovementLink (*p.fillMovement, fillMovement),
          autoGainLink (*p.autoGain, autoGainButton),
          functionLink (*p.function, [this] (float v) { showFunction (juce::roundToInt (v)); }),
          modeLink (*p.mode, modeBox), playbackLink (*p.fillPlayback, playbackBox), renderingLink (*p.fillRendering, renderingBox)
    {
        for (juce::Component* c : std::initializer_list<juce::Component*> { &button, &listenButton, &freezeButton, &modeBox,
                                                                            &modeTitle, &picture, &meter, &message, &exportButton,
                                                                            &fillArrow, &fillLevel, &equalizerButton, &saturatorButton, &autoGainButton })
            addAndMakeVisible (c);
        modeBox.setTooltip ("Neural: a trained network finds the static. The others look at the last 8 seconds, without the pauses. "
                            "Peaks: peaks of the spectrum that stay while the notes change, up to 8, are pulled down to the peaks around them. "
                            "Variance: small bands whose loudness hardly changes are turned down. "
                            "Covariance: small bands that do not get louder and quieter together with all the others are turned down.");
        listenButton.setTooltip ("You hear only what is removed.");
        equalizerButton.setTooltip ("Turns the plugin into an equalizer: you hear the emphasis curve on the sound that comes in, and nothing else is done. It is saved and rendered.");
        saturatorButton.setTooltip ("Turns the plugin into a saturator: Fill drive and the Fill settings work on the whole sound that comes in, as loud as it was. Amount mixes it. It is saved and rendered.");
        autoGainButton.setTooltip ("Makes the result about as loud as the input, so Bypass is a fair comparison. The fill does not count, so it may still get louder with more than 100 % drive.");
        for (auto [functionButton, job] : { std::pair (&equalizerButton, (int) Plugin::equalizer), std::pair (&saturatorButton, (int) Plugin::saturator) })
        {
            functionButton->setColour (juce::TextButton::buttonOnColourId, colours::blue);
            functionButton->onClick = [this, functionButton = functionButton, job = job]
            {
                functionLink.setValueAsCompleteGesture ((float) (functionButton->getToggleState() ? (int) Plugin::removeStatic : job));
            };
        }
        functionLink.sendInitialUpdate();
        const auto addSlider = [this] (juce::Slider& slider, juce::Label& title, const char* unit, double normal, const char* help)
        {
            addAndMakeVisible (slider);
            addAndMakeVisible (title);
            slider.setTextValueSuffix (unit);
            slider.setDoubleClickReturnValue (true, normal);
            slider.setTooltip (help);
        };
        addSlider (attack, attackTitle, " ms", 0.0, "The start of every note passes without reduction for this long. 0 switches it off.");
        addSlider (strength, strengthTitle, " %", 100.0, "Makes every correction weaker, in dB. For only one area, use the emphasis.");
        for (size_t b = 0; b < bandSliders.size(); ++b)
        {
            auto& s = bandSliders[b];
            const auto& band = plugin.emphasis[b];
            for (auto& [slider, parameter] : std::initializer_list<std::pair<juce::Slider*, juce::AudioParameterFloat*>> {
                     { &s.gain, band.gain }, { &s.frequency, band.frequency }, { &s.q, band.q } })
                bandLinks.push_back (std::make_unique<juce::SliderParameterAttachment> (*parameter, *slider));
        }
        addSlider (fillDrive, fillDriveTitle, "", 0.0, "Fills the holes of the reduction with harmonics of the music itself, like a tape machine and a transformer. "
                                                       "0 switches it off. Up to 100 % the harmonics get denser and stay below the music. "
                                                       "Above 100 % they also get louder, until you hear them over the music.");
        fillDrive.textFromValueFunction = [] (double v) { return v < 0.5 ? juce::String ("Off") : juce::String (juce::roundToInt (v)) + " %"; };
        fillDrive.updateText();
        addSlider (fillAmount, fillAmountTitle, " %", 100.0, "How much is filled in. At 100 % it gets almost as loud as the music around the hole, or louder with a drive above 100 %.");
        addSlider (fillTone, fillToneTitle, " %", 50.0, "0 is dark: transformer, bold lows. 100 is bright: tape, airy highs.");
        addSlider (fillMemory, fillMemoryTitle, " %", 50.0, "How much the tape and the transformer remember: magnetic hysteresis, core flux, bias shift and self-erasure.");
        addSlider (fillSmooth, fillSmoothTitle, " %", 50.0, "Rounds off short peaks. The fill still follows the music.");
        addSlider (fillWidth, fillWidthTitle, " %", 0.0, "0 fills exactly the holes. More also fills next to them.");
        addSlider (fillLows, fillLowsTitle, " dB", 0.0, "A very gentle low shelf in front of the tape and the transformer. More lows make thicker harmonics, less make them clearer. "
                                                        "It does not make the fill itself louder.");
        addSlider (fillMovement, fillMovementTitle, " %", 0.0, "Makes the fill live, like a real machine: flutter, breathing highs, grain that follows the music, and a bias that drifts, "
                                                               "all a bit different on the left and right. Up to 100 % it is subtle, then you clearly hear it, and from 190 % it is too much.");
        for (auto* s : { &fillAmount, &fillTone, &fillLows, &fillMemory, &fillSmooth, &fillWidth, &fillMovement })
            s->setTextBoxStyle (juce::Slider::TextBoxRight, false, 54, 20);
        for (juce::Component* c : std::initializer_list<juce::Component*> { &playbackTitle, &playbackBox, &renderingTitle, &renderingBox, &listenFillButton })
            addAndMakeVisible (c);
        listenFillButton.setTooltip ("You hear only the fill. It is not saved.");
        listenFillButton.setClickingTogglesState (true);
        listenFillButton.setColour (juce::TextButton::buttonOnColourId, colours::blue);
        for (auto* box : { &playbackBox, &renderingBox })
            box->setTooltip ("How well the saturation avoids aliasing. All use ADAA. High adds 2x oversampling, Highest 4x.");
        fillLevel.setJustificationType (juce::Justification::centredRight);
        fillLevel.setColour (juce::Label::textColourId, colours::quiet);
        fillLevel.setInterceptsMouseClicks (false, false);  // the whole line opens the settings
        fillArrow.onClick = [this]
        {
            plugin.fillOpen = ! plugin.fillOpen;
            const int height = getHeight() + (plugin.fillOpen ? fillHeight : -fillHeight);
            showFill();
            setSize (getWidth(), juce::jlimit (lowest(), 1600, height));
            resized();
        };
        pause.setDoubleClickReturnValue (true, -30.0);
        freezeButton.setClickingTogglesState (true);
        freezeButton.setColour (juce::TextButton::buttonOnColourId, colours::blue);
        freezeButton.setTooltip ("Keeps the reduction as the curve shows it, until you switch it off.");
        exportButton.setTooltip ("The frozen reduction for a normal equalizer: one band for every resonance in Pro-Q 4, or up to 4 main dips in ReaEQ. Needs Freeze.");
        exportButton.onClick = [this] { showExports(); };
        message.setJustificationType (juce::Justification::centred);
        const int width = plugin.windowWidth, height = plugin.windowHeight;  // resized() changes them
        setResizable (true, true);
        showFill();
        setSize (juce::jlimit (640, 2400, width), juce::jlimit (lowest(), 1600, height));
        timerCallback();
        startTimerHz (30);
    }
    void paint (juce::Graphics& g) override
    {
        g.fillAll (getLookAndFeel().findColour (juce::ResizableWindow::backgroundColourId));
        g.setColour (colours::surface);
        g.fillRect (fillHeader);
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
        area.removeFromBottom (8);
        auto fillPart = area.removeFromBottom (headerHeight + (plugin.fillOpen ? fillHeight : 0)).withTrimmedTop (4);
        fillHeader = fillPart.removeFromTop (headerHeight - 4);
        fillArrow.setBounds (fillHeader);
        fillLevel.setBounds (fillHeader.reduced (4, 2).removeFromRight (150));
        auto sliders = area.removeFromBottom (3 * 30);
        area.removeFromBottom (6);
        auto functions = area.removeFromBottom (28);
        equalizerButton.setBounds (functions.removeFromLeft (170));
        functions.removeFromLeft (8);
        saturatorButton.setBounds (functions.removeFromLeft (170));
        functions.removeFromLeft (16);
        autoGainButton.setBounds (functions);
        area.removeFromBottom (6);
        if (plugin.fillOpen)
        {
            fillPart.removeFromTop (6);
            const auto place = [&fillPart] (std::initializer_list<std::pair<juce::Label*, juce::Slider*>> three)
            {
                auto line = fillPart.removeFromTop (30);
                const int width = line.getWidth() / 3;
                for (auto& [title, slider] : three)
                {
                    auto spot = line.removeFromLeft (width);
                    title->setBounds (spot.removeFromLeft (70));
                    slider->setBounds (spot.withTrimmedRight (slider == three.end()[-1].second ? 0 : 8));
                }
            };
            place ({ { &fillAmountTitle, &fillAmount }, { &fillToneTitle, &fillTone }, { &fillLowsTitle, &fillLows } });
            place ({ { &fillMemoryTitle, &fillMemory }, { &fillSmoothTitle, &fillSmooth }, { &fillWidthTitle, &fillWidth } });
            auto wide = fillPart.removeFromTop (30);
            fillMovementTitle.setBounds (wide.removeFromLeft (80));
            fillMovement.setBounds (wide);
            fillPart.removeFromTop (3);
            listenFillButton.setBounds (fillPart.removeFromRight (130));
            fillPart.removeFromRight (12);
            const int half = fillPart.getWidth() / 2;
            for (auto& [title, box] : std::initializer_list<std::pair<juce::Label*, juce::ComboBox*>> {
                     { &playbackTitle, &playbackBox }, { &renderingTitle, &renderingBox } })
            {
                auto spot = fillPart.removeFromLeft (half).withTrimmedRight (8);
                title->setBounds (spot.removeFromLeft (76));
                box->setBounds (spot);
            }
        }
        picture.setBounds (area);  // gets all the space that is left
        for (auto& [title, slider] : std::initializer_list<std::pair<juce::Label*, juce::Slider*>> {
                 { &attackTitle, &attack }, { &strengthTitle, &strength }, { &fillDriveTitle, &fillDrive } })
        {
            auto line = sliders.removeFromTop (30);
            title->setBounds (line.removeFromLeft (80));
            slider->setBounds (line);
        }
    }

private:
    static constexpr int headerHeight = 32, fillHeight = 6 + 3 * 30 + 3 + 26;  // closed, and what opening adds
    int lowest() const { return 548 + headerHeight + (plugin.fillOpen ? fillHeight : 0); }
    void showFill()
    {
        const bool open = plugin.fillOpen;
        fillArrow.open = open;
        fillArrow.repaint();
        for (juce::Component* c : std::initializer_list<juce::Component*> {
                 &fillAmount, &fillTone, &fillLows, &fillMemory, &fillSmooth, &fillWidth, &fillAmountTitle, &fillToneTitle, &fillLowsTitle,
                 &fillMemoryTitle, &fillSmoothTitle, &fillWidthTitle, &fillMovement, &fillMovementTitle,
                 &playbackTitle, &playbackBox, &renderingTitle, &renderingBox, &listenFillButton })
            c->setVisible (open);
        setResizeLimits (640, lowest(), 2400, 1600);
    }
    void showFunction (int job)
    {
        equalizerButton.setToggleState (job == Plugin::equalizer, juce::dontSendNotification);
        saturatorButton.setToggleState (job == Plugin::saturator, juce::dontSendNotification);
        emphasis.isEqualizer = job == Plugin::equalizer;
    }
    void timerCallback() override
    {
        const int job = plugin.function->getIndex();
        const bool frozen = plugin.freeze->get(), holding = plugin.reductions[0].holding;
        emphasis.update (plugin.emphasisPeak.exchange (0.0f));
        picture.update (plugin.works ? plugin.numChannels.load() : 0, plugin.bypass->get(), frozen && holding,
                        plugin.strength->get() / 100.0f);
        meter.update (plugin.reductions, plugin.numChannels);
        const bool filling = plugin.isFilling() && job == Plugin::removeStatic;
        autoGainButton.setButtonText (! plugin.autoGain->get() ? juce::String ("Auto gain")
                                      : job == Plugin::saturator ? juce::String ("Auto gain: the saturator has its own")
                                                                 : "Auto gain: " + decibels (juce::Decibels::gainToDecibels (plugin.makeup.load())));
        fillShown = juce::jmax (plugin.fillPeak.exchange (0.0f), 0.9f * fillShown);  // falls slowly
        fillLevel.setText (job == Plugin::saturator ? juce::String (plugin.isFilling() ? "on the whole sound" : "needs Fill drive")
                           : ! filling ? juce::String ("off") : fillShown < 0.0001f ? juce::String ("nothing to fill")
                                                      : "fill: " + juce::String (juce::roundToInt (juce::Decibels::gainToDecibels (fillShown))) + " dB",
                           juce::dontSendNotification);
        listenFillButton.setEnabled (filling);
        freezeButton.setButtonText (! frozen ? "Freeze" : holding ? "Frozen" : "Freeze: listening...");
        light = plugin.letThrough.exchange (false) ? 4 : juce::jmax (0, light - 1);
        attackTitle.setColour (juce::Label::textColourId, light > 0 ? colours::amber : colours::text);
        const auto curve = frozen && holding ? plugin.frozenCurve() : Curve {};
        if (curve != dipsOf)
        {
            dipsOf = curve;
            resonances = findResonances (curve);
            picture.setDips (resonances);
        }
        exportButton.setEnabled (! resonances.dips.empty());
        noteTime = juce::jmax (0, noteTime - 1);
        message.setText (noteTime > 0 ? note
                         : ! plugin.works ? juce::String ("Not working: set the project to 48 or 96 kHz")
                         : job == Plugin::equalizer ? juce::String ("Only an equalizer now: no static is removed")
                         : job == Plugin::saturator ? juce::String ("Only a saturator now: no static is removed")
                                                    : juce::String ("Working. Delay: 142 ms"),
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
            const auto main = findDips (dipsOf);
            menu.addItem ("To FabFilter Pro-Q 4", [this] { addEqualizer (Reaper::Equalizer::proQ, resonances.dips); });
            menu.addItem ("To ReaEQ", ! main.empty(), false, [this, main] { addEqualizer (Reaper::Equalizer::reaEQ, main); });
            menu.addSeparator();
        }
        menu.addItem ("Save as Pro-Q 4 preset", [this]
        {
            const auto file = ProQ::save (resonances.dips, plugin.getTrackName());
            show (file == juce::File() ? "Not saved. Is this folder there? " + ProQ::folder().getFullPathName()
                                       : "Saved in Pro-Q 4 under De-Staticer: " + file.getFileNameWithoutExtension());
        });
        menu.showMenuAsync (juce::PopupMenu::Options().withTargetComponent (exportButton).withDeletionCheck (*this));
    }
    // Later, not inside the click: Reaper may close this window when it adds a plugin.
    void addEqualizer (Reaper::Equalizer kind, const std::vector<Dip>& dips)
    {
        juce::MessageManager::callAsync ([window = juce::Component::SafePointer<Editor> (this), kind, dips]
        {
            if (window == nullptr)
                return;
            int bands = window->plugin.proQBands;
            const auto problem = window->plugin.inReaper.add (kind, dips, bands);
            if (window != nullptr)
                window->plugin.proQBands = bands;
            if (window != nullptr)
                window->show (problem.isEmpty() ? "The equalizer is behind this plugin, which is now bypassed" : problem);
        });
    }
    struct ModeBox final : juce::ComboBox  // needs its choices before it is linked
    {
        ModeBox() { addItemList ({ "Neural normal: removes the most", "Neural gentle: protects music", "Neural gentler: safest for music",
                                  "Peaks: the major resonances", "Variance: what never changes", "Covariance: ignores the music" }, 1); }
    };
    struct Slider final : juce::Slider
    {
        Slider() : juce::Slider (LinearHorizontal, TextBoxRight) {}
    };
    struct QualityBox final : juce::ComboBox
    {
        QualityBox() { addItemList ({ "Light", "High", "Highest" }, 1); }
    };
    struct Arrow final : juce::Button
    {
        Arrow() : juce::Button ("Settings of the fill") {}
        void paintButton (juce::Graphics& g, bool over, bool) override
        {
            const auto colour = over ? juce::Colours::white : colours::text;
            g.setColour (colour);
            g.setFont (15.0f);
            g.drawText ("Fill settings", getLocalBounds().withTrimmedLeft (34), juce::Justification::centredLeft);
            juce::Path p;
            if (open)
                p.addTriangle (0.0f, 0.0f, 12.0f, 0.0f, 6.0f, 8.0f);
            else
                p.addTriangle (0.0f, 0.0f, 8.0f, 6.0f, 0.0f, 12.0f);
            g.fillPath (p, p.getTransformToScaleToFit (getLocalBounds().removeFromLeft (34).toFloat().withSizeKeepingCentre (12.0f, 12.0f), true));
        }
        bool open = false;
    };
    Plugin& plugin;
    int light = 0;
    float fillShown = 0.0f;
    juce::Rectangle<int> fillHeader;
    Arrow fillArrow;
    juce::TextButton listenFillButton { "Listen to fill" };
    juce::Label fillLevel;
    QualityBox playbackBox, renderingBox;
    juce::ToggleButton button { "Bypass" }, listenButton { "Delta" }, autoGainButton { "Auto gain" };
    juce::TextButton equalizerButton { "Emphasis as equalizer" }, saturatorButton { "Fill drive as saturator" };
    juce::TextButton freezeButton { "Freeze" }, exportButton { "Export..." };
    Resonances resonances;  // of the frozen reduction
    Curve dipsOf {};
    juce::String note;
    int noteTime = 0;
    Slider attack, strength;
    std::array<BandSliders, EmphasisCurve::count> bandSliders;
    Slider fillAmount, fillDrive, fillTone, fillLows, fillMemory, fillSmooth, fillWidth, fillMovement;
    Slider low, high, pause;  // never shown: they connect the lines in the pictures to the settings
    EmphasisCurve emphasis { bandSliders };
    ReductionPicture picture { plugin.reductions, low, high, emphasis, plugin.preview };
    PauseMeter meter { pause };
    juce::TooltipWindow tooltips { this };
    juce::Label strengthTitle { {}, "Strength" },
                attackTitle { {}, "Attack" }, modeTitle { {}, "Mode" }, message,
                fillAmountTitle { {}, "Amount" }, fillDriveTitle { {}, "Fill drive" }, fillToneTitle { {}, "Tone" }, fillLowsTitle { {}, "Low shelf" },
                fillMemoryTitle { {}, "Memory" }, fillSmoothTitle { {}, "Smooth" }, fillWidthTitle { {}, "Width" }, fillMovementTitle { {}, "Movement" },
                playbackTitle { {}, "Playback" }, renderingTitle { {}, "Rendering" };
    ModeBox modeBox;
    juce::ButtonParameterAttachment bypassLink, listenLink, freezeLink;
    juce::SliderParameterAttachment strengthLink, attackLink, lowLink, highLink, pauseLink;
    std::vector<std::unique_ptr<juce::SliderParameterAttachment>> bandLinks;
    juce::ButtonParameterAttachment listenFillLink, autoGainLink;
    juce::ParameterAttachment functionLink;
    juce::SliderParameterAttachment fillAmountLink, fillDriveLink, fillToneLink, fillMemoryLink, fillSmoothLink, fillWidthLink, fillLowsLink, fillMovementLink;
    juce::ComboBoxParameterAttachment modeLink, playbackLink, renderingLink;
};

juce::AudioProcessorEditor* Plugin::createEditor() { return new Editor (*this); }

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Plugin(); }
