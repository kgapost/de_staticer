#include "Cleaner.h"
#include <algorithm>
#include <cmath>

namespace
{
constexpr double pi = 3.14159265358979323846;
constexpr double silence = 1e-10;         // -100 dB: nothing is playing
constexpr double muchLouder = 1e3;        // 30 dB: everything before was only the noise before the music
constexpr int shortestPause = 12;         // blocks: 0.25 seconds
constexpr double loudnessBlocks = 280.0;  // the loudness is measured over about 6 seconds
constexpr float trainedLoudness = 0.1f;
constexpr int networkTime = Cleaner::hop * 7 / 8;  // the rest is for the way back to audio

// How much quieter a frequency got. The small number leaves out what is too quiet to be heard.
float decibels (std::complex<float> before, std::complex<float> after)
{
    return 10.0f * std::log10 ((std::norm (before) + 1e-4f) / (std::norm (after) + 1e-4f));
}
}

Cleaner::Cleaner (const float* weights) : Cleaner (new Network (weights), nullptr) {}
Cleaner::Cleaner (Finder::Method method) : Cleaner (nullptr, new Finder (method)) {}

Cleaner::Cleaner (Network* n, Finder* f)
    : network (n), finder (f),
      shape (window), input (window), mix (window), ready (hop),
      spectrum (window), twiddle (window / 2)
{
    for (int i = 0; i < window; ++i)
        shape[(size_t) i] = (float) std::sqrt (0.5 - 0.5 * std::cos (2.0 * pi * i / window));
    for (int i = 0; i < window / 2; ++i)
        twiddle[(size_t) i] = { (float) std::cos (2.0 * pi * i / window), (float) -std::sin (2.0 * pi * i / window) };
    for (int s = 0; s < Network::numSteps; ++s)
        costTotal += Network::costOf (s);
    reset();
}

void Cleaner::reset()
{
    forget();
    for (auto* v : { &input, &mix, &ready })
        std::fill (v->begin(), v->end(), 0.0f);
    std::fill (spectrum.begin(), spectrum.end(), std::complex<float>());
    position = costDone = powerBlocks = quietBlocks = 0;
    nextStep = Network::numSteps;
    odd = false;
    silent = finished = true;
    volume = 0.0f;
    power = 0.0;
}

void Cleaner::forget()
{
    if (network != nullptr)
        network->reset();
    else
        finder->reset();
}

void Cleaner::setPause (float db)
{
    if (db != pauseDb)
        quietPart = std::pow (10.0, db / 10.0);
    pauseDb = db;
}

void Cleaner::process (float* samples, int count)
{
    while (count > 0)
    {
        const int n = std::min (count, hop - position);
        for (int i = 0; i < n; ++i)
        {
            input[(size_t) (hop + position + i)] = samples[i];
            samples[i] = ready[(size_t) (position + i)];
        }
        position += n;
        samples += n;
        count -= n;
        workUntil (position);
        if (position == hop)
        {
            std::copy (mix.begin(), mix.begin() + hop, ready.begin());
            std::copy (mix.begin() + hop, mix.end(), mix.begin());
            std::fill (mix.begin() + hop, mix.end(), 0.0f);
            startBlock();
            position = 0;
        }
    }
}

void Cleaner::workUntil (int now)
{
    while (nextStep < Network::numSteps && (long long) costDone * networkTime < (long long) costTotal * now)
    {
        costDone += Network::costOf (nextStep);
        network->step (nextStep++);
    }
    if (! finished && now >= networkTime)
        finishBlock();
}

// The network must not learn from a pause, or it would forget the static and get used to the quiet.
// A short gap is different: static that goes on is easy to hear there. So it learns at first, and
// goes back to what it knew before when the gap turns out to be a pause.
void Cleaner::notice (bool music)
{
    if (network == nullptr) {}  // the finder only learns from music
    else if (music ? quietBlocks > shortestPause : quietBlocks >= shortestPause)
        network->restore();
    else if (! music && quietBlocks == 0)
        network->save();
    quietBlocks = music ? 0 : std::min (quietBlocks + 1, shortestPause + 1);
}

// Follows the loudness of the music, but not into the pauses.
void Cleaner::updateVolume()
{
    double now = 0.0;
    for (int i = hop; i < window; ++i)
        now += (double) input[(size_t) i] * input[(size_t) i];
    now /= hop;
    if (reduction != nullptr && reports)
        reduction->level = (float) (10.0 * std::log10 (std::max (now, silence) / std::max (powerBlocks > 0 ? power : now, silence)));
    if (fixedVolume > 0.0f)
    {
        volume = fixedVolume;
        const double loudness = trainedLoudness / fixedVolume;
        notice (now >= quietPart * loudness * loudness);
        return;
    }
    const bool music = powerBlocks == 0 || now >= quietPart * power;
    notice (music);
    if (music)
    {
        if (powerBlocks > 0 && now > muchLouder * std::max (power, silence))
        {
            // So much louder than everything before? Then that was only the noise before the music.
            forget();
            powerBlocks = 0;
        }
        powerBlocks = std::min (powerBlocks + 1, 1000000);
        power += std::max (1.0 / loudnessBlocks, 1.0 / powerBlocks) * (now - power);
    }
    const auto next = (float) (trainedLoudness / std::sqrt (std::max (power, silence)));
    if (volume > 0.0f && network != nullptr)
        network->volumeChanged (std::log (next / volume));
    volume = next;
}

// Takes the newest window of audio. The network then works on it during the next hop.
void Cleaner::startBlock()
{
    double newest = 0.0;
    for (int i = 0; i < window; ++i)
    {
        spectrum[(size_t) i] = input[(size_t) i] * shape[(size_t) i];
        newest = std::max (newest, (double) std::abs (input[(size_t) i]));
    }
    // In complete silence there is nothing to do, and the network keeps what it knows.
    silent = newest * newest < silence;
    if (silent && reduction != nullptr && reports)
        reduction->level = -100.0f;
    if (! silent)
    {
        updateVolume();
        transform (false);
        for (int b = 0; b < Network::bins; ++b)
        {
            re[b] = volume * spectrum[(size_t) b].real();
            im[b] = volume * spectrum[(size_t) b].imag();
        }
        if (network != nullptr)
        {
            network->begin (re, im, odd);
            nextStep = costDone = 0;
        }
    }
    finished = false;
    odd = ! odd;
    std::copy (input.begin() + hop, input.end(), input.begin());
}

// Takes what the network or the finder wants, and applies the amounts and Freeze to it.
void Cleaner::correct()
{
    const bool report = reduction != nullptr && reports;
    if (report && quietBlocks == 0)
    {
        for (int b = 0; b < Network::bins; ++b)
        {
            const auto before = volume * spectrum[(size_t) b];
            reduction->learn (b, decibels (before, { re[b], im[b] }), std::norm (before) + 1e-4f);
        }
        reduction->learnt (amounts, volume);
    }
    const bool held = reduction != nullptr && reduction->holding;
    auto* row = report ? reduction->row[reduction->written % Reduction::rows] : nullptr;

    for (int b = 0; b < Network::bins; ++b)
    {
        const std::complex<float> before = volume * spectrum[(size_t) b], after (re[b], im[b]);
        const float amount = amounts != nullptr ? amounts[b] : 1.0f;
        auto result = after;
        float gain = 1.0f;
        if (held)
        {
            gain = std::pow (reduction->held[b].load (std::memory_order_relaxed), amount);
            result = before * gain;
            if (reports)
                reduction->applied[b] = gain;
        }
        else if (amount <= 0.0f)
            result = before;
        else if (amount != 1.0f)  // above 1 only what makes it quieter gets stronger
        {
            const float ratio = (std::abs (after) + 1e-9f) / (std::abs (before) + 1e-9f), less = std::min (1.0f, amount);
            result = before * std::polar (std::pow (ratio, ratio > 1.0f ? less : amount), less * std::arg (after * std::conj (before)));
        }
        re[b] = result.real();
        im[b] = result.imag();
        if (row != nullptr)
        {
            row[b].store (held ? -20.0f * std::log10 (std::max (1e-6f, gain)) : std::max (0.0f, decibels (before, result)), std::memory_order_relaxed);
        }
    }
    if (report)
        ++reduction->written;
}

void Cleaner::finishBlock()
{
    if (! silent)
    {
        if (network != nullptr)
            network->end (re, im);
        else
            finder->process (re, im, volume, quietBlocks == 0);
        correct();
        for (int b = 0; b < Network::bins; ++b)
        {
            const std::complex<float> v (re[b] / volume, b == 0 ? 0.0f : im[b] / volume);
            spectrum[(size_t) b] = v;
            if (b > 0)
                spectrum[(size_t) (window - b)] = std::conj (v);
        }
        transform (true);
    }
    for (int i = 0; i < window; ++i)
        mix[(size_t) i] += spectrum[(size_t) i].real() * shape[(size_t) i];
    finished = true;
}

void Cleaner::transform (bool inverse)
{
    for (int i = 1, j = 0; i < window; ++i)
    {
        int bit = window >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            std::swap (spectrum[(size_t) i], spectrum[(size_t) j]);
    }
    for (int length = 2; length <= window; length *= 2)
        for (int start = 0; start < window; start += length)
            for (int k = 0; k < length / 2; ++k)
            {
                const auto w = twiddle[(size_t) (k * (window / length))];
                const float wi = inverse ? -w.imag() : w.imag();
                auto& p = spectrum[(size_t) (start + k)];
                auto& q = spectrum[(size_t) (start + k + length / 2)];
                const std::complex<float> v (q.real() * w.real() - q.imag() * wi,
                                             q.real() * wi + q.imag() * w.real());
                q = p - v;
                p += v;
            }
    if (inverse)
        for (auto& v : spectrum)
            v /= (float) window;
}
