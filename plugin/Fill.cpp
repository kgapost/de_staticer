#include "Fill.h"
#include "Reduction.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace
{
constexpr double pi = 3.14159265358979323846;
constexpr float quiet = 1e-4f;       // leaves out what is too quiet to be heard, like in Cleaner.cpp
constexpr float loudness = 0.1f;
constexpr float shelfDb = 24.0f;     // how much less above 10 kHz gets into the saturation
constexpr float lowsHertz = 300.0f;  // where the low shelf in front of the saturation does half of its gain
constexpr float lift = 3.98107f;     // 6 dB: how much louder than next to the hole the harmonics may be made
constexpr float safe = 0.8f;         // up to 100 % drive the fill stays 1 dB below the music around the hole
constexpr float denserDb = 12.0f, louderDb = 24.0f;  // what 200 % drive adds to 100 %, before and after the saturation
constexpr float expand = 0.35f;      // how much more the fill moves than the music
constexpr float steadyDb = 12.0f;    // how much a standing tone is turned down

float decibelGain (float db) { return std::pow (10.0f, db / 20.0f); }

double bessel (double x)
{
    double sum = 1.0, term = 1.0;
    for (int k = 1; k < 60; ++k)
        sum += term *= (x / (2 * k)) * (x / (2 * k));
    return sum;
}

// A random number from -1 to 1 for every whole number. Always the same one, also in Python.
double chance (long long place, std::uint32_t seed)
{
    std::uint32_t h = (std::uint32_t) place * 0x9E3779B1u ^ seed * 0x85EBCA6Bu;
    h = (h ^ h >> 15) * 0x2C1B3C6Du;
    h = (h ^ h >> 12) * 0x297A2D39u;
    return (h ^ h >> 15) / 2147483648.0 - 1.0;
}

// A smooth random walk between -1 and 1 that gets a new direction at every whole x, and faster small ones on top.
double wander (double x, std::uint32_t seed)
{
    const auto smooth = [] (double y, std::uint32_t s)
    {
        const double n = std::floor (y), part = y - n;
        const double a = chance ((long long) n, s), b = chance ((long long) n + 1, s);
        return a + (b - a) * part * part * (3.0 - 2.0 * part);
    };
    return (smooth (x, seed) + 0.5 * smooth (2.7 * x, seed + 100)) / 1.5;
}

// How much a tone that stands still is turned down, in dB. moving is 0 if it is always equally loud.
float steadyGain (float mean, float logs)
{
    const float moving = 10.0f * (std::log10 (mean) - logs);
    return -steadyDb * std::clamp (1.0f - moving / 6.0f, 0.0f, 1.0f);
}

// Averages over the neighbours, a third of the way to them.
void soften (const float* in, float* out, int n)
{
    for (int b = 0; b < n; ++b)
        out[b] = 0.25f * in[std::max (0, b - 1)] + 0.5f * in[b] + 0.25f * in[std::min (n - 1, b + 1)];
}
}

Fourier::Fourier (int s) : size (s), twiddle ((size_t) s), swapped ((size_t) s)
{
    // The factors for every length follow each other, so they are read in order.
    for (int length = 2; length <= size; length *= 2)
        for (int k = 0; k < length / 2; ++k)
            twiddle[(size_t) (length / 2 + k)] = { (float) std::cos (2.0 * pi * k / length), (float) -std::sin (2.0 * pi * k / length) };
    for (int i = 1, j = 0; i < size; ++i)
    {
        int bit = size >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        swapped[(size_t) i] = j;
    }
}

void Fourier::run (std::complex<float>* data, bool inverse) const
{
    for (int i = 1; i < size; ++i)
        if (i < swapped[(size_t) i])
            std::swap (data[i], data[swapped[(size_t) i]]);
    const float sign = inverse ? -1.0f : 1.0f;
    for (int length = 2; length <= size; length *= 2)
    {
        const int middle = length / 2;
        const auto* w = twiddle.data() + middle;
        for (int start = 0; start < size; start += length)
        {
            auto* p = reinterpret_cast<float*> (data + start);
            auto* q = p + 2 * middle;
            for (int k = 0; k < middle; ++k)
            {
                const float wr = w[k].real(), wi = sign * w[k].imag();
                const float re = q[2 * k] * wr - q[2 * k + 1] * wi, im = q[2 * k] * wi + q[2 * k + 1] * wr;
                q[2 * k] = p[2 * k] - re;
                q[2 * k + 1] = p[2 * k + 1] - im;
                p[2 * k] += re;
                p[2 * k + 1] += im;
            }
        }
    }
}

// ---------------------------------------------------------------- saturation

void Saturation::prepare (double rate)
{
    const auto pole = [rate] (double f) { return (float) (1.0 - std::exp (-2.0 * pi * f / rate)); };
    tapeLow = pole (3000.0);
    eraseLow = pole (5000.0);
    slow = pole (1.0 / (2.0 * pi * 0.03));
    detect = pole (1.0 / (2.0 * pi * 0.003));
    fluxLow = pole (40.0);
    reset();
}

void Saturation::reset()
{
    low1 = low2 = low3 = loudHigh = level = flux = tapeBack = 0.0f;
    tape = core = {};
}

// "Plays" follow the sound like a gear with some free play, so the way up is another one than the way
// down. The curve is x / sqrt(1 + x^2). Between two samples, a play first stands still and then moves
// with the sound, so the average of the curve over this time is exact: anti-aliasing with
// antiderivatives (ADAA), including the memory. Nothing is divided by the tiny step between two samples.
float Saturation::Hysteresis::next (float x, const float* radii)
{
    const float step = 1.0f / std::max (std::abs (x - last), 1e-12f);
    float sum = 0.0f;
    for (int i = 0; i < plays; ++i)
    {
        const float a = play[i], b = std::min (std::max (a, x - radii[i]), x + radii[i]);
        const float share = std::min (1.0f, std::abs (b - a) * step);
        const float ra = std::sqrt (1.0f + a * a), rb = std::sqrt (1.0f + b * b);
        sum += (1.0f - share) * a / ra + share * (a + b) / (ra + rb);
        play[i] = b;
    }
    last = x;
    return sum / plays;
}

void Saturation::process (float* samples, int count, float drive, float tone, float memory, float from, float to, float trim)
{
    constexpr float highs = 1.8f, fluxes = 12.0f, direct = 0.15f;
    const float gain = decibelGain (-12.0f + 30.0f * std::min (drive, 1.0f) + denserDb * std::max (drive - 1.0f, 0.0f)) / loudness * trim;
    const float lifted = highs * (1.0f - tapeLow);
    const float coreGain = 1.0f / (fluxLow * (fluxes + direct / fluxLow));
    float radii[plays];
    for (int i = 0; i < plays; ++i)
        radii[i] = 0.9f * memory * (float) i / (plays - 1);
    for (int i = 0; i < count; ++i)
    {
        const float v = samples[i] * gain;
        level += slow * (std::abs (v) - level);
        const float bias = (0.5f * memory + from + (to - from) * (float) i / (float) count) * level;  // loud passages move the middle of the curve

        // Tape: the highs are lifted before and lowered after it. Loud highs erase themselves.
        low1 += tapeLow * (v - low1);
        const float x = v + highs * (v - low1);
        low2 += eraseLow * (x - low2);
        const float high = x - low2;
        loudHigh += detect * (std::abs (high) - loudHigh);
        const float y = tape.next (low2 + high / (1.0f + 1.5f * memory * loudHigh) + bias, radii);
        const float t = (y + lifted * tapeBack) / (1.0f + lifted);
        tapeBack += tapeLow * (t - tapeBack);

        // Transformer: the flux is the integral of the sound. After the core this is undone.
        flux += fluxLow * (v - flux);
        const float z = core.next (fluxes * flux + direct * v + 0.5f * bias, radii);
        const float c = (z - (1.0f - fluxLow) * low3) * coreGain;
        low3 = z;
        samples[i] = tone * t + (1.0f - tone) * c;
    }
}

Doubler::Doubler() : past ((size_t) (2 * half))
{
    for (int i = 0; i < half; ++i)  // only the odd places: the even ones are 0, and 1 in the middle
    {
        const double n = 2 * i + 1 - half, r = n / half;
        weight[i] = (float) (std::sin (0.5 * pi * n) / (0.5 * pi * n) * bessel (12.0 * std::sqrt (1.0 - r * r)) / bessel (12.0));
    }
}

void Doubler::reset() { std::fill (past.begin(), past.end(), 0.0f); }

void Doubler::process (const float* in, float* out, int count)
{
    // past: the last "half" samples, twice, so they can be read in one go
    for (int i = 0; i < count; ++i)
    {
        std::copy (past.begin() + 1, past.begin() + half, past.begin());
        past[half - 1] = in[i];
        float sum = 0.0f;
        for (int k = 0; k < half; ++k)
            sum += weight[k] * past[(size_t) k];
        out[2 * i] = past[half / 2 - 1];
        out[2 * i + 1] = sum;
    }
}

// ---------------------------------------------------------------- movement

float Movement::size (float normal, float most) const
{
    return amount <= 1.0f ? normal * amount : normal * std::pow (most / normal, amount - 1.0f);
}

double Movement::delay (double t) const
{
    const double wow = 48.0 * size (0.15f, 6.0f), flutter = 48.0 * size (0.02f, 2.0f), own = 48.0 * size (0.06f, 1.0f);
    return std::max (0.0, wow + flutter + own - early) + wow * wander (0.7 * t, 1) + flutter * wander (6.0 * t, 2)
         + own * wander (1.5 * t, 10 + right);
}

float Movement::bias (double t) const
{
    return size (0.4f, 2.0f) * (float) wander (0.35 * t, 30 + right) + side * size (0.05f, 0.3f);
}

float Movement::trim() const { return decibelGain (side * size (0.7f, 4.0f)); }

void Movement::breath (double t, const std::vector<float>& high, float* gains) const
{
    float three[3];  // areas that move on their own
    for (unsigned i = 0; i < 3; ++i)
        three[i] = (float) wander (1.7 * t, 20 + 2 * i + right);
    const float whole = size (4.0f, 18.0f), tilt = side * size (0.5f, 3.0f);
    for (size_t b = 0; b < high.size(); ++b)
    {
        const float place = 2.0f * high[b], most = whole * (0.25f + 0.75f * high[b]);
        const float move = three[0] * std::max (0.0f, 1.0f - place) + three[1] * (1.0f - std::abs (place - 1.0f)) + three[2] * std::max (0.0f, place - 1.0f);
        gains[b] = decibelGain (most * move + tilt * high[b] - 0.0158f * most * most);  // the last part keeps the average loudness
    }
}

std::complex<float> Movement::grain (long long frame, int bin) const
{
    const long long place = (frame * Fill::bins + bin) * 2;
    return { (float) chance (place, 40 + right), (float) chance (place + 1, 40 + right) };
}

// ---------------------------------------------------------------- fill

Fill::Fill (int t, int channel)
    : times (t), size (window * t), step (hop * t), fourier (size),
      beforeIn ((size_t) size), afterIn ((size_t) size), gateIn ((size_t) size), beforeLater ((size_t) (delay * t)), afterLater ((size_t) (delay * t)),
      copySum ((size_t) size), outSum ((size_t) size), grainSum ((size_t) size), grainNow ((size_t) step), ready ((size_t) step), latest ((size_t) ((past + 2 * ahead) * t + step)), richIn ((size_t) (4 * size)),
      upper ((size_t) (4 * step)), upper2 ((size_t) (4 * step)), waiting ((size_t) (late * t)), work ((size_t) (4 * size)), movement (channel), rich (bins)
{
    static_assert (Movement::early + Movement::taps / 2 <= ahead && FillMemory::bins == bins);
    for (int p = 0; p <= between; ++p)
        for (int k = 1 - Movement::taps / 2; k <= Movement::taps / 2; ++k)
        {
            const double x = k - (double) p / between, r = std::min (1.0, std::abs (x) / (Movement::taps / 2));
            reading.push_back ((float) ((std::abs (x) < 1e-9 ? 1.0 : std::sin (pi * x) / (pi * x)) * bessel (8.0 * std::sqrt (1.0 - r * r)) / bessel (8.0)));
        }
    for (int u : { 1, 2, 4 })
    {
        richFourier.emplace_back (size * u);
        std::vector<float> s ((size_t) (size * u));
        for (int i = 0; i < size * u; ++i)
            s[(size_t) i] = (float) std::sqrt (0.5 - 0.5 * std::cos (2.0 * pi * i / (size * u)));
        shapes.push_back (std::move (s));
    }
    lowShelf.assign (bins, 1.0f);
    for (auto* v : { &near, &farther, &shelf, &high, &depth, &power, &ceiling, &usual, &mean, &logs, &ear, &scratch[0], &scratch[1], &scratch[2], &scratch[3] })
        v->assign (bins, 0.0f);
    for (int i = 0; i < kept; ++i)
        for (auto* v : { &hole[i], &solid[i], &around[i] })
            v->assign (bins, 0.0f);
    for (int b = 0; b < bins; ++b)
    {
        const double f = std::max (1.0, b * 48000.0 / window);
        ear[(size_t) b] = earWeight (b);
        near[(size_t) b] = (float) std::exp (-1.0 / std::max (4.0, 0.12 * b));
        shelf[(size_t) b] = decibelGain ((float) (-shelfDb / (1.0 + std::pow (10000.0 / f, 8.0))));
        high[(size_t) b] = (float) std::clamp (std::log2 (f / 200.0) / std::log2 (40.0), 0.0, 1.0);
    }
    reset();
}

void Fill::reset()
{
    for (auto* v : { &beforeIn, &afterIn, &beforeLater, &afterLater, &usual, &mean, &logs })
        std::fill (v->begin(), v->end(), 0.0f);
    std::fill (gateIn.begin(), gateIn.end(), 1.0f);
    position = delayed = usualCount = steadyCount = 0;
    clock = 0.0;
    loudnesses[0] = {};  // but the other one stays, so the saturator sounds the same after a jump in the song
    clear();
}

// Forgets the sound, but not what was learnt from it.
void Fill::clear()
{
    for (auto* v : { &copySum, &outSum, &grainSum, &ready, &latest, &richIn, &waiting })
        std::fill (v->begin(), v->end(), 0.0f);
    for (int i = 0; i < kept; ++i)
    {
        for (auto* v : { &hole[i], &around[i], &solid[i] })
            std::fill (v->begin(), v->end(), 0.0f);
        volume[i] = 1.0f;
        music[i] = false;
        total[i] = heardPower[i] = 0.0f;
    }
    first.reset();
    second.reset();
    saturation.reset();
    waitingPlace = 0;
    usualPower = 0.0;
    envelope = 0.0f;
    frame = 0;
}

void Fill::process (float* before, float* after, const float* gates, float* fill, int count, const FillSettings& s)
{
    if (s.playing)
        clock = (double) s.time / times;
    while (count > 0)
    {
        const int n = std::min (count, step - position);
        for (int i = 0; i < n; ++i)
        {
            const auto to = (size_t) (size - step + position + i);
            beforeIn[to] = before[i];
            afterIn[to] = after[i];
            gateIn[to] = gates != nullptr ? gates[i] : 1.0f;
            before[i] = std::exchange (beforeLater[(size_t) delayed], before[i]);
            after[i] = std::exchange (afterLater[(size_t) delayed], after[i]);
            delayed = (delayed + 1) % (delay * times);
            fill[i] = ready[(size_t) (position + i)];
        }
        before += n;
        after += n;
        gates += gates != nullptr ? n : 0;
        fill += n;
        count -= n;
        position += n;
        clock += (double) n / times;
        if (position == step)
        {
            position = 0;
            block (s);
            for (auto* v : { &beforeIn, &afterIn, &gateIn })
                std::copy (v->begin() + step, v->end(), v->begin());
        }
    }
}

// Freeze: from now on nothing is learnt any more. If it has not heard enough yet, it first listens for a second.
void Fill::hold (const FillSettings& s)
{
    held = nullptr;
    if (s.keep == nullptr)
        return;
    if (s.curve == nullptr)
        s.keep->held = false;
    else if (! s.keep->held && steadyCount >= 94)
    {
        s.keep->loudness = (float) loudnesses[0].average;
        for (int b = 0; b < bins; ++b)
        {
            s.keep->usual[b] = usual[(size_t) b];
            s.keep->steady[b] = steadyGain (mean[(size_t) b], logs[(size_t) b]);
        }
        s.keep->held = true;
    }
    if (s.keep->held)
        held = s.keep;
}

void Fill::block (const FillSettings& s)
{
    hold (s);
    if (s.on != working || s.quality != quality || s.whole != whole)
    {
        clear();
        working = s.on;
        whole = s.whole;
        quality = s.quality;
        up = std::max (1, quality / times);
        saturation.prepare (48000.0 * times * up);
    }
    followLoudness();
    if (! working)
        return;
    if (s.smooth != smoothIs)
    {
        float sum = 0.0f;
        for (int o = -back; o <= later; ++o)
            sum += weights[o + back] = std::exp (-0.5f * (float) (o * o) / ((0.3f + 3.0f * s.smooth) * (0.3f + 3.0f * s.smooth)));
        for (auto& w : weights)
            w /= sum;
        smoothIs = s.smooth;
    }
    if (const float sound = s.drive + 10.0f * s.tone + 100.0f * s.memory + 1000.0f * s.lows; sound != soundIs)
    {
        soundIs = sound;
        matched = std::min (matched, 30);  // the saturation is louder or quieter now, so follow it quickly
    }
    if (s.lows != lowsIs)
    {
        for (int b = 0; b < bins; ++b)
            lowShelf[(size_t) b] = decibelGain (s.lows / (1.0f + (float) b * 48000.0f / window / lowsHertz));
        lowsIs = s.lows;
    }
    movement.amount = frame == 0 || std::abs (s.movement - movement.amount) < 0.001f ? s.movement
                                                                                     : movement.amount + 0.1f * (s.movement - movement.amount);
    frameTime = (clock - hop) / 48000.0;
    lookAtHoles (s);
    addHarmonics (s);
    loudEnough (s);
    addGrain();
    roundPeaks (whole ? 0.0f : s.smooth);
    ++frame;
}

// The noise gets its loudness from the music at every moment, so it starts and ends with the notes.
void Fill::addGrain()
{
    const float up = (float) (1.0 - std::exp (-1.0 / (0.001 * 48000.0 * times))), down = (float) (1.0 - std::exp (-1.0 / (0.02 * 48000.0 * times)));
    for (int i = 0; i < step; ++i)
    {
        const float now = (whole ? beforeLater : afterLater)[(size_t) ((delayed + ahead * times + i) % (delay * times))], power2 = now * now;
        envelope += (power2 > envelope ? up : down) * (power2 - envelope);
        ready[(size_t) i] += grainNow[(size_t) i] * std::sqrt (envelope);
    }
}

// Turns down what is louder for 4 ms than in the last 30 ms, by up to 12 dB. The flutter reads the sound a bit earlier or later.
void Fill::roundPeaks (float amount)
{
    const int wide = 2 * ahead * times, start = past * times;
    const double before = delayIs, begin = frameTime + (double) (hop - delay) / 48000.0;  // of the sound that comes out next
    const bool moves = movement.amount > 0.0f;
    delayIs = moves ? movement.delay (begin + hop / 48000.0) : 0.0;
    const double from = moves && frame == 0 ? movement.delay (begin) : before;
    std::copy (latest.begin() + step, latest.end(), latest.begin());
    std::copy (ready.begin(), ready.end(), latest.end() - step);
    const double speed = 1.0 - std::exp (-1.0 / (0.03 * 48000.0 * times));
    const auto square = [this, start] (int i) { return (double) latest[(size_t) (start + i)] * latest[(size_t) (start + i)]; };
    double sum = 0.0;
    for (int i = 0; i < wide; ++i)
        sum += square (i);
    for (int i = 0; i < step; ++i)
    {
        const double now = std::max (0.0, sum) / wide;
        usualPower += speed * (now - usualPower);
        const auto ratio = (float) std::clamp ((usualPower + 1e-14) / (now + 1e-14), 1.0 / 16.0, 1.0);
        float sound = latest[(size_t) (start + wide / 2 + i)];
        if (moves || from != 0.0)
        {
            const double place = start + wide / 2 + i - times * (from + (delayIs - from) * i / step);
            const int whole = (int) std::floor (place);
            const auto part = (float) (place - whole) * (float) between;
            const int p = std::min (between - 1, (int) part);
            const float* a = reading.data() + p * Movement::taps;
            const float* x = latest.data() + whole + 1 - Movement::taps / 2;
            const float share = part - (float) p;
            sound = 0.0f;
            for (int k = 0; k < Movement::taps; ++k)
                sound += x[k] * (a[k] + share * (a[k + Movement::taps] - a[k]));
        }
        ready[(size_t) i] = sound * std::pow (ratio, 0.5f * amount);
        sum += square (wide + i) - square (i);
    }
}

// Brings the music to the usual loudness. Pauses do not count. For the whole sound this is the loudness of
// the sound that comes in: it does not depend on the reduction or on Freeze.
void Fill::followLoudness()
{
    for (bool input : { false, true })
    {
        const auto& sound = input ? beforeIn : afterIn;
        auto& l = loudnesses[input ? 1 : 0];
        double now = 0.0;
        for (int i = size - step; i < size; ++i)
            now += (double) sound[(size_t) i] * sound[(size_t) i];
        now /= step;
        const bool fixed = ! input && held != nullptr;
        const double usually = fixed ? held->loudness : l.average;
        const bool plays = now > 1e-10 && ((! fixed && l.count == 0) || now >= 1e-3 * usually);
        if (plays && ! fixed)
        {
            if (l.count > 0 && now > 1e3 * std::max (l.average, 1e-10))
                l.count = 0;  // everything before was only noise
            l.count = std::min (l.count + 1, 1000000);
            l.average += std::max (1.0 / 560.0, 1.0 / l.count) * (now - l.average);
        }
        if (input == whole)
        {
            const auto place = (size_t) (frame % kept);
            music[place] = plays;
            volume[place] = (float) (loudness / std::sqrt (std::max (fixed ? usually : l.average, 1e-10)));
        }
    }
}

// The level next to every frequency, between the lower and the higher side. The holes do not count.
void Fill::aroundLevel (const float* p, const float* part, float* result) const
{
    constexpr float root = 0.1f;  // close to 0 is the typical level, also between the harmonics
    const auto pass = [&] (int from, int to, int way, bool last)
    {
        float top = 0.0f, bottom = 0.0f;
        for (int b = from; b != to; b += way)
        {
            const float keep = b == from ? 0.0f : near[(size_t) b];
            top = scratch[0][(size_t) b] + keep * top;
            bottom = part[b] + keep * bottom;
            result[b] = last ? std::pow (result[b] * top / bottom, 0.5f / root) : top / bottom;
        }
    };
    auto* powered = const_cast<float*> (scratch[0].data());
    for (int b = 0; b < bins; ++b)
        powered[b] = std::pow (p[b] + 1e-9f, root) * part[b];
    pass (0, bins, 1, false);
    pass (bins - 1, -1, -1, true);
}

void Fill::lookAtHoles (const FillSettings& s)
{
    const auto place = (size_t) (frame % kept);
    const auto& shape = shapes[0];
    for (int i = 0; i < size; ++i)
        work[(size_t) i] = { beforeIn[(size_t) i] * shape[(size_t) i], afterIn[(size_t) i] * shape[(size_t) i] };
    fourier.run (work.data(), false);
    const float scale = volume[place] / (float) times;
    auto& old = scratch[1];
    for (int b = 0; b < bins; ++b)  // two real sounds in one transform
    {
        const auto x = work[(size_t) b], y = std::conj (work[(size_t) ((size - b) % size)]);
        old[(size_t) b] = std::norm (0.5f * scale * (x + y));
        const auto a = 0.5f * scale * (x - y);
        rich[(size_t) b] = { a.imag(), -a.real() };
        power[(size_t) b] = std::norm (a);
    }
    if (whole)
    {
        heardPower[place] = 0.0f;
        for (int b = 0; b < bins; ++b)
        {
            const auto y = std::conj (work[(size_t) ((size - b) % size)]);
            rich[(size_t) b] = 0.5f * scale * (work[(size_t) b] + y);
            power[(size_t) b] = std::norm (rich[(size_t) b]);
            rich[(size_t) b] *= lowShelf[(size_t) b];
            solid[place][(size_t) b] = hole[place][(size_t) b] = 1.0f;
            heardPower[place] += ear[(size_t) b] * power[(size_t) b];
        }
    }
    total[place] = 0.0f;
    for (int b = 0; b < bins; ++b)
        total[place] += power[(size_t) b];
    if (whole)
    {
        aroundLevel (power.data(), solid[place].data(), around[place].data());
        return;
    }
    soften (old.data(), scratch[2].data(), bins);
    soften (power.data(), scratch[3].data(), bins);
    float gate = 0.0f;  // how much of the frozen reduction was applied in this window
    if (s.curve != nullptr)
        for (int i = 0; i < size; ++i)
            gate += gateIn[(size_t) i] * shape[(size_t) i] * shape[(size_t) i] * 2.0f / (float) size;
    for (int b = 0; b < bins; ++b)
    {
        const float exact = std::max (0.0f, s.curve != nullptr ? -20.0f * std::log10 (std::max (1e-6f, 1.0f - gate * (1.0f - s.curve[b])))
                                                               : 10.0f * std::log10 ((scratch[2][(size_t) b] + quiet) / (scratch[3][(size_t) b] + quiet)));
        const float extra = s.amounts == nullptr ? 1.0f : std::clamp (2.0f / std::max (0.01f, s.amounts[b]) - 1.0f, 0.0f, 8.0f);
        depth[(size_t) b] = exact;
        solid[place][(size_t) b] = std::pow (10.0f, -exact / 5.0f) + 1e-6f;
        // The copy gets much deeper holes, less highs, and more or less lows.
        rich[(size_t) b] *= decibelGain (-std::min (60.0f, exact * extra)) * shelf[(size_t) b] * lowShelf[(size_t) b];
    }
    if (s.width > 0.0f)
    {
        for (int b = 0; b < bins; ++b)
            farther[(size_t) b] = std::exp (-1.0f / (s.width * std::max (3.0f, 0.06f * (float) b)));
        for (int b = 1; b < bins; ++b)
            depth[(size_t) b] = std::max (depth[(size_t) b], farther[(size_t) b] * depth[(size_t) (b - 1)]);
        for (int b = bins - 2; b >= 0; --b)
            depth[(size_t) b] = std::max (depth[(size_t) b], farther[(size_t) b] * depth[(size_t) (b + 1)]);
    }
    for (int b = 0; b < bins; ++b)
        hole[place][(size_t) b] = 1.0f - decibelGain (-depth[(size_t) b]);
    aroundLevel (power.data(), solid[place].data(), around[place].data());
}

// Back to sound, saturate it, and look at the frequencies again.
void Fill::addHarmonics (const FillSettings& s)
{
    std::fill (work.begin(), work.begin() + size, Complex());
    for (int b = 0; b < bins; ++b)
    {
        work[(size_t) b] = b == 0 ? Complex (rich[0].real(), 0.0f) : rich[(size_t) b];
        if (b > 0)
            work[(size_t) (size - b)] = std::conj (rich[(size_t) b]);
    }
    fourier.run (work.data(), true);
    for (int i = 0; i < size; ++i)
        copySum[(size_t) i] += work[(size_t) i].real() * shapes[0][(size_t) i] / (2.0f * window);

    // All qualities get the same delay.
    const int wait = late * times - (up == 1 ? 0 : up == 2 ? 32 : 48);
    auto& sound = upper;
    for (int i = 0; i < step; ++i)
    {
        sound[(size_t) i] = copySum[(size_t) i];
        if (wait > 0)
        {
            sound[(size_t) i] = std::exchange (waiting[(size_t) waitingPlace], copySum[(size_t) i]);
            waitingPlace = (waitingPlace + 1) % wait;
        }
    }
    std::copy (copySum.begin() + step, copySum.end(), copySum.begin());
    std::fill (copySum.end() - step, copySum.end(), 0.0f);
    if (up >= 2)
    {
        first.process (upper.data(), upper2.data(), step);
        std::swap (upper, upper2);
    }
    if (up == 4)
    {
        second.process (upper.data(), upper2.data(), 2 * step);
        std::swap (upper, upper2);
    }
    const int newest = step * up, all = size * up;
    if (movement.amount > 0.0f)
    {
        const double end = frameTime - (later - 1) * hop / 48000.0;
        const float from = frame == 0 ? movement.bias (end - hop / 48000.0) : biasIs;
        biasIs = movement.bias (end);
        saturation.process (upper.data(), newest, s.drive, s.tone, s.memory, from, biasIs, movement.trim());
    }
    else
    {
        biasIs = 0.0f;
        saturation.process (upper.data(), newest, s.drive, s.tone, s.memory);
    }
    std::copy (richIn.begin() + newest, richIn.begin() + all, richIn.begin());
    std::copy (upper.begin(), upper.begin() + newest, richIn.begin() + all - newest);

    // With a higher rate only the usual frequencies are kept, which is a perfect filter.
    const auto which = (size_t) (up == 4 ? 2 : up - 1);
    for (int i = 0; i < all; ++i)
        work[(size_t) i] = richIn[(size_t) i] * shapes[which][(size_t) i];
    richFourier[which].run (work.data(), false);
    for (int b = 0; b < bins; ++b)
        rich[(size_t) b] = work[(size_t) b] / (float) (times * up);
}

// Leaves only what falls into the holes in "rich". It follows the music around them.
// scratch[0] gets the loudness of the grain compared to the music, and scratch[3] what standing tones get, in dB.
void Fill::fillHoles (const FillSettings& s, size_t place)
{
    const bool learns = music[place] && held == nullptr;
    const long long now = frame - later;
    for (int b = 0; b < bins; ++b)
    {
        float sum = 0.0f;
        for (int o = -back; o <= later; ++o)
            sum += weights[o + back] * around[(size_t) (std::max (0LL, now + o) % kept)][(size_t) b];
        ceiling[(size_t) b] = safe * std::min (around[place][(size_t) b], sum);
        power[(size_t) b] = std::norm (rich[(size_t) b]);
    }
    if (learns)
    {
        usualCount = std::min (usualCount + 1, 1000000);
        const float speed = std::max (1.0f / 140.0f, 1.0f / (float) usualCount);
        for (int b = 0; b < bins; ++b)
            usual[(size_t) b] += speed * (ceiling[(size_t) b] - usual[(size_t) b]);
    }
    const float* normal = held != nullptr ? held->usual : usual.data();
    auto& beside = scratch[1];
    aroundLevel (power.data(), solid[place].data(), beside.data());

    // The level of the harmonics inside of the hole.
    auto &own = scratch[2], &part = scratch[3];
    const auto* h = hole[place].data();
    float top = 0.0f, bottom = 0.0f;
    for (int b = 0; b < bins; ++b)
    {
        const float w = h[b] * h[b];
        top = w * power[(size_t) b] + near[(size_t) b] * top;
        bottom = w + near[(size_t) b] * bottom;
        own[(size_t) b] = top;
        part[(size_t) b] = bottom;
    }
    top = bottom = 0.0f;
    for (int b = bins - 1; b >= 0; --b)
    {
        const float w = h[b] * h[b];
        own[(size_t) b] += near[(size_t) b] * top;
        part[(size_t) b] += near[(size_t) b] * bottom;
        top = w * power[(size_t) b] + near[(size_t) b] * top;
        bottom = w + near[(size_t) b] * bottom;
    }

    auto& grains = scratch[0];
    for (int b = 0; b < bins; ++b)
    {
        const float most = ceiling[(size_t) b];
        const float target = most * std::pow (std::min (1.0f, most / (normal[b] + 1e-9f)), expand);
        const float inside = own[(size_t) b] / (part[(size_t) b] + 1e-9f);
        grains[(size_t) b] = h[b] * std::sqrt (target / (total[place] + 0.01f));
        const float tilt = -18.0f * (s.tone > 0.5f ? (s.tone - 0.5f) * (1.0f - high[(size_t) b]) : (0.5f - s.tone) * high[(size_t) b]);
        const float gain = std::sqrt (std::min (target / (inside + 1e-9f), lift * target / beside[(size_t) b]));
        rich[(size_t) b] *= h[b] * gain * decibelGain (tilt);
        power[(size_t) b] = std::norm (rich[(size_t) b]);
    }

    // What stays at the same level for seconds sounds like static again.
    if (learns)
    {
        soften (power.data(), scratch[2].data(), bins);
        steadyCount = std::min (steadyCount + 1, 1000000);
        const float speed = std::max (0.01f, 1.0f / (float) steadyCount);
        for (int b = 0; b < bins; ++b)
        {
            const float p = scratch[2][(size_t) b] + 1e-6f;
            mean[(size_t) b] += speed * (p - mean[(size_t) b]);
            logs[(size_t) b] += speed * (std::log10 (p) - logs[(size_t) b]);
        }
    }
    for (int b = 0; b < bins; ++b)
        scratch[3][(size_t) b] = held != nullptr ? held->steady[b] : steadyCount > 0 ? steadyGain (mean[(size_t) b], logs[(size_t) b]) : 0.0f;
}

// For the whole sound: undoes the low shelf, and returns what makes it as loud as it was.
float Fill::asLoudAsBefore (size_t place)
{
    float sum = 0.0f;
    for (int b = 0; b < bins; ++b)
    {
        rich[(size_t) b] /= lowShelf[(size_t) b];
        sum += ear[(size_t) b] * std::norm (rich[(size_t) b]);
        scratch[0][(size_t) b] = std::sqrt (around[place][(size_t) b] / (total[place] + 0.01f));
        scratch[3][(size_t) b] = 0.0f;
    }
    if (music[place])
    {
        matched = std::min (matched + 1, 1000000);
        const double speed = std::max (1.0 / 280.0, 1.0 / matched);  // 3 seconds
        matchBefore += speed * (heardPower[place] - matchBefore);
        matchAfter += speed * (sum - matchAfter);
    }
    return matchAfter > 0.0 ? (float) std::sqrt (matchBefore / matchAfter) : 1.0f;
}

// Makes the harmonics as loud as they should be, moves them, and goes back to sound.
void Fill::loudEnough (const FillSettings& s)
{
    const long long now = frame - later;  // the saturation is this much later
    auto& result = work;
    std::fill (result.begin(), result.begin() + size, Complex());
    if (now >= 0)
    {
        const auto place = (size_t) (now % kept);
        float loud = 1.0f, match = 1.0f;
        if (whole)
            match = asLoudAsBefore (place);
        else
        {
            fillHoles (s, place);
            loud = s.amount * std::min (1.0f, 10.0f * s.drive) * decibelGain (louderDb * std::max (s.drive - 1.0f, 0.0f));
        }
        const bool moves = movement.amount > 0.0f;
        const double time = frameTime - later * hop / 48000.0;
        const auto number = (long long) std::floor (time * 48000.0 / hop + 1e-6);
        const auto &grains = scratch[0], &steady = scratch[3];
        auto& breath = scratch[2];
        if (moves)
            movement.breath (time, high, breath.data());
        const float grainGain = moves ? loud * movement.size (0.045f, 0.8f) * std::sqrt (1.5f) * 2.0f * window / 2.0f : 0.0f;
        for (int b = 0; b < bins; ++b)
        {
            Complex v = rich[(size_t) b] * (loud * match / volume[place] * decibelGain (steady[(size_t) b])), noise;
            if (moves)
            {
                v *= breath[(size_t) b];
                noise = movement.grain (number, b) * (grainGain * grains[(size_t) b] * decibelGain (-6.0f * (1.0f - high[(size_t) b])));
            }
            if (b == 0)
            {
                result[0] = { v.real(), noise.real() };
                continue;
            }
            // Two real sounds in one transform again: the fill, and the grain as the imaginary part.
            const Complex i (0.0f, 1.0f);
            result[(size_t) b] = v + i * noise;
            result[(size_t) (size - b)] = std::conj (v) + i * std::conj (noise);
        }
        fourier.run (result.data(), true);
    }
    for (int i = 0; i < size; ++i)
    {
        const float shape = shapes[0][(size_t) i] / (2.0f * window);
        outSum[(size_t) i] += result[(size_t) i].real() * shape;
        grainSum[(size_t) i] += result[(size_t) i].imag() * shape;
    }
    for (auto [sum, now] : { std::pair (&outSum, &ready), std::pair (&grainSum, &grainNow) })
    {
        std::copy (sum->begin(), sum->begin() + step, now->begin());
        std::copy (sum->begin() + step, sum->end(), sum->begin());
        std::fill (sum->end() - step, sum->end(), 0.0f);
    }
}
