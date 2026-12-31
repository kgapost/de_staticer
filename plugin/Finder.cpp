#include "Finder.h"
#include <algorithm>
#include <cmath>
#include <utility>

namespace
{
constexpr float step = 48000.0f / 2048.0f;           // Hz
constexpr float deepest = 18.0f;                     // dB
constexpr float quiet = 3e-5f;                       // 85 dB below the music

// peaks
constexpr float lowestPeak = 200.0f, highestPeak = 12000.0f;
constexpr int most = 8;                              // tones, and as many resonances
constexpr float weakShare = 0.2f, strongShare = 0.95f;  // a fifth of the time it stands out less, or a twentieth more
constexpr float nearTone = 0.5f, nearResonance = 1.0f;  // octaves: the peaks to compare with
constexpr float clearTone = 4.0f, moreOfTone = 4.0f;    // dB above the others, and by how much more it is pulled down
constexpr float lowestResonance = 300.0f;            // Hz. Below it, the harmonics of repeated notes look the same.
constexpr float clearResonance = 2.0f, moreOfResonance = 3.0f;  // dB
constexpr float notBelievable = 21.0f;               // dB: in a single melody, every harmonic stands out more than this
constexpr int neededNotes = 188;                     // blocks: 4 seconds, to hear different notes
constexpr float betweenHarmonics = 2.0f;             // dB that the weaker moments must stand out too

// variance and covariance
constexpr float lowestBand = 60.0f;                  // Hz
constexpr float tooQuiet = 1e-7f;                    // 70 dB below the music: such a band is ignored
constexpr float smallestShare = 0.2f;                // only the lowest fifth of all bands
constexpr float stillLimit = 8.0f;                   // dB, the square root of the variance
constexpr float aloneLimit = 0.5f;                   // 1: it moves like the others, 0: it does not care
constexpr float aloneStillLimit = 9.0f;              // dB, its own variance then
constexpr float movingMusic = 1.5f;                  // dB: if the music itself stands still, covariance says nothing

// This much louder than usual, in dB: then a note is on top of it, and is mostly left alone.
constexpr float noteOnPeak = 15.0f, noteOnTone = 6.0f;

void smooth (const float* in, float* out, int count)
{
    for (int b = 0; b < count; ++b)
        out[b] = 0.25f * (b > 0 ? in[b - 1] : 0.0f) + 0.5f * in[b] + 0.25f * (b + 1 < count ? in[b + 1] : 0.0f);
}

// Pulls a peak down, as wide as it is.
void pull (const float* curve, int peak, float depth, float least, float* wanted)
{
    const float top = curve[peak];
    wanted[peak] = std::max (wanted[peak], depth);
    for (int direction : { -1, 1 })
    {
        float lower = top;
        for (int b = peak + direction; b > 0 && b < Finder::bins && curve[b] <= lower + 0.3f && curve[b] > std::max (least, top - 1.5f * depth); b += direction)
        {
            lower = std::min (lower, curve[b]);
            wanted[b] = std::max (wanted[b], depth - (top - lower) / 1.5f);
        }
    }
}

// The clearest peak first, then the next one. The first one then is as low as its neighbours, like after
// one has pulled it down by hand. "Others" is how many of the highest neighbours are not compared: one of
// them may be static too. "pullDown" gets the band, and by how much it stands out.
template <typename Allowed, typename PullDown>
void clearest (const float* curve, float low, float high, float octaves, float leastDb, int others, int needed, bool belowZero, Allowed allowed, PullDown pullDown)
{
    constexpr int bins = Finder::bins;
    int places[bins], found = 0;
    float height[bins];
    bool done[bins] {};
    for (int b = 1; b < bins - 1; ++b)
        if (const float f = (float) b * step; curve[b] >= curve[b - 1] && curve[b] > curve[b + 1] && f > 0.6f * low && f < 1.2f * high)
        {
            height[found] = curve[b];
            places[found++] = b;
        }
    for (int round = 0; round < most; ++round)
    {
        int best = -1;
        float stands = leastDb;
        for (int i = 0; i < found; ++i)
        {
            const float f = (float) places[i] * step;
            if (done[i] || f < low || f > high || ! allowed (places[i]))
                continue;
            float highest[2] { -1000.0f, -1000.0f };
            int near = 0;
            for (int o = 0; o < found; ++o)
                if (std::abs (places[o] - places[i]) > 3 && std::abs (std::log2 ((float) places[o] / (float) places[i])) < octaves)
                {
                    ++near;
                    if (height[o] > highest[0])
                        highest[1] = std::exchange (highest[0], height[o]);
                    else
                        highest[1] = std::max (highest[1], height[o]);
                }
            const float compared = belowZero ? highest[others] : std::max (0.0f, highest[others]);
            if (near >= needed && height[i] - compared > stands)
            {
                stands = height[i] - compared;
                best = i;
            }
        }
        if (best < 0)
            return;
        done[best] = true;
        height[best] -= stands;
        pullDown (places[best], stands);
    }
}
}

Finder::Finder (Method m)
    : method (m), history ((size_t) (bins * remembered)),
      strongHistory (m == peaks ? history.size() : 0), first (bins), last (bins), sum (bins + 1),
      all ((size_t) remembered), power ((size_t) remembered)
{
    sorted.reserve ((size_t) std::max (remembered, bins));
    for (int b = 0; b < bins; ++b)  // 0.6 octaves to both sides
    {
        first[(size_t) b] = std::clamp (std::min (b - 6, (int) std::floor ((float) b * 0.66f)), 1, bins - 1);
        last[(size_t) b] = std::clamp (std::max (b + 6, (int) std::ceil ((float) b * 1.516f)) + 1, 2, bins);
    }
}

void Finder::reset()
{
    for (auto* v : { usual, weak, strong, mean, score, wanted, cut, wantedAlways, cutAlways })
        std::fill (v, v + bins, 0.0f);
    std::fill (audible, audible + bins, false);
    place = heard = next = count = 0;
}

void Finder::process (float* re, float* im, float volume, bool learn)
{
    float level[bins], now[bins], harmonics[bins], loudness = 0.0f;
    const float asBefore = -20.0f * std::log10 (volume);  // a steady tone must stay steady when the volume moves
    for (int b = 0; b < bins; ++b)
    {
        const float p = re[b] * re[b] + im[b] * im[b];
        loudness += p;
        level[b] = 10.0f * std::log10 (std::max (quiet, p));
    }
    if (method == peaks)
    {
        float raw[bins];
        standOut (level, raw);
        standOutOfHarmonics (level, harmonics);
        smooth (raw, now, bins);
        std::copy (raw, raw + bins, level);
    }
    else
    {
        for (auto& db : level)
            db += asBefore;
        std::copy (level, level + bins, now);
    }
    if (learn)
    {
        remember (level, harmonics, loudness / (volume * volume));
        if (heard >= needed)
            look();
    }
    const float note = method == peaks ? noteOnPeak : noteOnTone;
    for (int b = 0; b < bins; ++b)
    {
        cut[b] += 0.05f * (wanted[b] - cut[b]);
        cutAlways[b] += 0.05f * (wantedAlways[b] - cutAlways[b]);
        if (std::max (cut[b], cutAlways[b]) < 0.001f)
            continue;
        // Like a dynamic band: only the usual part goes, and not the loud note on top of it.
        const float part = std::min (1.0f, std::pow (10.0f, 0.1f * (usual[b] + note - now[b])));
        const float gain = std::min (std::sqrt (1.0f - (1.0f - std::pow (10.0f, -0.1f * cut[b])) * part), std::pow (10.0f, -0.05f * cutAlways[b]));
        re[b] *= gain;
        im[b] *= gain;
    }
}

void Finder::remember (const float* values, const float* harmonics, float loudness)
{
    float together = 0.0f;
    for (int b = 0; b < bins; ++b)
    {
        history[(size_t) (b * remembered + place)] = values[b];
        if (method == peaks)
            strongHistory[(size_t) (b * remembered + place)] = harmonics[b];
        together += audible[b] ? values[b] : 0.0f;
    }
    all[(size_t) place] = together;
    power[(size_t) place] = loudness;
    place = (place + 1) % remembered;
    heard = std::min (heard + 1, remembered);
}

// A few bands after every block, so no block takes long. After all of them it chooses again.
void Finder::look()
{
    for (int i = 0; i < atOnce; ++i, ++next)
        lookAt (next);
    if (next < bins)
        return;
    next = 0;
    std::fill (wanted, wanted + bins, 0.0f);
    if (method == peaks)
    {
        chooseTones();
        if (heard >= neededNotes)
            chooseResonances();
    }
    else
        chooseStill();
}

void Finder::lookAt (int band)
{
    const auto* h = history.data() + band * remembered;
    if (method == peaks)
    {
        const auto shareOf = [this] (const float* from, float share)
        {
            sorted.assign (from, from + heard);
            const auto found = sorted.begin() + (int) (share * (float) heard);
            std::nth_element (sorted.begin(), found, sorted.end());
            return *found;
        };
        weak[band] = shareOf (h, weakShare);
        strong[band] = shareOf (strongHistory.data() + band * remembered, strongShare);
        return;
    }
    const float n = (float) heard, start = h[0], startAll = all[0];  // smaller numbers are more exact
    float x = 0.0f, s = 0.0f, xx = 0.0f, ss = 0.0f, xs = 0.0f;
    for (int i = 0; i < heard; ++i)
    {
        const float own = h[i] - start, others = all[(size_t) i] - startAll;
        x += own;
        s += others;
        xx += own * own;
        ss += others * others;
        xs += own * others;
    }
    mean[band] = start + x / n;
    const float own = std::max (0.0f, xx / n - x * x / (n * n)), still = std::sqrt (own);
    constexpr float no = 1000.0f;
    if (method == variance)
        score[band] = still / stillLimit;
    else if (! audible[band] || count < 10 || still >= aloneStillLimit)
        score[band] = no;
    else
    {
        // The covariance with the average of all other bands is the average of the covariances with them.
        // Divided by the variance of the others, it does not matter how lively the music is.
        const float other = (float) (count - 1), both = xs / n - x * s / (n * n), whole = std::max (0.0f, ss / n - s * s / (n * n));
        const float rest = std::max (1e-6f, (whole - 2.0f * both + own) / (other * other));
        score[band] = std::sqrt (rest) < movingMusic ? no : (both - own) / other / rest / aloneLimit;
    }
}

// The smallest scores, below 1. From 1 down to a half, the reduction gets stronger.
void Finder::chooseStill()
{
    std::copy (mean, mean + bins, usual);
    if (count >= 10)
    {
        sorted.clear();
        for (int b = 0; b < bins; ++b)
            if (audible[b])
                sorted.push_back (score[b]);
        const auto limit = sorted.begin() + (int) (smallestShare * (float) (sorted.size() - 1));
        std::nth_element (sorted.begin(), limit, sorted.end());
        for (int b = 0; b < bins; ++b)
            if (audible[b] && score[b] <= *limit)
                wanted[b] = deepest * std::clamp (2.0f * (1.0f - score[b]), 0.0f, 1.0f);
    }
    // Which bands count from now on.
    float loudness = 0.0f;
    for (int i = 0; i < heard; ++i)
        loudness += power[(size_t) i] / (float) heard;
    const float least = 10.0f * std::log10 (std::max (1e-20f, tooQuiet * loudness));
    count = 0;
    for (int b = 0; b < bins; ++b)
    {
        audible[b] = (float) b * step > lowestBand && mean[b] > least;
        count += audible[b] ? 1 : 0;
    }
    addUp();
}

void Finder::addUp()
{
    std::fill (all.begin(), all.end(), 0.0f);
    for (int b = 0; b < bins; ++b)
        if (audible[b])
        {
            const auto* h = history.data() + b * remembered;
            for (int i = 0; i < remembered; ++i)
                all[(size_t) i] += h[i];
        }
}

// How far every frequency stands out from the level around it. Peaks hardly count for that level.
void Finder::standOut (const float* level, float* out)
{
    float around[bins];
    for (int round = 0; round < 3; ++round)
    {
        for (int b = 0; b < bins; ++b)
            sum[(size_t) b + 1] = sum[(size_t) b] + (round == 0 ? level[b] : std::min (level[b], around[b] + 2.0f));
        for (int b = 0; b < bins; ++b)
        {
            const auto from = (size_t) first[(size_t) b], to = (size_t) last[(size_t) b];
            around[b] = (float) ((sum[to] - sum[from]) / (double) (to - from));
        }
    }
    for (int b = 0; b < bins; ++b)
        out[b] = level[b] - around[b];
}

// How loud every frequency is compared to the harmonics around it, and not to the gaps between them.
void Finder::standOutOfHarmonics (const float* level, float* out)
{
    for (int b = 0; b < bins; ++b)
        sum[(size_t) b + 1] = sum[(size_t) b] + *std::max_element (level + std::max (0, b - 6), level + std::min (bins, b + 7));
    for (int b = 0; b < bins; ++b)
    {
        const auto from = (size_t) std::max (1, std::min (b - 10, first[(size_t) b])), to = (size_t) std::min (bins, std::max (b + 11, last[(size_t) b]));
        out[b] = level[b] - (float) ((sum[to] - sum[from]) / (double) (to - from));
    }
}

void Finder::chooseTones()
{
    smooth (weak, usual, bins);
    clearest (usual, lowestPeak, highestPeak, nearTone, clearTone, 1, 2, false, [] (int) { return true; }, [this] (int b, float stands)
    {
        pull (usual, b, std::min (deepest, stands + moreOfTone), 0.0f, wanted);
    });
}

void Finder::chooseResonances()
{
    float curve[bins];
    for (int b = 0; b < bins; ++b)  // 1 % to both sides
    {
        const int from = std::max (0, std::min (b - 1, (int) std::floor (0.99f * (float) b))), to = std::min (bins - 1, std::max (b + 1, (int) std::ceil (1.01f * (float) b)));
        float total = 0.0f;
        for (int i = from; i <= to; ++i)
            total += strong[i];
        curve[b] = total / (float) (to - from + 1);
    }
    std::fill (wantedAlways, wantedAlways + bins, 0.0f);
    clearest (curve, lowestResonance, highestPeak, nearResonance, clearResonance, 0, 3, true,
              [&] (int b) { return curve[b] < notBelievable && std::max ({ usual[b - 1], usual[b], usual[b + 1] }) > betweenHarmonics; }, [&] (int b, float stands)
    {
        pull (curve, b, std::min (deepest, stands + moreOfResonance), -1000.0f, wantedAlways);
    });
}
