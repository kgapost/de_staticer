// Fills the holes that the reduction made with harmonics of the music itself: tape and transformer
// saturation of the cleaned sound, only in the holes. Up to 100 % drive it stays below the music around them.
// fill.py explains it, and does exactly the same. Change both together. Plain C++, no JUCE.
#pragma once
#include <complex>
#include <vector>

struct FillSettings
{
    bool on = false;
    float amount = 1.0f, drive = 0.5f, tone = 0.5f, memory = 0.5f, smooth = 0.5f, width = 0.0f;  // 0 to 1, drive 0 to 2
    int quality = 2;        // the saturation works at 1, 2 or 4 times 48 kHz
    float strength = 1.0f;  // of the reduction that made the holes
    bool fixed = false;     // the reduction is frozen
    float lows = 0.0f;      // -8 to 8 dB: a very gentle low shelf in front of the saturation
    float movement = 0.0f;  // 0 to 2
    bool playing = false;   // then "time" is the place in the song, in samples of the host
    long long time = 0;
};

// The Fourier transform for one size.
class Fourier
{
public:
    explicit Fourier (int size);
    void run (std::complex<float>* data, bool inverse) const;  // the inverse is not divided by the size
    const int size;

private:
    std::vector<std::complex<float>> twiddle;
    std::vector<int> swapped;
};

// Tape and transformer, both with memory. See saturate() in fill.py.
class Saturation
{
public:
    void prepare (double rate);
    void reset();
    // The bias moves further from "from" to "to" meanwhile. trim changes the drive.
    void process (float* samples, int count, float drive, float tone, float memory, float from = 0.0f, float to = 0.0f, float trim = 1.0f);

private:
    static constexpr int plays = 8;
    struct Hysteresis
    {
        float next (float x, const float* radii);
        float play[plays] {}, last = 0.0f;
    };
    float tapeLow = 0.0f, eraseLow = 0.0f, slow = 0.0f, detect = 0.0f, fluxLow = 0.0f;
    float low1 = 0.0f, low2 = 0.0f, low3 = 0.0f, loudHigh = 0.0f, level = 0.0f, flux = 0.0f, tapeBack = 0.0f;
    Hysteresis tape, core;
};

// Twice the sample rate. It delays the sound by "half" of the new samples.
class Doubler
{
public:
    static constexpr int half = 64;
    Doubler();
    void reset();
    void process (const float* in, float* out, int count);  // writes 2 * count samples

private:
    float weight[half];
    std::vector<float> past;
};

// What is never quite the same in a real machine: flutter, breathing highs, grain, a bias that drifts, and
// two channels that differ. It depends only on the time in seconds. See Movement in fill.py.
class Movement
{
public:
    static constexpr int taps = 32, early = 80;  // samples at 48 kHz: it is never more than this too early
    explicit Movement (int channel) : right (channel > 0 ? 1u : 0u), side (channel > 0 ? -1.0f : 1.0f) {}
    float size (float normal, float most) const;  // for 100 and 200 %
    double delay (double t) const;                // samples at 48 kHz
    float bias (double t) const;
    float trim() const;
    void breath (double t, const std::vector<float>& high, float* gains) const;
    std::complex<float> grain (long long frame, int bin) const;
    float amount = 0.0f;

private:
    const unsigned right;
    const float side;
};

class Fill
{
public:
    static constexpr int window = 2048, hop = 512, bins = 848, late = 48, ahead = 96;
    static constexpr int delay = 2 * window - hop + late + ahead;  // at 48 kHz

    explicit Fill (int times, int channel = 0);  // 1: 48 kHz, 2: 96 kHz. 0 is left, 1 is right.
    void reset();
    // Takes the sound before and after the reduction. Gives both back later, and what belongs into
    // the holes at the same moment.
    void process (float* before, float* after, float* fill, int count, const FillSettings&);

private:
    using Complex = std::complex<float>;
    static constexpr int kept = 16, back = 9, later = 3;  // frames
    static constexpr int past = 1024, between = 512;      // samples for the flutter, and steps between two samples

    void clear();
    void block (const FillSettings&);
    void followLoudness();
    void lookAtHoles (const FillSettings&);
    void addHarmonics (const FillSettings&);
    void loudEnough (const FillSettings&);
    void addGrain();
    void roundPeaks (float amount);
    void aroundLevel (const float* power, const float* solid, float root, float* result) const;

    const int times, size, step;  // of the window and between the windows, at the sample rate of the host
    Fourier fourier;
    std::vector<Fourier> richFourier;       // for 1, 2 and 4 times the rate of the host
    std::vector<std::vector<float>> shapes;  // the windows for them
    std::vector<float> beforeIn, afterIn, beforeLater, afterLater, copySum, outSum, grainSum, grainNow, ready, latest, richIn, upper, upper2, waiting;
    std::vector<Complex> work;
    Doubler first, second;
    Saturation saturation;
    Movement movement;
    std::vector<float> reading;  // the filter that reads between two samples
    double clock = 0.0, frameTime = 0.0;  // the place in the song: samples at 48 kHz, and seconds
    double delayIs = 0.0;
    float biasIs = 0.0f, envelope = 0.0f, total[kept] {};
    int position = 0, delayed = 0, waitingPlace = 0, quality = 0, up = 1;
    bool working = false;
    float smoothIs = -1.0f, lowsIs = 0.0f, weights[back + later + 1] {};
    long long frame = 0;

    double usualPower = 0.0;  // of the fill in the last 30 ms
    double average = 0.0;  // the loudness of the music
    int averaged = 0, usualCount = 0, steadyCount = 0;
    float volume[kept] {};
    bool music[kept] {};
    std::vector<float> hole[kept], solid[kept], around[kept];
    std::vector<float> near, farther, shelf, lowShelf, high, depth, power, ceiling, usual, mean, logs, scratch[4];
    std::vector<Complex> rich;
};
