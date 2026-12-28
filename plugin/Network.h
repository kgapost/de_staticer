// The live network from neural.py, one block of audio at a time. Plain C++, no JUCE.
#pragma once
#include <cstddef>
#include <vector>

class Network
{
public:
    static constexpr int bins = 848;       // up to 19.9 kHz
    static constexpr int numWeights = 25700;

    explicit Network (const float* weights);   // numWeights numbers, from export_weights.py
    void reset();

    // Keeps a copy of all it remembers, and goes back to it. Only between two blocks.
    void save();
    void restore();

    // The audio is made louder or quieter from now on: move the slow average along.
    void volumeChanged (float logRatio);

    // One block is: begin(), then all steps in order, then end(). The steps are small
    // pieces of similar size, so the work can be spread over time.
    void begin (const float* re, const float* im, bool oddBlock);
    static constexpr int lane = 16, groups = bins / lane;  // the memory works on 16 frequencies at once
    static constexpr int numSteps = 24 + 24 + groups + 24 + groups + 4;
    static int costOf (int step);
    void step (int index);
    void end (float* re, float* im);

private:
    static_assert (bins % lane == 0);
    static constexpr int size = 24, memory = 32, pad = 8, stride = bins + 2 * pad;

    struct Rows  // channels x frequencies, with zeros at both sides
    {
        explicit Rows (int n) : data ((size_t) (n * stride), 0.0f) {}
        float* operator[] (int c) { return data.data() + c * stride + pad; }
        const float* operator[] (int c) const { return data.data() + c * stride + pad; }
        std::vector<float> data;
    };
    struct Conv { const float *weight, *bias; int in, out, width; };
    struct Gru { const float *fromInput, *fromMemory, *biasInput, *biasMemory; };

    static void convolve (const Conv&, const Rows& in, Rows& out, int channel, bool relu);
    static void remember (const Gru&, const Rows& in, Rows& state, int stateOffset, int firstBin);

    Conv before0, before2, between, out;
    Gru memory1, memory2;
    Rows features { 5 }, first { size }, a { size + memory }, c { size + memory }, result { 4 };
    Rows savedA { size + memory }, savedC { size + memory };
    float steadyRe[bins] {}, steadyIm[bins] {}, slow[bins] {}, savedSlow[bins] {}, usual[bins] {};
    int blocks = 0, savedBlocks = 0;
    bool odd = false;
};
