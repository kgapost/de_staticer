#include "Network.h"
#include "Four.h"
#include <algorithm>
#include <cmath>

namespace
{
inline Four sigmoid (Four x)
{
    // 1 / (1 + exp (-x)), with exp() as a power of two times a short polynomial
    x = Four::smaller (Four::larger (Four::all (0.0f) - x, Four::all (-87.0f)), Four::all (87.0f));
    const Four n = Four::rounded (x * Four::all (1.44269504f));
    const Four r = x - n * Four::all (0.693359375f) + n * Four::all (2.12194440e-4f);
    Four p = Four::all (1.9875691500e-4f);
    for (float next : { 1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f })
        p = p * r + Four::all (next);
    p = p * r * r + r + Four::all (1.0f);
    return Four::all (1.0f) / (Four::all (1.0f) + p * Four::powerOfTwo (n));
}

struct Sixteen  // a running sum for 16 frequencies
{
    explicit Sixteen (float start) : a (Four::all (start)), b (a), c (a), d (a) {}
    void add (float weight, const float* x)
    {
        const Four w = Four::all (weight);
        a = a + w * Four::load (x);
        b = b + w * Four::load (x + 4);
        c = c + w * Four::load (x + 8);
        d = d + w * Four::load (x + 12);
    }
    Four a, b, c, d;
};
}

Network::Network (const float* w)
{
    const auto take = [&w] (int n) { auto* p = w; w += n; return p; };
    const auto conv = [&] (int in, int outs, int width)
    {
        auto* weight = take (outs * in * width);
        return Conv { weight, take (outs), in, outs, width };
    };
    const auto gru = [&]
    {
        auto* i = take (3 * memory * size);
        auto* m = take (3 * memory * memory);
        auto* bi = take (3 * memory);
        return Gru { i, m, bi, take (3 * memory) };
    };
    before0 = conv (5, size, 9);
    before2 = conv (size, size, 5);
    memory1 = gru();
    between = conv (size + memory, size, 7);
    memory2 = gru();
    out = conv (size + memory, 4, 5);
}

void Network::reset()
{
    for (auto* rows : { &features, &first, &a, &c, &result })
        std::fill (rows->data.begin(), rows->data.end(), 0.0f);
    std::fill (slow, slow + bins, 0.0f);
    blocks = 0;
}

void Network::save()
{
    savedA.data = a.data;
    savedC.data = c.data;
    std::copy (slow, slow + bins, savedSlow);
    savedBlocks = blocks;
}

void Network::restore()
{
    a.data = savedA.data;
    c.data = savedC.data;
    std::copy (savedSlow, savedSlow + bins, slow);
    blocks = savedBlocks;
}

void Network::volumeChanged (float logRatio)
{
    if (blocks > 0)
        for (auto& s : slow)
            s += logRatio;
}

void Network::begin (const float* re, const float* im, bool oddBlock)
{
    odd = oddBlock;
    const float weight = std::max (0.02f, 1.0f / (float) (blocks + 1));
    blocks = std::min (blocks + 1, 1000);
    float level[bins];
    double sums[bins + 1] = { 0.0 };
    for (int b = 0; b < bins; ++b)
    {
        // Turn every frequency back by its own speed. For this block size it is only a sign.
        const float sign = (odd && (b & 1)) ? -1.0f : 1.0f;
        steadyRe[b] = sign * re[b];
        steadyIm[b] = sign * im[b];
        level[b] = std::log (std::sqrt (re[b] * re[b] + im[b] * im[b]) + 1e-5f);
        slow[b] += weight * (level[b] - slow[b]);
        usual[b] = std::exp (slow[b]);
        sums[b + 1] = sums[b] + slow[b];
    }
    for (int b = 0; b < bins; ++b)
    {
        const int low = std::max (0, b - 12), high = std::min (bins, b + 13);
        const float shapeRe = steadyRe[b] / usual[b], shapeIm = steadyIm[b] / usual[b];
        const float squash = 1.0f / (1.0f + std::sqrt (shapeRe * shapeRe + shapeIm * shapeIm));
        features[0][b] = level[b] / 4.0f;
        features[1][b] = level[b] - slow[b];
        features[2][b] = slow[b] - (float) ((sums[high] - sums[low]) / (high - low));
        features[3][b] = shapeRe * squash;
        features[4][b] = shapeIm * squash;
    }
}

int Network::costOf (int s)  // multiplications, divided by 16
{
    if (s < 24)               return 5 * 9 * groups;
    if ((s -= 24) < 24)       return size * 5 * groups;
    if ((s -= 24) < groups)   return 3 * memory * (size + memory);
    if ((s -= groups) < 24)   return (size + memory) * 7 * groups;
    if ((s -= 24) < groups)   return 3 * memory * (size + memory);
    return (size + memory) * 5 * groups;
}

void Network::step (int s)
{
    if (s < 24)                    convolve (before0, features, first, s, true);
    else if ((s -= 24) < 24)       convolve (before2, first, a, s, true);
    else if ((s -= 24) < groups)   remember (memory1, a, a, size, s * lane);
    else if ((s -= groups) < 24)   convolve (between, a, c, s, true);
    else if ((s -= 24) < groups)   remember (memory2, c, c, size, s * lane);
    else                           convolve (out, c, result, s - groups, false);
}

void Network::end (float* re, float* im)
{
    for (int b = 0; b < bins; ++b)
    {
        const float sign = (odd && (b & 1)) ? -1.0f : 1.0f;
        const float volRe = 1.0f + result[0][b], volIm = result[1][b];
        re[b] = sign * (steadyRe[b] * volRe - steadyIm[b] * volIm - result[2][b] * usual[b]);
        im[b] = sign * (steadyRe[b] * volIm + steadyIm[b] * volRe - result[3][b] * usual[b]);
    }
}

void Network::convolve (const Conv& conv, const Rows& in, Rows& outRows, int channel, bool relu)
{
    const int half = conv.width / 2;
    const Four lowest = Four::all (relu ? 0.0f : -1e30f);
    for (int b = 0; b < bins; b += lane)
    {
        Sixteen sum (conv.bias[channel]);
        const float* w = conv.weight + channel * conv.in * conv.width;
        for (int i = 0; i < conv.in; ++i)
            for (int k = 0; k < conv.width; ++k)
                sum.add (*w++, in[i] + b + k - half);
        float* target = outRows[channel] + b;
        for (const Four& part : { sum.a, sum.b, sum.c, sum.d })
        {
            Four::larger (part, lowest).store (target);
            target += 4;
        }
    }
}

// The memory cell of PyTorch's GRU, for 16 frequencies at once.
void Network::remember (const Gru& gru, const Rows& in, Rows& state, int offset, int b)
{
    Four gates[3 * memory][4], past[memory][4];
    for (int g = 0; g < 3 * memory; ++g)
    {
        Sixteen x (gru.biasInput[g]), h (gru.biasMemory[g]);
        for (int i = 0; i < size; ++i)
            x.add (gru.fromInput[g * size + i], in[i] + b);
        for (int i = 0; i < memory; ++i)
            h.add (gru.fromMemory[g * memory + i], state[offset + i] + b);
        const Four xs[] = { x.a, x.b, x.c, x.d }, hs[] = { h.a, h.b, h.c, h.d };
        for (int j = 0; j < 4; ++j)
        {
            if (g < 2 * memory)
                gates[g][j] = sigmoid (xs[j] + hs[j]);
            else
            {
                gates[g][j] = xs[j];
                past[g - 2 * memory][j] = hs[j];
            }
        }
    }
    const Four one = Four::all (1.0f), two = Four::all (2.0f);
    for (int m = 0; m < memory; ++m)
        for (int j = 0; j < 4; ++j)
        {
            float* h = state[offset + m] + b + 4 * j;
            const Four keep = gates[memory + m][j];
            const Four tanh = two * sigmoid (two * (gates[2 * memory + m][j] + gates[m][j] * past[m][j])) - one;
            ((one - keep) * tanh + keep * Four::load (h)).store (h);
        }
}
