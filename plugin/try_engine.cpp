// try_engine weights.bin (or peaks, variance, covariance) in.f32 out.f32 buffer_size [fixed_volume, 0 = none] [rate] [strength] [pause_db]
// Cleans raw 32-bit float audio as a DAW would, and prints how long it took.
#include "Cleaner96.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

static std::vector<float> load (const char* path)
{
    std::ifstream file (path, std::ios::binary);
    const std::vector<char> raw ((std::istreambuf_iterator<char> (file)), {});
    std::vector<float> x (raw.size() / 4);
    std::copy (raw.begin(), raw.begin() + (long) (x.size() * 4), reinterpret_cast<char*> (x.data()));
    return x;
}

template <typename Engine>
static int run (Engine& cleaner, std::vector<float> x, char** argv, double rate)
{
    const auto length = x.size();
    x.resize (length + Engine::delay, 0.0f);
    const auto size = (size_t) std::max (1, std::atoi (argv[4]));
    std::vector<double> times;
    for (size_t i = 0; i < x.size(); i += size)
    {
        const auto start = std::chrono::steady_clock::now();
        cleaner.process (x.data() + i, (int) std::min (size, x.size() - i));
        times.push_back (std::chrono::duration<double> (std::chrono::steady_clock::now() - start).count());
    }
    double total = 0.0;
    for (auto t : times) total += t;
    std::sort (times.begin(), times.end());
    const double buffer = (double) size / rate;
    std::printf ("%.2f %.2f %.2f\n", 100 * total * rate / (double) x.size(),
                 100 * times[times.size() * 999 / 1000] / buffer, 100 * times.back() / buffer);
    std::ofstream (argv[3], std::ios::binary)
        .write (reinterpret_cast<const char*> (x.data() + Engine::delay), (long) (length * 4));
    return 0;
}

int main (int argc, char** argv)
{
    if (argc < 5) { std::puts ("try_engine weights.bin in.f32 out.f32 buffer_size [fixed_volume, 0 = none] [rate] [strength] [pause_db]"); return 1; }
    int method = -1;  // a network
    for (int m = 0; m < 3; ++m)
        if (const char* names[] { "peaks", "variance", "covariance" }; std::strcmp (argv[1], names[m]) == 0)
            method = m;
    const auto weights = method < 0 ? load (argv[1]) : std::vector<float>();
    if (method < 0 && weights.size() != Network::numWeights) { std::puts ("wrong weights file"); return 1; }
    const float strength = argc > 7 ? (float) std::atof (argv[7]) : 1.0f;
    const std::vector<float> amounts ((size_t) Network::bins, strength);
    const float pause = argc > 8 ? (float) std::atof (argv[8]) : -30.0f;
    if (argc > 6 && std::atoi (argv[6]) == 96000)
    {
        Cleaner96 cleaner = method < 0 ? Cleaner96 (weights.data()) : Cleaner96 ((Finder::Method) method);
        cleaner.setAmounts (amounts.data());
        cleaner.setPause (pause);
        return run (cleaner, load (argv[2]), argv, 96000.0);
    }
    Cleaner cleaner = method < 0 ? Cleaner (weights.data()) : Cleaner ((Finder::Method) method);
    cleaner.setAmounts (amounts.data());
    cleaner.setPause (pause);
    if (argc > 5) cleaner.setFixedVolume ((float) std::atof (argv[5]));
    return run (cleaner, load (argv[2]), argv, 48000.0);
}
