// try_engine weights.bin in.f32 out.f32 buffer_size [fixed_volume]
// Cleans raw 32-bit float audio as a DAW would, and prints how long it took.
#include "Cleaner.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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

int main (int argc, char** argv)
{
    if (argc < 5) { std::puts ("try_engine weights.bin in.f32 out.f32 buffer_size [fixed_volume]"); return 1; }
    const auto weights = load (argv[1]);
    if (weights.size() != Network::numWeights) { std::puts ("wrong weights file"); return 1; }
    auto x = load (argv[2]);
    const auto length = x.size();
    x.resize (length + Cleaner::delay, 0.0f);
    Cleaner cleaner (weights.data());
    if (argc > 5) cleaner.setFixedVolume ((float) std::atof (argv[5]));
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
    const double buffer = (double) size / 48000.0;
    std::printf ("%.2f %.2f %.2f\n", 100 * total * 48000.0 / (double) x.size(),
                 100 * times[times.size() * 999 / 1000] / buffer, 100 * times.back() / buffer);
    std::ofstream (argv[3], std::ios::binary)
        .write (reinterpret_cast<const char*> (x.data() + Cleaner::delay), (long) (length * 4));
}
