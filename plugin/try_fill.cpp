// For check_fill.py: fills the holes between two raw 32-bit float files, and measures the time.
//   try_fill before after out rate piece amount drive tone memory smooth width quality strength fixed lows movement channel time
#include "Fill.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

static std::vector<float> read (const char* path)
{
    std::ifstream in (path, std::ios::binary | std::ios::ate);
    std::vector<float> x ((size_t) in.tellg() / 4);
    in.seekg (0);
    in.read (reinterpret_cast<char*> (x.data()), (std::streamsize) (x.size() * 4));
    return x;
}

int main (int count, char** args)
{
    if (count != 19)
        return 1;
    const auto number = [args] (int i) { return (float) std::atof (args[i]); };
    auto before = read (args[1]), after = read (args[2]);
    const int rate = std::atoi (args[4]), piece = std::atoi (args[5]);
    FillSettings s { true, number (6), number (7), number (8), number (9), number (10), number (11),
                           std::atoi (args[12]), number (13), std::atoi (args[14]) != 0, number (15), number (16), true };
    Fill fill (rate / 48000, std::atoi (args[17]));
    const long long first = std::atoll (args[18]);
    std::vector<float> out (before.size());
    std::vector<double> times;
    for (size_t i = 0; i < before.size(); i += (size_t) piece)
    {
        const int n = (int) std::min ((size_t) piece, before.size() - i);
        s.time = first + (long long) i;
        const auto start = std::chrono::steady_clock::now();
        fill.process (&before[i], &after[i], &out[i], n, s);
        times.push_back (std::chrono::duration<double> (std::chrono::steady_clock::now() - start).count() * rate / piece);
    }
    std::ofstream (args[3], std::ios::binary).write (reinterpret_cast<const char*> (out.data()), (std::streamsize) (out.size() * 4));
    double sum = 0.0;
    for (double t : times)
        sum += t;
    std::sort (times.begin(), times.end());
    std::printf ("%.2f %.2f %.2f\n", 100.0 * sum / (double) times.size(), 100.0 * times[times.size() * 999 / 1000], 100.0 * times.back());
}
