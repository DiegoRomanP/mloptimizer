// Counter-based RNG: each (seed, generation, index) has its own independent stream.
//
// With a single sequential generator, the random numbers an offspring gets depend on how
// many draws the threads before it consumed, so the result changes with the number of
// OpenMP threads. Deriving the stream from (seed, gen, idx) makes every offspring's draws
// independent of the schedule: the population is identical with 1 or 12 threads.
//
// mloptimizer/_native/_fallback.py mirrors this generator bit for bit.
#pragma once
#include <cmath>
#include <cstdint>

namespace mlopt {

constexpr uint64_t GOLDEN = 0x9E3779B97F4A7C15ULL;
constexpr double PI = 3.14159265358979323846;

inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline uint64_t splitmix64(uint64_t x) { return mix64(x + GOLDEN); }

struct CounterRng {
    uint64_t state;

    CounterRng(uint64_t seed, uint64_t gen, uint64_t idx)
        : state(splitmix64(seed ^ splitmix64(gen ^ splitmix64(idx)))) {}

    uint64_t next() {
        state += GOLDEN;
        return mix64(state);
    }

    // Uniform in [0, 1) with 53 random bits.
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

    // Uniform integer in [0, n).
    int64_t below(int64_t n) { return static_cast<int64_t>(uniform() * static_cast<double>(n)); }

    // Standard normal (Box-Muller, one value per call).
    double normal() {
        double u1 = uniform();
        double u2 = uniform();
        return std::sqrt(-2.0 * std::log(1.0 - u1)) * std::cos(2.0 * PI * u2);
    }
};

}  // namespace mlopt
