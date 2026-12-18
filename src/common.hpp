// Shared types: trace loading, next-use precomputation, tiny RNG.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace cs {

constexpr uint32_t NIL = 0xFFFFFFFFu;
constexpr uint64_t INF_NEXT = std::numeric_limits<uint64_t>::max();

// A trace is a sequence of object accesses. Keys are remapped to dense ids so
// that per-object state can live in flat arrays (no hashing on the hot path).
struct Trace {
    std::vector<uint32_t> ids;       // dense object id per access
    std::vector<uint64_t> next_use;  // index of the next access to the same object (INF_NEXT if none)
    uint32_t n_objects = 0;
    size_t size() const { return ids.size(); }
};

// Input format: raw little-endian uint64 keys, one per access.
inline Trace load_trace(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::perror(("cannot open trace " + path).c_str());
        std::exit(1);
    }
    std::fseek(f, 0, SEEK_END);
    long bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    size_t n = static_cast<size_t>(bytes) / sizeof(uint64_t);
    std::vector<uint64_t> raw(n);
    if (std::fread(raw.data(), sizeof(uint64_t), n, f) != n) {
        std::fprintf(stderr, "short read on %s\n", path.c_str());
        std::exit(1);
    }
    std::fclose(f);

    Trace t;
    t.ids.resize(n);
    std::unordered_map<uint64_t, uint32_t> dense;
    dense.reserve(n / 2 + 16);
    for (size_t i = 0; i < n; ++i) {
        auto it = dense.find(raw[i]);
        if (it == dense.end()) it = dense.emplace(raw[i], static_cast<uint32_t>(dense.size())).first;
        t.ids[i] = it->second;
    }
    t.n_objects = static_cast<uint32_t>(dense.size());

    // Backward sweep: next_use[i] = index of the next access to the same object.
    t.next_use.assign(n, INF_NEXT);
    std::vector<uint64_t> seen(t.n_objects, INF_NEXT);
    for (size_t i = n; i-- > 0;) {
        t.next_use[i] = seen[t.ids[i]];
        seen[t.ids[i]] = i;
    }
    return t;
}

// xorshift64* -- deterministic, fast, good enough for sampling.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
    uint64_t below(uint64_t n) { return next() % n; }
};

}  // namespace cs
