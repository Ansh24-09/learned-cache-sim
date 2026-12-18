// learned-cache-sim: trace-driven cache simulator with a learned eviction policy.
//
//   sim     replay a trace through one or more policies, print CSV
//   dump    emit (features, label) training rows using the SAME feature code the policy uses
//   predict score a rows file with an exported model (used by the LightGBM parity test)
#include <chrono>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>

#include "common.hpp"
#include "learned.hpp"
#include "policies.hpp"

using namespace cs;

static std::map<std::string, std::string> parse_args(int argc, char** argv, int from) {
    std::map<std::string, std::string> a;
    for (int i = from; i < argc; ++i) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0) { std::fprintf(stderr, "unexpected argument: %s\n", k.c_str()); std::exit(2); }
        k = k.substr(2);
        if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a[k] = argv[++i];
        else a[k] = "1";
    }
    return a;
}
static std::vector<std::string> split(const std::string& s, char d) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    for (std::string x; std::getline(ss, x, d);) if (!x.empty()) out.push_back(x);
    return out;
}
static std::string get(const std::map<std::string, std::string>& a, const std::string& k, const std::string& def = "") {
    auto it = a.find(k);
    return it == a.end() ? def : it->second;
}

static std::unique_ptr<Policy> make_policy(const std::string& name, size_t cap, const Trace& tr, int samples, uint64_t seed, const GBDT* model) {
    size_t n = tr.n_objects;
    if (name == "lru") return std::make_unique<LRU>(cap, n);
    if (name == "fifo") return std::make_unique<FIFO>(cap, n);
    if (name == "lfu") return std::make_unique<LFU>(cap, n);
    if (name == "arc") return std::make_unique<ARC>(cap, n);
    if (name == "wtinylfu") return std::make_unique<WTinyLFU>(cap, n);
    if (name == "opt") return std::make_unique<Belady>(cap, n, tr);
    if (name == "slru") return std::make_unique<Sampled>(cap, n, tr, Scorer::SampledLRU, samples, seed);
    if (name == "oracle") return std::make_unique<Sampled>(cap, n, tr, Scorer::SampledOracle, samples, seed);
    if (name == "learned") {
        if (!model) { std::fprintf(stderr, "policy 'learned' needs --model\n"); std::exit(2); }
        return std::make_unique<Sampled>(cap, n, tr, Scorer::Model, samples, seed, model);
    }
    std::fprintf(stderr, "unknown policy: %s\n", name.c_str());
    std::exit(2);
}

static int cmd_sim(const std::map<std::string, std::string>& a) {
    Trace tr = load_trace(get(a, "trace"));
    std::string workload = get(a, "name", get(a, "trace"));
    int samples = std::stoi(get(a, "samples", "32"));
    if (samples < 1 || samples > GBDT::MAX_BATCH) { std::fprintf(stderr, "--samples must be in [1,%d]\n", GBDT::MAX_BATCH); return 2; }
    uint64_t seed = std::stoull(get(a, "seed", "1"));
    bool check = a.count("check") > 0;
    GBDT model;
    bool have_model = false;
    if (a.count("model")) {
        if (!model.load(get(a, "model"), std::stoull(get(a, "max-trees", "0")))) { std::fprintf(stderr, "cannot load model %s\n", get(a, "model").c_str()); return 1; }
        have_model = true;
    }
    if (a.count("header"))
        std::printf("workload,policy,capacity,accesses,hits,hit_rate,seconds,mops,evictions,decision_ns\n");
    for (const auto& cs_ : split(get(a, "capacity", "1000"), ',')) {
        size_t cap = std::stoull(cs_);
        for (const auto& pn : split(get(a, "policies", "lru,fifo,lfu,arc,wtinylfu,opt"), ',')) {
            auto p = make_policy(pn, cap, tr, samples, seed, have_model ? &model : nullptr);
            uint64_t hits = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (uint64_t t = 0; t < tr.size(); ++t) {
                hits += p->access(t, tr.ids[t]);
                if (check && p->resident() > cap) {
                    std::fprintf(stderr, "INVARIANT VIOLATED: %s holds %zu > capacity %zu at t=%llu\n", p->name().c_str(), p->resident(), cap, (unsigned long long)t);
                    return 3;
                }
            }
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::map<std::string, double> extra;
            p->report(extra);
            std::printf("%s,%s,%zu,%zu,%llu,%.6f,%.4f,%.3f,%.0f,%.0f\n", workload.c_str(), p->name().c_str(), cap, tr.size(),
                        (unsigned long long)hits, double(hits) / tr.size(), secs, tr.size() / secs / 1e6,
                        extra.count("evictions") ? extra["evictions"] : 0.0, extra.count("decision_ns") ? extra["decision_ns"] : 0.0);
            std::fflush(stdout);
        }
    }
    return 0;
}

// Training rows: float32 [NF features..., label], label = log2(1 + min(residual, CAP)).
// For each access (object o, time L, next access N) we draw one evaluation time
// T in [L, N-1] log-uniformly in age, i.e. we ask "o was last touched at L, it is
// now T and it has not been touched since -- how long until its next access?".
// That is exactly the question the eviction policy asks of every sampled resident.
static int cmd_dump(const std::map<std::string, std::string>& a) {
    Trace tr = load_trace(get(a, "trace"));
    Rng rng(std::stoull(get(a, "seed", "7")));
    int per_access = std::stoi(get(a, "per-access", "1"));
    FILE* out = std::fopen(get(a, "out").c_str(), "wb");
    if (!out) { std::perror("open out"); return 1; }
    std::vector<ObjMeta> meta(tr.n_objects);
    std::vector<float> buf;
    buf.reserve(1 << 20);
    size_t n = tr.size(), rows = 0;
    for (size_t i = 0; i < n; ++i) {
        ObjMeta& m = meta[tr.ids[i]];
        meta_update(m, i);
        uint64_t nxt = tr.next_use[i];
        uint64_t max_age = nxt == INF_NEXT ? (n - 1 - i) : (nxt - i - 1);
        for (int k = 0; k < per_access; ++k) {
            uint64_t age = static_cast<uint64_t>(std::exp(rng.uniform() * std::log(double(max_age) + 1.0))) - 1;
            if (age > max_age) age = max_age;
            uint64_t T = i + age;
            float f[NF];
            features(m, T, f);
            double resid = nxt == INF_NEXT ? LABEL_CAP : std::min<double>(double(nxt - T), LABEL_CAP);
            for (int j = 0; j < NF; ++j) buf.push_back(f[j]);
            buf.push_back(static_cast<float>(std::log2(1.0 + resid)));
            ++rows;
        }
        if (buf.size() >= (1u << 20)) { std::fwrite(buf.data(), sizeof(float), buf.size(), out); buf.clear(); }
    }
    std::fwrite(buf.data(), sizeof(float), buf.size(), out);
    std::fclose(out);
    std::fprintf(stderr, "dump: %zu rows from %zu accesses (%u objects)\n", rows, n, tr.n_objects);
    return 0;
}


// On-policy training rows: drive a cache with `--driver` (oracle|slru|learned) and dump candidate
// features + true residual labels at eviction events. Run with several capacities and concatenate.
static int cmd_dump_evict(const std::map<std::string, std::string>& a) {
    Trace tr = load_trace(get(a, "trace"));
    size_t cap = std::stoull(get(a, "capacity", "5000"));
    int samples = std::stoi(get(a, "samples", "32"));
    if (samples < 1 || samples > GBDT::MAX_BATCH) { std::fprintf(stderr, "--samples out of range\n"); return 2; }
    std::string driver = get(a, "driver", "oracle");
    GBDT model;
    Scorer sc = driver == "slru" ? Scorer::SampledLRU : driver == "learned" ? Scorer::Model : Scorer::SampledOracle;
    if (sc == Scorer::Model && !model.load(get(a, "model"), std::stoull(get(a, "max-trees", "0")))) { std::fprintf(stderr, "need --model\n"); return 1; }
    FILE* out = std::fopen(get(a, "out").c_str(), a.count("append") ? "ab" : "wb");
    if (!out) { std::perror("open out"); return 1; }
    Sampled p(cap, tr.n_objects, tr, sc, samples, std::stoull(get(a, "seed", "3")), sc == Scorer::Model ? &model : nullptr);
    p.set_dump(out, std::stod(get(a, "keep", "0.25")), std::stoi(get(a, "per-evict", "2")), std::stoull(get(a, "dump-seed", "9")));
    for (uint64_t t = 0; t < tr.size(); ++t) p.access(t, tr.ids[t]);
    std::fclose(out);
    std::fprintf(stderr, "dump-evict(%s, cap %zu): %llu rows\n", driver.c_str(), cap, (unsigned long long)p.dumped());
    return 0;
}

static int cmd_predict(const std::map<std::string, std::string>& a) {
    GBDT model;
    if (!model.load(get(a, "model"))) { std::fprintf(stderr, "cannot load model\n"); return 1; }
    FILE* in = std::fopen(get(a, "rows").c_str(), "rb");
    FILE* out = std::fopen(get(a, "out").c_str(), "wb");
    if (!in || !out) { std::perror("open"); return 1; }
    float row[NF + 1];
    while (std::fread(row, sizeof(float), NF + 1, in) == NF + 1) {
        double p = model.predict(row);
        std::fwrite(&p, sizeof(double), 1, out);
    }
    std::fclose(in);
    std::fclose(out);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s sim|dump|predict [--key value ...]\n", argv[0]);
        return 2;
    }
    std::string cmd = argv[1];
    auto args = parse_args(argc, argv, 2);
    if (cmd == "sim") return cmd_sim(args);
    if (cmd == "dump") return cmd_dump(args);
    if (cmd == "predict") return cmd_predict(args);
    if (cmd == "dump-evict") return cmd_dump_evict(args);
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 2;
}
