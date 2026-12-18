// Learned eviction: per-object feature state, a flat-array GBDT evaluator, and a
// sampled-eviction engine (the same engine also runs LRU / oracle scorers so the
// *model's* contribution can be isolated from the *sampling* mechanism).
#pragma once
#include <chrono>
#include <cmath>
#include <fstream>
#include <sstream>

#include "policies.hpp"

namespace cs {

// ------------------------------------------------------------------ features
constexpr int NF = 8;                       // number of model features
constexpr float H_SHORT = 4096.f;           // half-life of the short-horizon decayed counter
constexpr float H_LONG = 131072.f;          // half-life of the long-horizon decayed counter
constexpr double LABEL_CAP = 4194304.0;     // 2^22: residual time cap (also stands in for "never reused")

struct ObjMeta {
    uint64_t last = 0;      // time of last access
    uint32_t count = 0;     // accesses so far
    uint32_t g1 = 0, g2 = 0, g3 = 0;  // last three inter-arrival gaps (0 = unknown)
    float edc_s = 0.f, edc_l = 0.f;   // exponentially decayed access counters
};

// Call on every access to the object (hit or miss), in trace order.
inline void meta_update(ObjMeta& m, uint64_t t) {
    if (m.count > 0) {
        uint64_t gap = t - m.last;
        uint32_t g = gap > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(gap);
        m.g3 = m.g2;
        m.g2 = m.g1;
        m.g1 = g;
        m.edc_s = m.edc_s * std::exp2(-static_cast<float>(gap) / H_SHORT) + 1.f;
        m.edc_l = m.edc_l * std::exp2(-static_cast<float>(gap) / H_LONG) + 1.f;
    } else {
        m.edc_s = m.edc_l = 1.f;
    }
    ++m.count;
    m.last = t;
}

// Feature vector for "object with state m, evaluated at time T >= m.last".
// This single function is used by BOTH the training-data dumper and the live
// simulator, so there is no training/serving skew by construction.
inline void features(const ObjMeta& m, uint64_t T, float* f) {
    float age = static_cast<float>(T - m.last);
    f[0] = std::log2(1.f + age);
    f[1] = m.g1 ? std::log2(1.f + static_cast<float>(m.g1)) : -1.f;
    f[2] = m.g2 ? std::log2(1.f + static_cast<float>(m.g2)) : -1.f;
    f[3] = m.g3 ? std::log2(1.f + static_cast<float>(m.g3)) : -1.f;
    f[4] = std::log2(1.f + static_cast<float>(m.count));
    f[5] = m.edc_s * std::exp2(-age / H_SHORT);
    f[6] = m.edc_l * std::exp2(-age / H_LONG);
    f[7] = m.g1 ? f[0] - f[1] : 0.f;  // how overdue is the object relative to its last gap?
}

// ---------------------------------------------------------------------- GBDT
// Gradient-boosted regression trees flattened into struct-of-arrays. Semantics
// match LightGBM numerical splits: go left iff x <= threshold.
class GBDT {
public:
    // Load the first `max_trees` trees (0 = all). Boosting is sequential, so a prefix
    // of the ensemble is itself a valid, smaller model -- used for the cost/quality ablation.
    bool load(const std::string& path, size_t max_trees = 0) {
        std::ifstream in(path);
        if (!in) return false;
        std::string tag;
        int nf = 0;
        size_t n_trees = 0;
        in >> tag >> nf >> n_trees;
        if (tag != "gbdt" || nf != NF) return false;
        if (max_trees && max_trees < n_trees) n_trees = max_trees;
        for (size_t t = 0; t < n_trees; ++t) {
            size_t n_nodes;
            in >> tag >> n_nodes;
            int32_t base = static_cast<int32_t>(nodes_.size());
            roots_.push_back(base);
            for (size_t i = 0; i < n_nodes; ++i) {
                int f, l, r;
                double thr;
                in >> f >> thr >> l >> r;
                Node nd{};
                if (f < 0) {
                    // Leaf: the value rides in the threshold slot of the text format. It loops to
                    // itself (x <= +inf is always true) so fixed-depth traversal can overshoot safely.
                    nd.val = thr;
                    nd.feat = 0;
                    nd.thr = std::numeric_limits<float>::infinity();
                    nd.left = nd.right = base + static_cast<int32_t>(i);
                } else {
                    nd.feat = static_cast<int16_t>(f);
                    nd.thr = floor_to_float(thr);
                    nd.left = base + l;
                    nd.right = base + r;
                }
                nodes_.push_back(nd);
            }
            depth_.push_back(tree_depth(base, 0));
        }
        return !roots_.empty() && in.good();
    }
    size_t n_trees() const { return roots_.size(); }
    double predict(const float* x) const {
        double out;
        predict_batch(x, 1, &out);
        return out;
    }
    // Score n rows (row-major, NF floats each). Trees are traversed level by level for ALL rows
    // at once with a branchless select, so the CPU overlaps the n independent pointer chases
    // instead of stalling on one mispredicted branch per node.
    static constexpr int MAX_BATCH = 256;
    void predict_batch(const float* X, int n, double* out) const {
        int32_t cur[MAX_BATCH];
        const Node* base = nodes_.data();
        for (int i = 0; i < n; ++i) out[i] = 0.0;
        for (size_t t = 0; t < roots_.size(); ++t) {
            for (int i = 0; i < n; ++i) cur[i] = roots_[t];
            for (int d = 0; d < depth_[t]; ++d)
                for (int i = 0; i < n; ++i) {
                    const Node& nd = base[cur[i]];
                    // arithmetic select: compilers turn ?: into a (badly predicted) branch here
                    int32_t go_left = -static_cast<int32_t>(X[i * NF + nd.feat] <= nd.thr);
                    cur[i] = nd.right + ((nd.left - nd.right) & go_left);
                }
            for (int i = 0; i < n; ++i) out[i] += base[cur[i]].val;
        }
    }

private:
    struct Node {  // 24 bytes; one cache line holds ~2.7 nodes
        double val;
        float thr;
        int16_t feat;
        int32_t left, right;
    };
    // LightGBM compares (double)x <= (double)threshold with float32 inputs. The largest
    // float <= threshold gives bit-identical decisions with a cheaper float compare.
    static float floor_to_float(double t) {
        float f = static_cast<float>(t);
        if (static_cast<double>(f) > t) f = std::nextafter(f, -std::numeric_limits<float>::infinity());
        return f;
    }
    int tree_depth(int32_t base, int32_t k) const {
        const Node& nd = nodes_[base + k];
        if (nd.left == base + k) return 0;  // leaf (self-loop)
        return 1 + std::max(tree_depth(base, nd.left - base), tree_depth(base, nd.right - base));
    }
    std::vector<int32_t> roots_;
    std::vector<int> depth_;
    std::vector<Node> nodes_;
};

// ------------------------------------------------------- sampled eviction
enum class Scorer { SampledLRU, SampledOracle, Model };

// On a miss with a full cache: draw S random resident objects (with replacement)
// and evict the one the scorer says will be needed furthest in the future.
//   SampledLRU    : furthest = least recently used  (Redis-style approximate LRU)
//   SampledOracle : furthest = true next use          (upper bound for this mechanism)
//   Model         : furthest = GBDT-predicted residual time
class Sampled : public Policy {
public:
    Sampled(size_t cap, size_t n_obj, const Trace& tr, Scorer sc, int samples, uint64_t seed, const GBDT* model = nullptr)
        : cap_(cap), tr_(tr), sc_(sc), S_(samples), rng_(seed), model_(model), meta_(n_obj), pos_(n_obj, NIL), nxt_(n_obj, INF_NEXT) {
        res_.reserve(cap);
    }
    bool access(uint64_t t, uint32_t id) override {
        meta_update(meta_[id], t);
        nxt_[id] = tr_.next_use[t];
        if (pos_[id] != NIL) return true;
        if (res_.size() == cap_) {
            uint32_t v = choose(t);
            uint32_t slot = pos_[v];
            res_[slot] = res_.back();
            pos_[res_[slot]] = slot;
            res_.pop_back();
            pos_[v] = NIL;
            ++evictions_;
        }
        pos_[id] = static_cast<uint32_t>(res_.size());
        res_.push_back(id);
        return false;
    }
    std::string name() const override {
        switch (sc_) {
            case Scorer::SampledLRU: return "Sampled-LRU(" + std::to_string(S_) + ")";
            case Scorer::SampledOracle: return "Sampled-Oracle(" + std::to_string(S_) + ")";
            default: return "Learned-GBDT(" + std::to_string(S_) + ")";
        }
    }
    size_t resident() const override { return res_.size(); }
    void report(std::map<std::string, double>& out) const override {
        out["evictions"] = static_cast<double>(evictions_);
        if (sc_ == Scorer::Model && evictions_)
            out["decision_ns"] = static_cast<double>(decision_ns_) / static_cast<double>(evictions_);
    }

private:
    uint32_t choose(uint64_t t) {
        using clk = std::chrono::steady_clock;
        clk::time_point t0;
        if (sc_ == Scorer::Model) t0 = clk::now();
        uint32_t cand[GBDT::MAX_BATCH];
        for (int i = 0; i < S_; ++i) cand[i] = res_[rng_.below(res_.size())];
        int arg = 0;
        if (sc_ == Scorer::SampledLRU) {
            for (int i = 1; i < S_; ++i)
                if (meta_[cand[i]].last < meta_[cand[arg]].last) arg = i;
        } else if (sc_ == Scorer::SampledOracle) {
            for (int i = 1; i < S_; ++i)
                if (nxt_[cand[i]] > nxt_[cand[arg]]) arg = i;
        } else {
            float F[GBDT::MAX_BATCH * NF];
            double score[GBDT::MAX_BATCH];
            for (int i = 0; i < S_; ++i) features(meta_[cand[i]], t, F + i * NF);
            model_->predict_batch(F, S_, score);  // predicted log2(1 + residual time) per candidate
            for (int i = 1; i < S_; ++i)
                if (score[i] > score[arg]) arg = i;
            decision_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count();
        }
        maybe_dump(cand, S_, t);
        return cand[arg];
    }
    // On-policy training data: at (a random fraction of) real eviction events, record the features of
    // some of the candidates the policy is looking at, labelled with their TRUE time to next access.
    // This is exactly the distribution the model is queried on at inference time.
    void maybe_dump(const uint32_t* cand, int n, uint64_t t) {
        if (!dump_ || drng_.uniform() >= dump_keep_) return;
        for (int j = 0; j < dump_k_; ++j) {
            uint32_t c = cand[drng_.below(n)];
            float row[NF + 1];
            features(meta_[c], t, row);
            double resid = nxt_[c] == INF_NEXT ? LABEL_CAP : std::min<double>(double(nxt_[c] - t), LABEL_CAP);
            row[NF] = static_cast<float>(std::log2(1.0 + resid));
            std::fwrite(row, sizeof(float), NF + 1, dump_);
            ++dumped_;
        }
    }
public:
    void set_dump(FILE* f, double keep, int k, uint64_t seed) { dump_ = f; dump_keep_ = keep; dump_k_ = k; drng_ = Rng(seed); }
    uint64_t dumped() const { return dumped_; }
private:
    size_t cap_;
    const Trace& tr_;
    Scorer sc_;
    int S_;
    Rng rng_;
    const GBDT* model_;
    std::vector<ObjMeta> meta_;
    std::vector<uint32_t> res_, pos_;
    std::vector<uint64_t> nxt_;
    uint64_t evictions_ = 0, decision_ns_ = 0, dumped_ = 0;
    FILE* dump_ = nullptr;
    double dump_keep_ = 0;
    int dump_k_ = 0;
    Rng drng_{1};
};

}  // namespace cs
