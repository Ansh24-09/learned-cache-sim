// Baseline eviction policies: LRU, FIFO, LFU, ARC, W-TinyLFU and Belady's OPT.
// All policies work on dense object ids and unit-size objects (capacity = #objects).
#pragma once
#include <algorithm>
#include <cassert>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "common.hpp"

namespace cs {

struct Policy {
    virtual ~Policy() = default;
    // Process access number `t` to object `id`. Returns true on a cache hit.
    virtual bool access(uint64_t t, uint32_t id) = 0;
    virtual std::string name() const = 0;
    virtual size_t resident() const = 0;  // objects currently cached (for invariant checks)
    virtual void report(std::map<std::string, double>&) const {}
};

// A set of intrusive doubly-linked lists over dense ids. Each id may be on at
// most one list at a time (callers track membership). All operations are O(1).
class Lists {
public:
    Lists(size_t n_ids, size_t n_lists)
        : prev_(n_ids, NIL), next_(n_ids, NIL), head_(n_lists, NIL), tail_(n_lists, NIL), len_(n_lists, 0) {}
    void push_front(size_t k, uint32_t id) {
        prev_[id] = NIL;
        next_[id] = head_[k];
        if (head_[k] != NIL) prev_[head_[k]] = id; else tail_[k] = id;
        head_[k] = id;
        ++len_[k];
    }
    void remove(size_t k, uint32_t id) {
        uint32_t p = prev_[id], n = next_[id];
        if (p != NIL) next_[p] = n; else head_[k] = n;
        if (n != NIL) prev_[n] = p; else tail_[k] = p;
        prev_[id] = next_[id] = NIL;
        --len_[k];
    }
    uint32_t back(size_t k) const { return tail_[k]; }
    size_t size(size_t k) const { return len_[k]; }

private:
    std::vector<uint32_t> prev_, next_, head_, tail_;
    std::vector<size_t> len_;
};

// ---------------------------------------------------------------- LRU / FIFO
class LRU : public Policy {
public:
    LRU(size_t cap, size_t n_obj) : cap_(cap), l_(n_obj, 1), in_(n_obj, 0) {}
    bool access(uint64_t, uint32_t id) override {
        if (in_[id]) {
            l_.remove(0, id);
            l_.push_front(0, id);
            return true;
        }
        if (n_ == cap_) {
            uint32_t v = l_.back(0);
            l_.remove(0, v);
            in_[v] = 0;
            --n_;
        }
        l_.push_front(0, id);
        in_[id] = 1;
        ++n_;
        return false;
    }
    std::string name() const override { return "LRU"; }
    size_t resident() const override { return n_; }

private:
    size_t cap_, n_ = 0;
    Lists l_;
    std::vector<uint8_t> in_;
};

class FIFO : public Policy {
public:
    FIFO(size_t cap, size_t n_obj) : cap_(cap), l_(n_obj, 1), in_(n_obj, 0) {}
    bool access(uint64_t, uint32_t id) override {
        if (in_[id]) return true;
        if (n_ == cap_) {
            uint32_t v = l_.back(0);
            l_.remove(0, v);
            in_[v] = 0;
            --n_;
        }
        l_.push_front(0, id);
        in_[id] = 1;
        ++n_;
        return false;
    }
    std::string name() const override { return "FIFO"; }
    size_t resident() const override { return n_; }

private:
    size_t cap_, n_ = 0;
    Lists l_;
    std::vector<uint8_t> in_;
};

// ----------------------------------------------------------------------- LFU
// In-cache LFU (counts reset on eviction); ties broken by least-recent access.
class LFU : public Policy {
public:
    LFU(size_t cap, size_t n_obj) : cap_(cap), freq_(n_obj, 0), last_(n_obj, 0), in_(n_obj, 0) {}
    bool access(uint64_t t, uint32_t id) override {
        if (in_[id]) {
            order_.erase({freq_[id], last_[id], id});
            ++freq_[id];
            last_[id] = t;
            order_.insert({freq_[id], t, id});
            return true;
        }
        if (order_.size() == cap_) {
            auto it = order_.begin();
            in_[std::get<2>(*it)] = 0;
            order_.erase(it);
        }
        freq_[id] = 1;
        last_[id] = t;
        in_[id] = 1;
        order_.insert({1u, t, id});
        return false;
    }
    std::string name() const override { return "LFU"; }
    size_t resident() const override { return order_.size(); }

private:
    size_t cap_;
    std::vector<uint32_t> freq_;
    std::vector<uint64_t> last_;
    std::vector<uint8_t> in_;
    std::set<std::tuple<uint32_t, uint64_t, uint32_t>> order_;
};

// ----------------------------------------------------------------------- ARC
// Megiddo & Modha, "ARC: A Self-Tuning, Low Overhead Replacement Cache" (FAST'03).
class ARC : public Policy {
public:
    ARC(size_t cap, size_t n_obj) : c_(cap), l_(n_obj, 4), where_(n_obj, NONE) {}
    bool access(uint64_t, uint32_t id) override {
        uint8_t w = where_[id];
        if (w == T1 || w == T2) {  // case I: cache hit
            move_to(w, T2, id);
            return true;
        }
        size_t b1 = l_.size(B1), b2 = l_.size(B2);
        if (w == B1) {  // case II: ghost hit in B1 -> favour recency
            size_t delta = b1 >= b2 ? 1 : b2 / b1;
            p_ = std::min(c_, p_ + delta);
            replace(false);
            move_to(B1, T2, id);
            return false;
        }
        if (w == B2) {  // case III: ghost hit in B2 -> favour frequency
            size_t delta = b2 >= b1 ? 1 : b1 / b2;
            p_ = p_ > delta ? p_ - delta : 0;
            replace(true);
            move_to(B2, T2, id);
            return false;
        }
        // case IV: complete miss
        size_t t1 = l_.size(T1), t2 = l_.size(T2);
        if (t1 + b1 == c_) {
            if (t1 < c_) {
                drop(B1, l_.back(B1));
                replace(false);
            } else {
                drop(T1, l_.back(T1));
            }
        } else if (t1 + b1 < c_ && t1 + t2 + b1 + b2 >= c_) {
            if (t1 + t2 + b1 + b2 == 2 * c_) drop(B2, l_.back(B2));
            replace(false);
        }
        l_.push_front(T1, id);
        where_[id] = T1;
        return false;
    }
    std::string name() const override { return "ARC"; }
    size_t resident() const override { return l_.size(T1) + l_.size(T2); }

private:
    enum : uint8_t { T1 = 0, T2 = 1, B1 = 2, B2 = 3, NONE = 0xFF };
    void move_to(uint8_t from, uint8_t to, uint32_t id) {
        l_.remove(from, id);
        l_.push_front(to, id);
        where_[id] = to;
    }
    void drop(uint8_t list, uint32_t id) {
        l_.remove(list, id);
        where_[id] = NONE;
    }
    void replace(bool hit_in_b2) {
        size_t t1 = l_.size(T1);
        bool from_t1 = t1 >= 1 && ((hit_in_b2 && t1 == p_) || t1 > p_);
        if (!from_t1 && l_.size(T2) == 0) from_t1 = true;  // defensive; unreachable per ARC invariants
        if (from_t1) move_to(T1, B1, l_.back(T1));
        else move_to(T2, B2, l_.back(T2));
    }
    size_t c_, p_ = 0;
    Lists l_;
    std::vector<uint8_t> where_;
};

// ------------------------------------------------------------------ W-TinyLFU
// Einziger et al., "TinyLFU" (ACM ToS'17); structure follows Caffeine: a 1% LRU
// window in front of a segmented-LRU main cache (20% probation / 80% protected),
// with a count-min-sketch frequency filter deciding window-victim vs main-victim.
class WTinyLFU : public Policy {
public:
    WTinyLFU(size_t cap, size_t n_obj)
        : cap_(cap), l_(n_obj, 3), where_(n_obj, NONE) {
        win_cap_ = std::max<size_t>(1, cap / 100);
        main_cap_ = cap > win_cap_ ? cap - win_cap_ : 0;
        prot_cap_ = static_cast<size_t>(main_cap_ * 0.8);
        size_t w = 64;
        while (w < cap * 2) w <<= 1;
        width_ = w;
        for (auto& r : rows_) r.assign(width_, 0);
        sample_ = std::max<size_t>(cap * 10, 640);
    }
    bool access(uint64_t, uint32_t id) override {
        sketch_add(id);
        uint8_t w = where_[id];
        if (w == WIN) {
            l_.remove(WIN, id);
            l_.push_front(WIN, id);
            return true;
        }
        if (w == PROB) {  // promote to protected
            l_.remove(PROB, id);
            l_.push_front(PROT, id);
            where_[id] = PROT;
            if (l_.size(PROT) > prot_cap_) {
                uint32_t d = l_.back(PROT);
                l_.remove(PROT, d);
                l_.push_front(PROB, d);
                where_[d] = PROB;
            }
            return true;
        }
        if (w == PROT) {
            l_.remove(PROT, id);
            l_.push_front(PROT, id);
            return true;
        }
        // miss: insert into the window, then maybe push the window's LRU into main
        l_.push_front(WIN, id);
        where_[id] = WIN;
        if (l_.size(WIN) > win_cap_) {
            uint32_t cand = l_.back(WIN);
            l_.remove(WIN, cand);
            where_[cand] = NONE;
            size_t main_n = l_.size(PROB) + l_.size(PROT);
            if (main_n < main_cap_) {
                l_.push_front(PROB, cand);
                where_[cand] = PROB;
            } else if (main_cap_ == 0) {
                // degenerate tiny cache: window only
            } else {
                uint8_t vlist = l_.size(PROB) ? PROB : PROT;
                uint32_t victim = l_.back(vlist);
                if (sketch_est(cand) > sketch_est(victim)) {
                    l_.remove(vlist, victim);
                    where_[victim] = NONE;
                    l_.push_front(PROB, cand);
                    where_[cand] = PROB;
                }  // else: candidate is dropped (already unlinked above)
            }
        }
        return false;
    }
    std::string name() const override { return "W-TinyLFU"; }
    size_t resident() const override { return l_.size(WIN) + l_.size(PROB) + l_.size(PROT); }

private:
    enum : uint8_t { WIN = 0, PROB = 1, PROT = 2, NONE = 0xFF };
    static uint32_t mix(uint32_t x, uint32_t seed) {
        uint64_t h = (static_cast<uint64_t>(x) + seed) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
        h *= 0xBF58476D1CE4E5B9ull;
        return static_cast<uint32_t>(h >> 32);
    }
    uint32_t sketch_est(uint32_t id) const {
        uint32_t m = 255;
        for (int r = 0; r < 4; ++r) m = std::min<uint32_t>(m, rows_[r][mix(id, r * 0x1234567u + 1) & (width_ - 1)]);
        return m;
    }
    void sketch_add(uint32_t id) {
        for (int r = 0; r < 4; ++r) {
            uint8_t& c = rows_[r][mix(id, r * 0x1234567u + 1) & (width_ - 1)];
            if (c < 15) ++c;  // 4-bit saturating counters (stored in bytes)
        }
        if (++additions_ >= sample_) {  // periodic aging: halve every counter
            for (auto& r : rows_)
                for (auto& c : r) c >>= 1;
            additions_ = 0;
        }
    }
    size_t cap_, win_cap_, main_cap_, prot_cap_, width_, sample_, additions_ = 0;
    Lists l_;
    std::vector<uint8_t> where_;
    std::vector<uint8_t> rows_[4];
};

// ------------------------------------------------------------------- Belady
// Offline optimum (bypass allowed): on a miss, evict -- or refuse to admit --
// whichever of {resident objects, incoming object} is reused farthest in the
// future. This is an upper bound no online policy can beat.
class Belady : public Policy {
public:
    Belady(size_t cap, size_t n_obj, const Trace& tr) : cap_(cap), tr_(tr), cur_(n_obj, INF_NEXT), in_(n_obj, 0) {}
    bool access(uint64_t t, uint32_t id) override {
        uint64_t nxt = tr_.next_use[t];
        if (in_[id]) {
            set_.erase({cur_[id], id});
            cur_[id] = nxt;
            set_.insert({nxt, id});
            return true;
        }
        if (set_.size() < cap_) {
            admit(id, nxt);
            return false;
        }
        auto far = std::prev(set_.end());
        if (nxt >= far->first) return false;  // incoming object is the farthest: bypass
        in_[far->second] = 0;
        set_.erase(far);
        admit(id, nxt);
        return false;
    }
    std::string name() const override { return "Belady(OPT)"; }
    size_t resident() const override { return set_.size(); }

private:
    void admit(uint32_t id, uint64_t nxt) {
        cur_[id] = nxt;
        in_[id] = 1;
        set_.insert({nxt, id});
    }
    size_t cap_;
    const Trace& tr_;
    std::vector<uint64_t> cur_;
    std::vector<uint8_t> in_;
    std::set<std::pair<uint64_t, uint32_t>> set_;
};

}  // namespace cs
