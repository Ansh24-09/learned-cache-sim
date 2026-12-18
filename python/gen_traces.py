#!/usr/bin/env python3
"""Synthetic workload generator.

Four workloads, each chosen to stress a different weakness of heuristic policies:

  zipf   static skewed popularity            -> LFU-friendly, LRU is decent
  scan   Zipf hot set + one-time cold scans  -> LRU is polluted by the scans
  shift  Zipf whose hot set drifts           -> LFU holds stale objects
  loop   Zipf + cyclic loop larger than cache-> LRU/FIFO thrash on the loop
  life   CDN-style object lifecycles        -> HELD OUT of training (zero-shot test):
         objects are born, receive a burst of accesses whose rate decays
         exponentially, then die; many are one-hit wonders

Output: raw little-endian uint64 keys, one per access (what `cachesim` reads).
These are SYNTHETIC traces. cachesim accepts any trace converted to this format,
so real traces can be dropped in (see README).
"""
import argparse
import os

import numpy as np


def zipf_ranks(rng, n, universe, alpha):
    w = 1.0 / np.power(np.arange(1, universe + 1, dtype=np.float64), alpha)
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    return np.searchsorted(cdf, rng.random(n))


def gen_zipf(rng, n, universe=100_000, alpha=0.9):
    perm = rng.permutation(universe)
    return perm[zipf_ranks(rng, n, universe, alpha)]


def gen_scan(rng, n, hot=50_000, alpha=0.9, period=10_000, scan_len=4_000):
    # every period: (period - scan_len) Zipf accesses, then scan_len brand-new ids
    perm = rng.permutation(hot)
    out = np.empty(n, dtype=np.int64)
    next_cold = 10_000_000
    i = 0
    while i < n:
        z = min(period - scan_len, n - i)
        out[i:i + z] = perm[zipf_ranks(rng, z, hot, alpha)]
        i += z
        s = min(scan_len, n - i)
        out[i:i + s] = np.arange(next_cold, next_cold + s)
        next_cold += s
        i += s
    return out


def gen_shift(rng, n, universe=100_000, alpha=0.9, phase=100_000, top=5_000, swap=2_000):
    perm = rng.permutation(universe)
    out = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        m = min(phase, n - i)
        out[i:i + m] = perm[zipf_ranks(rng, m, universe, alpha)]
        i += m
        hot_idx = rng.choice(top, swap, replace=False)          # ranks that lose their ids...
        cold_idx = rng.choice(universe - top, swap, replace=False) + top  # ...to previously cold ids
        perm[hot_idx], perm[cold_idx] = perm[cold_idx].copy(), perm[hot_idx].copy()
    return out


def gen_loop(rng, n, hot=50_000, alpha=0.8, loop_len=6_000, p_zipf=0.5):
    perm = rng.permutation(hot)
    z = perm[zipf_ranks(rng, n, hot, alpha)]
    is_z = rng.random(n) < p_zipf
    loop_pos = (np.cumsum(~is_z) - 1) % loop_len
    return np.where(is_z, z, 10_000_000 + loop_pos)


def gen_life(rng, n, n_obj=460_000, horizon=1_000_000, mu=-0.36, sigma=1.5, tau_med=30_000, tau_sigma=1.0):
    """Each object: birth ~ U[0, horizon); expected #accesses c ~ lognormal (heavy tail, many 1-hit
    wonders); accesses land at birth + Exp(tau), i.e. an exponentially decaying rate."""
    birth = rng.random(n_obj) * horizon
    counts = np.maximum(rng.poisson(rng.lognormal(mu, sigma, n_obj)), 1)
    tau = tau_med * rng.lognormal(0.0, tau_sigma, n_obj)
    obj = np.repeat(np.arange(n_obj), counts)
    t = birth[obj] + rng.exponential(tau[obj])
    ids = obj[np.argsort(t, kind="stable")]
    assert len(ids) >= n, "increase n_obj"
    return ids[:n]


GENS = {"zipf": gen_zipf, "scan": gen_scan, "shift": gen_shift, "loop": gen_loop, "life": gen_life}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2], help="1 = train, 2 = test by convention")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for name, fn in GENS.items():
        for seed in args.seeds:
            rng = np.random.default_rng(seed * 1000 + sum(map(ord, name)))  # deterministic per (workload, seed)
            keys = fn(rng, args.n).astype("<u8")
            path = os.path.join(args.out_dir, f"{name}.seed{seed}.bin")
            keys.tofile(path)
            print(f"{path}: {len(keys)} accesses, {len(np.unique(keys))} unique objects")


if __name__ == "__main__":
    main()
