#!/usr/bin/env python3
"""Cross-check the C++ policies against independent, naive Python reference
implementations on small random traces, and check global invariants:

  * LRU, FIFO, LFU, ARC hit counts must equal the references EXACTLY
  * Belady(OPT) must equal a brute-force optimum and dominate every other policy
  * no policy may ever hold more than `capacity` objects (cachesim --check)
"""
import os
import subprocess
import sys
import tempfile
from collections import OrderedDict, deque

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "cachesim")


def ref_lru(trace, c):
    d, hits = OrderedDict(), 0
    for x in trace:
        if x in d:
            d.move_to_end(x)
            hits += 1
        else:
            if len(d) == c:
                d.popitem(last=False)
            d[x] = None
    return hits


def ref_fifo(trace, c):
    q, s, hits = deque(), set(), 0
    for x in trace:
        if x in s:
            hits += 1
        else:
            if len(q) == c:
                s.discard(q.popleft())
            q.append(x)
            s.add(x)
    return hits


def ref_lfu(trace, c):
    freq, last, hits = {}, {}, 0
    for t, x in enumerate(trace):
        if x in freq:
            freq[x] += 1
            last[x] = t
            hits += 1
        else:
            if len(freq) == c:
                v = min(freq, key=lambda k: (freq[k], last[k]))
                del freq[v], last[v]
            freq[x], last[x] = 1, t
    return hits


def ref_opt(trace, c):
    n = len(trace)
    nxt, seen = [n + 1] * n, {}
    for i in range(n - 1, -1, -1):
        nxt[i] = seen.get(trace[i], n + 1)
        seen[trace[i]] = i
    cache, hits = {}, 0  # key -> next use
    for i, x in enumerate(trace):
        if x in cache:
            hits += 1
            cache[x] = nxt[i]
            continue
        if len(cache) < c:
            cache[x] = nxt[i]
            continue
        far = max(cache, key=lambda k: cache[k])
        if nxt[i] >= cache[far]:
            continue  # bypass
        del cache[far]
        cache[x] = nxt[i]
    return hits


def ref_arc(trace, c):
    T1, T2, B1, B2 = OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()
    p, hits = 0, 0

    def replace(in_b2):
        if T1 and ((in_b2 and len(T1) == p) or len(T1) > p):
            k, _ = T1.popitem(last=False)
            B1[k] = None
        else:
            k, _ = T2.popitem(last=False)
            B2[k] = None

    for x in trace:
        if x in T1:
            del T1[x]
            T2[x] = None
            hits += 1
        elif x in T2:
            T2.move_to_end(x)
            hits += 1
        elif x in B1:
            p = min(c, p + (1 if len(B1) >= len(B2) else len(B2) // len(B1)))
            replace(False)
            del B1[x]
            T2[x] = None
        elif x in B2:
            p = max(0, p - (1 if len(B2) >= len(B1) else len(B1) // len(B2)))
            replace(True)
            del B2[x]
            T2[x] = None
        else:
            if len(T1) + len(B1) == c:
                if len(T1) < c:
                    B1.popitem(last=False)
                    replace(False)
                else:
                    T1.popitem(last=False)
            else:
                tot = len(T1) + len(T2) + len(B1) + len(B2)
                if len(T1) + len(B1) < c and tot >= c:
                    if tot == 2 * c:
                        B2.popitem(last=False)
                    replace(False)
            T1[x] = None
    return hits


REFS = {"LRU": ref_lru, "FIFO": ref_fifo, "LFU": ref_lfu, "ARC": ref_arc, "Belady(OPT)": ref_opt}


def make_trace(rng, kind, n=6000, universe=400):
    if kind == "zipf":
        w = 1 / np.arange(1, universe + 1) ** 0.9
        return rng.choice(universe, n, p=w / w.sum())
    if kind == "uniform":
        return rng.integers(0, universe, n)
    if kind == "loop":  # cyclic pattern interleaved with noise
        loop = np.arange(60)[np.arange(n) % 60]
        noise = rng.integers(1000, 1000 + universe, n)
        return np.where(rng.random(n) < 0.7, loop, noise)
    raise ValueError(kind)


def run_sim(trace, caps):
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
        np.asarray(trace, dtype="<u8").tofile(f)
        path = f.name
    try:
        out = subprocess.run(
            [BIN, "sim", "--trace", path, "--capacity", ",".join(map(str, caps)),
             "--policies", "lru,fifo,lfu,arc,wtinylfu,opt", "--check"],
            capture_output=True, text=True)
    finally:
        os.unlink(path)
    assert out.returncode == 0, f"cachesim failed:\n{out.stderr}"
    rows = {}
    for line in out.stdout.strip().splitlines():
        _, pol, cap, _, hits, *_ = line.split(",")
        rows[(pol, int(cap))] = int(hits)
    return rows


def main():
    rng = np.random.default_rng(0)
    caps = [1, 2, 7, 25, 90]
    failures = 0
    checked = 0
    for kind in ["zipf", "uniform", "loop"]:
        trace = list(make_trace(rng, kind))
        got = run_sim(trace, caps)
        for c in caps:
            for pol, ref in REFS.items():
                want = ref(trace, c)
                have = got[(pol, c)]
                checked += 1
                if want != have:
                    failures += 1
                    print(f"MISMATCH {kind} cap={c} {pol}: cpp={have} reference={want}")
            opt = got[("Belady(OPT)", c)]
            for pol in ["LRU", "FIFO", "LFU", "ARC", "W-TinyLFU"]:
                if got[(pol, c)] > opt:
                    failures += 1
                    print(f"OPT NOT DOMINANT {kind} cap={c}: {pol}={got[(pol, c)]} > OPT={opt}")
    print(f"{checked} exact reference comparisons + dominance checks; failures: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
