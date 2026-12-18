#!/usr/bin/env python3
"""Cost/quality ablation: hit rate and eviction-decision latency vs (#trees, #samples).

Uses a prefix of the boosted ensemble (`--max-trees`), so no retraining is needed.
Also records the sampled-LRU and sampled-oracle references at each sample size so the
effect of the *model* can be separated from the effect of *sampling*.
"""
import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor

BIN = "build/cachesim"


def run(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().splitlines()
    return [line.split(",") for line in out if not line.startswith("workload")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", nargs="+", default=["scan", "loop"])
    ap.add_argument("--capacity", type=int, default=5000)
    ap.add_argument("--trees", type=int, nargs="+", default=[10, 20, 40])
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--samples", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--model", default="results/model_onpolicy.txt")
    ap.add_argument("--out", default="results/ablation.csv")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()

    jobs = []
    for w in args.workloads:
        trace = f"data/{w}.seed{args.seed}.bin"
        for s in args.samples:
            jobs.append((w, "ref", 0, s, [BIN, "sim", "--trace", trace, "--name", w, "--capacity", str(args.capacity),
                                          "--policies", "slru,oracle", "--samples", str(s)]))
            for t in args.trees:
                jobs.append((w, "learned", t, s, [BIN, "sim", "--trace", trace, "--name", w, "--capacity", str(args.capacity),
                                                  "--policies", "learned", "--model", args.model, "--max-trees", str(t),
                                                  "--samples", str(s)]))
    # longest jobs first for better packing
    jobs.sort(key=lambda j: -(j[2] * j[3]))

    def go(job):
        w, kind, t, s, cmd = job
        return [(w, r[1], t, s, float(r[5]), float(r[9])) for r in run(cmd)]

    with ThreadPoolExecutor(args.jobs) as ex:
        results = [row for rows in ex.map(go, jobs) for row in rows]
    results.sort(key=lambda r: (r[0], r[3], r[2], r[1]))
    with open(args.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["workload", "policy", "trees", "samples", "hit_rate", "decision_ns"])
        wr.writerows(results)
    for r in results:
        print(*r, sep=",")


if __name__ == "__main__":
    main()
