#!/usr/bin/env python3
"""Turn results/results.csv + results/ablation.csv into figures and a markdown summary.

Every number in summary.md is computed from the CSVs -- nothing is typed by hand.
Design: one accent hue (blue) for the learned policy, neutral grays for baselines,
hatched/light bars for non-implementable references. Static PNG, light surface.
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
WORKLOADS = ["zipf", "scan", "shift", "loop", "life"]
TITLES = {"zipf": "zipf (static popularity)", "scan": "scan (one-time scans)", "shift": "shift (drifting hot set)",
          "loop": "loop (cyclic reuse)", "life": "life (unseen in training)"}
OUT = "results"


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def family(name):
    return name.split("(")[0] if name.startswith(("Sampled", "Learned")) else name


def zipf_ceiling(universe, alpha, cap, share=1.0):
    w = 1 / np.arange(1, universe + 1) ** alpha
    return share * w[:cap].sum() / w.sum()


# Analytic "perfect popularity knowledge, no foresight" ceilings (only where traffic is i.i.d.)
CEILING = {"zipf": lambda c: zipf_ceiling(100_000, 0.9, c), "scan": lambda c: zipf_ceiling(50_000, 0.9, c, 0.6)}


def main():
    res = read(f"{OUT}/results.csv")
    cap_all = sorted({int(r["capacity"]) for r in res})
    mid = cap_all[len(cap_all) // 2]
    hit = {(r["workload"], int(r["capacity"]), family(r["policy"])): float(r["hit_rate"]) for r in res}
    v1_path = f"{OUT}/results_offpolicy.csv"
    v1 = {(r["workload"], int(r["capacity"])): float(r["hit_rate"]) for r in read(v1_path)} if os.path.exists(v1_path) else {}

    # ---- figure 1: hit rate per policy, one panel per workload, middle capacity
    order = [("LRU", GRAY, ""), ("FIFO", GRAY, ""), ("LFU", GRAY, ""), ("ARC", GRAY, ""), ("W-TinyLFU", GRAY, ""),
             ("Sampled-LRU", GRAY, ""), ("Learned-GBDT", BLUE, ""),
             ("Sampled-Oracle", "#ffffff", "////"), ("Belady(OPT)", "#ffffff", "////")]
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.6), sharex=False)
    for ax, w in zip(axes, WORKLOADS):
        vals = [hit[(w, mid, n)] for n, _, _ in order]
        y = np.arange(len(order))[::-1]
        for yi, v, (n, c, h) in zip(y, vals, order):
            ax.barh(yi, v, color=c, edgecolor=(INK if h else c), hatch=h, linewidth=0.8 if h else 0, height=0.62)
            ax.text(v + 0.006, yi, f"{v:.3f}", va="center", fontsize=8.5, color=INK, zorder=5,
                    fontweight="bold" if n == "Learned-GBDT" else "normal",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
        if w in CEILING:
            ceil = CEILING[w](mid)
            ax.axvline(ceil, color=ORANGE, lw=1.4, ls="--", zorder=1)
            ax.text(ceil, len(order) - 0.35, " no-foresight\n ceiling", color=ORANGE, fontsize=7.5, va="bottom")
        ax.set_yticks(y)
        ax.set_yticklabels([n if n != "Learned-GBDT" else "Learned (GBDT)" for n, _, _ in order] if w == WORKLOADS[0] else [],
                           fontsize=9, color=INK)
        ax.set_xlim(0, max(vals) * 1.22)
        ax.set_title(TITLES[w], fontsize=10.5, color=INK, loc="left")
        ax.tick_params(axis="x", labelsize=8, colors=MUTED, length=0)
        ax.tick_params(axis="y", length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.xaxis.grid(True, color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    fig.suptitle(f"Cache hit rate at capacity {mid:,} objects (1M-access traces, never-tuned seed; hatched = needs the future, not implementable)",
                 fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{OUT}/hit_rates.png", dpi=160, facecolor="white")
    plt.close(fig)

    # ---- figure 2: cost/quality ablation (trees x samples)
    ab_path = f"{OUT}/ablation.csv"
    if os.path.exists(ab_path):
        ab = read(ab_path)
        wls = sorted({r["workload"] for r in ab})
        fig, axes = plt.subplots(1, len(wls), figsize=(6.4 * len(wls), 4.4))
        axes = np.atleast_1d(axes)
        cols = {8: BLUE, 16: ORANGE, 32: AQUA}
        for ax, w in zip(axes, wls):
            for s, c in cols.items():
                pts = sorted((int(r["trees"]), float(r["hit_rate"]), float(r["decision_ns"]) / 1000) for r in ab
                             if r["workload"] == w and r["policy"].startswith("Learned") and int(r["samples"]) == s)
                if not pts:
                    continue
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5)
                ax.text(pts[-1][0] + 1.2, pts[-1][1], f"{s} samples\n{pts[-1][2]:.0f} µs/evict", color=INK, fontsize=8.5, va="center")
            base = hit.get((w, 5000, "W-TinyLFU"))
            if base:
                ax.axhline(base, color=GRAY, lw=1.2, ls="--")
                ax.text(10, base, "W-TinyLFU ", color=MUTED, fontsize=8.5, va="bottom")
            ax.set_xlim(5, 55)
            ax.set_title(f"{w}, capacity 5,000", fontsize=10.5, color=INK, loc="left")
            ax.set_xlabel("trees used at eviction time", fontsize=9, color=MUTED)
            ax.set_ylabel("hit rate", fontsize=9, color=MUTED)
            ax.tick_params(labelsize=8, colors=MUTED, length=0)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(GRID)
            ax.yaxis.grid(True, color=GRID, lw=0.7)
            ax.set_axisbelow(True)
        fig.suptitle("Learned policy: hit rate vs model size and sample size (decision latency measured with 2 jobs sharing 2 cores)",
                     fontsize=11, color=INK, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(f"{OUT}/tradeoff.png", dpi=160, facecolor="white")
        plt.close(fig)

    # ---- summary.md
    lines = ["# Results summary", "",
             "Hit rate on seed-3 traces (1M accesses each; seed 3 was never used for any tuning decision). `life` is a workload type the model never saw in training.",
             "'gap closed' = (policy - LRU) / (Belady - LRU): the share of the achievable improvement over LRU that the policy captures.", ""]
    lines += ["| workload | capacity | LRU | ARC | W-TinyLFU | Learned v1 (off-policy) | **Learned v2 (on-policy)** | Belady | no-foresight ceiling | gap closed: W-TinyLFU | gap closed: **Learned** | Learned - best baseline |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    wins = tot = 0
    for w in WORKLOADS:
        for c in cap_all:
            g = lambda n: hit[(w, c, n)]
            lru, opt = g("LRU"), g("Belady(OPT)")
            gc = lambda x: (x - lru) / (opt - lru) * 100 if opt > lru else float("nan")
            best = max(g(n) for n in ("LRU", "FIFO", "LFU", "ARC", "W-TinyLFU"))
            d = g("Learned-GBDT") - best
            wins += d > 0
            tot += 1
            ceil = f"{CEILING[w](c):.3f}" if w in CEILING else "n/a"
            lines.append(f"| {w} | {c:,} | {lru:.3f} | {g('ARC'):.3f} | {g('W-TinyLFU'):.3f} | {v1.get((w, c), float('nan')):.3f} | **{g('Learned-GBDT'):.3f}** | {opt:.3f} | {ceil} | "
                         f"{gc(g('W-TinyLFU')):.0f}% | **{gc(g('Learned-GBDT')):.0f}%** | {d * 100:+.2f} pp |")
    lines += ["", f"Learned beats the best of {{LRU, FIFO, LFU, ARC, W-TinyLFU}} in **{wins} of {tot}** workload/capacity cells.", ""]

    lat = [(r["workload"], int(r["capacity"]), float(r["decision_ns"]), float(r["mops"])) for r in res if r["policy"].startswith("Learned")]
    lines += ["## Cost", "", "| workload | capacity | model decision latency per eviction | simulated throughput (M accesses/s) |", "|---|---|---|---|"]
    for w, c, ns, m in lat:
        lines.append(f"| {w} | {c:,} | {ns / 1000:.1f} µs | {m:.3f} |")
    base = [float(r["mops"]) for r in res if r["policy"] == "LRU"]
    lines += ["", f"For scale: LRU simulates at ~{np.median(base):.0f} M accesses/s on the same machine. Decision latency is wall-clock "
                  "on a shared 2-vCPU cloud VM and should be re-measured on your hardware."]
    open(f"{OUT}/summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
