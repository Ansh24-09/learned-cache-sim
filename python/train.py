#!/usr/bin/env python3
"""Train the residual-reuse-time model and export it for the C++ simulator.

Input : rows files produced by `cachesim dump` (float32 [8 features, label]).
Output: model.txt (flat trees, read by C++), metrics.json (offline model quality).

Protocol: train on seed-1 traces of all workloads (ONE global model), report offline
quality on seed-2 rows that the model never saw. Simulator results use seed-2 traces.
"""
import argparse
import json
import os

import lightgbm as lgb
import numpy as np
from scipy.stats import spearmanr

NF = 8
FEATURES = ["log_age", "log_gap1", "log_gap2", "log_gap3", "log_count", "edc_short", "edc_long", "overdue"]


def load_rows(paths):
    parts = [np.fromfile(p, dtype=np.float32).reshape(-1, NF + 1) for p in paths]
    return parts


def flatten_tree(tree_structure):
    """DFS-flatten a LightGBM tree into rows: (feature, threshold_or_leaf_value, left, right)."""
    nodes = []

    def rec(node):
        idx = len(nodes)
        nodes.append(None)
        if "leaf_value" in node:
            nodes[idx] = (-1, node["leaf_value"], -1, -1)
            return idx
        assert node["decision_type"] == "<=", "only numerical '<=' splits are supported"
        left = rec(node["left_child"])
        right = rec(node["right_child"])
        nodes[idx] = (node["split_feature"], node["threshold"], left, right)
        return idx

    rec(tree_structure)
    return nodes


def export_model(booster, path):
    trees = [flatten_tree(t["tree_structure"]) for t in booster.dump_model()["tree_info"]]
    with open(path, "w") as f:
        f.write(f"gbdt {NF} {len(trees)}\n")
        for nodes in trees:
            f.write(f"tree {len(nodes)}\n")
            for feat, thr, l, r in nodes:
                f.write(f"{feat} {float(thr)!r} {l} {r}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--model-out", default="results/model.txt")
    ap.add_argument("--metrics-out", default="results/train_metrics.json")
    ap.add_argument("--trees", type=int, default=60)
    ap.add_argument("--leaves", type=int, default=31)
    args = ap.parse_args()

    train = np.concatenate(load_rows(args.train))
    X, y = train[:, :NF], train[:, NF]
    print(f"training rows: {len(y):,}  label mean {y.mean():.2f} std {y.std():.2f}")

    params = dict(objective="regression", learning_rate=0.1, num_leaves=args.leaves, min_data_in_leaf=200, max_depth=8,
                  max_bin=255, use_missing=False, num_threads=2, verbose=-1, seed=1, deterministic=True)
    booster = lgb.train(params, lgb.Dataset(X, label=y, feature_name=FEATURES), num_boost_round=args.trees)

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)
    export_model(booster, args.model_out)

    metrics = {"train_rows": int(len(y)), "trees": args.trees, "leaves": args.leaves, "test": {}}
    imp = booster.feature_importance(importance_type="gain")
    metrics["feature_gain_share"] = {n: round(float(g / imp.sum()), 4) for n, g in zip(FEATURES, imp)}
    for path, rows in zip(args.test, load_rows(args.test)):
        Xt, yt = rows[:, :NF], rows[:, NF]
        pred = booster.predict(Xt)
        name = os.path.basename(path).split(".")[0]
        # Baselines for "which object is needed furthest in the future":
        #   age-only ranks by recency (LRU); the model must beat it to be worth its cost.
        rho_model = spearmanr(pred, yt).correlation
        rho_lru = spearmanr(Xt[:, 0], yt).correlation   # older (larger age) => assumed needed later
        metrics["test"][name] = {
            "rmse_log2": float(np.sqrt(np.mean((pred - yt) ** 2))),
            "rmse_const_baseline": float(yt.std()),
            "spearman_model": float(rho_model),
            "spearman_recency_only": float(rho_lru),
        }
        print(f"{name:6s} held-out: rmse {metrics['test'][name]['rmse_log2']:.3f} (const {yt.std():.3f})  "
              f"spearman model {rho_model:.3f} vs recency-only {rho_lru:.3f}")
    with open(args.metrics_out, "w") as f:
        json.dump(metrics, f, indent=2)
    print("feature gain share:", metrics["feature_gain_share"])


if __name__ == "__main__":
    main()
