#!/usr/bin/env python3
"""Serving parity: the C++ flat-tree evaluator must reproduce LightGBM's own
predictions on the same feature rows (up to float summation order, ~1e-9).

Self-contained: trains a small model on a slice of a generated trace.
"""
import os
import subprocess
import sys
import tempfile

import lightgbm as lgb
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
from train import FEATURES, NF, export_model  # noqa: E402

BIN = os.path.join(ROOT, "build", "cachesim")


def main():
    rng = np.random.default_rng(3)
    w = 1 / np.arange(1, 5001) ** 0.9
    keys = rng.choice(5000, 120_000, p=w / w.sum()).astype("<u8")
    with tempfile.TemporaryDirectory() as d:
        trace, rows_path, model_path, pred_path = (os.path.join(d, n) for n in ["t.bin", "r.bin", "m.txt", "p.bin"])
        keys.tofile(trace)
        subprocess.run([BIN, "dump", "--trace", trace, "--out", rows_path, "--per-access", "2"], check=True, capture_output=True)
        rows = np.fromfile(rows_path, dtype=np.float32).reshape(-1, NF + 1)
        X, y = rows[:, :NF], rows[:, NF]
        params = dict(objective="regression", num_leaves=31, learning_rate=0.1, min_data_in_leaf=50,
                      use_missing=False, verbose=-1, seed=1, num_threads=2)
        booster = lgb.train(params, lgb.Dataset(X, label=y, feature_name=FEATURES), num_boost_round=40)
        export_model(booster, model_path)
        subprocess.run([BIN, "predict", "--model", model_path, "--rows", rows_path, "--out", pred_path], check=True)
        cpp = np.fromfile(pred_path, dtype=np.float64)
        ref = booster.predict(X)
        err = np.max(np.abs(cpp - ref))
        print(f"{len(ref):,} rows, 40 trees: max |C++ - LightGBM| = {err:.3e}")
        if err > 1e-6:
            print("PARITY FAILURE")
            sys.exit(1)
        print("parity OK")


if __name__ == "__main__":
    main()
