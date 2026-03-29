#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Instructor evaluation script:
- Loads hidden test labels from test_labels.npz
- Loads a student's prediction CSV for TEST split
- Computes MAE/MSE

Usage (in instructor_release/):
  python evaluate_predictions.py --data_dir ./instructor_release --pred_csv submission_test_pred.csv

Prediction CSV format (no header):
  graph_id,pred
"""

import argparse
from pathlib import Path
import numpy as np

def load_pred_csv(path: str) -> dict[int, float]:
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            gid_s, pred_s = line.split(",")
            gid = int(gid_s)
            out[gid] = float(pred_s)
    return out

def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))

def mse(y_true, y_pred) -> float:
    return float(np.mean((y_true - y_pred) ** 2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True, help="Path to instructor_release/ directory.")
    ap.add_argument("--pred_csv", type=str, required=True, help="Student TEST predictions csv.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    y_path = data_dir / "test_labels.npz"
    if not y_path.exists():
        raise SystemExit(f"Hidden label file not found: {y_path}")

    y_true = np.load(y_path, allow_pickle=False)["y"].astype(np.float32)

    preds = load_pred_csv(args.pred_csv)

    # We expect graph ids 0..N-1 in the TEST split, in the same order as saved.
    N = y_true.shape[0]
    y_pred = np.zeros((N,), dtype=np.float32)
    missing = 0
    for gid in range(N):
        if gid not in preds:
            missing += 1
            continue
        y_pred[gid] = float(preds[gid])

    if missing:
        raise SystemExit(f"Missing predictions for {missing} test graphs. Expected graph_id 0..{N-1}.")

    print(f"TEST MAE: {mae(y_true, y_pred):.6f}")
    print(f"TEST MSE: {mse(y_true, y_pred):.6f}")

if __name__ == "__main__":
    main()
