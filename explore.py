"""
Data exploration and diagnostics for Project Eris.
Run this first to understand the dataset before training.
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold

train = pd.read_csv("data/train.csv")
test  = pd.read_csv("data/test.csv")
feature_cols = [f"scene_factor_{i}" for i in range(1, 7)]
y = train["render_complexity_index"].values

TRAIN_Y_Q75 = 0.2942266
TRAIN_Y_STD = 0.8772511
ALPHA, BETA = 3.0, 2.0


def ewe(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    s = np.maximum(0.0, (y_true - TRAIN_Y_Q75) / TRAIN_Y_STD)
    w = 1.0 + ALPHA * np.power(s, BETA)
    return float(np.sqrt(np.sum(w * (y_true - y_pred)**2) / np.sum(w)))


print("=" * 55)
print("DATASET BASICS")
print("=" * 55)
print(f"Train rows : {len(train)}")
print(f"Test rows  : {len(test)}")
print(f"\nTarget stats:")
print(f"  min={y.min():.3f}, max={y.max():.3f}")
print(f"  mean={y.mean():.3f}, std={y.std():.3f}")
print(f"  Q75={np.percentile(y,75):.3f}, Q90={np.percentile(y,90):.3f}")
print(f"\nHigh-complexity shots (>Q75): {(y > TRAIN_Y_Q75).sum()} / {len(y)}")

print("\n" + "=" * 55)
print("FEATURE CORRELATIONS WITH TARGET")
print("=" * 55)
for col in feature_cols:
    corr = np.corrcoef(train[col], y)[0, 1]
    print(f"  {col}: {corr:.4f}")

print("\n" + "=" * 55)
print("FEATURE RANGES: TRAIN vs TEST")
print("=" * 55)
for col in feature_cols:
    flag = ""
    if test[col].max() > train[col].max() * 1.05:
        flag = " ⚠️ test exceeds train"
    print(f"  {col}: train=[{train[col].min():.3f},{train[col].max():.3f}]  "
          f"test=[{test[col].min():.3f},{test[col].max():.3f}]{flag}")

print("\n" + "=" * 55)
print("ANOMALY INVESTIGATION")
print("=" * 55)
extreme = train[y > 2.0].copy()
extreme["y"] = y[y > 2.0]
print(extreme[feature_cols + ["y"]].sort_values("y", ascending=False).to_string())
