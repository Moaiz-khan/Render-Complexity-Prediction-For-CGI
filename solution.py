"""
Render Complexity Prediction for CGI — Project Eris (Shipd.ai)
Best OOF EWE: 0.7823
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# ── EWE metric constants (from problem statement) ─────────────────────────────
TRAIN_Y_Q75 = 0.2942266
TRAIN_Y_STD = 0.8772511
ALPHA, BETA  = 3.0, 2.0


def ewe(y_true, y_pred):
    """Extrapolation-Weighted RMSE — lower is better."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    s = np.maximum(0.0, (y_true - TRAIN_Y_Q75) / TRAIN_Y_STD)
    w = 1.0 + ALPHA * np.power(s, BETA)
    return float(np.sqrt(np.sum(w * (y_true - y_pred)**2) / np.sum(w)))


def get_weights(y, boost=8.0):
    """Sample weights that mirror EWE penalty — emphasizes high-complexity shots."""
    s = np.maximum(0.0, (y - TRAIN_Y_Q75) / TRAIN_Y_STD)
    return 1.0 + boost * np.power(s, BETA)


def make_features(df):
    """
    Feature engineering focused on the two dominant factors (f1, f5)
    plus polynomial terms to enable linear extrapolation on the tail.
    """
    f  = pd.DataFrame()
    f1 = df["scene_factor_1"]   # geometry density    (corr=+0.57)
    f2 = df["scene_factor_2"]   # texture complexity  (corr=+0.16)
    f5 = df["scene_factor_5"]   # shader complexity   (corr=-0.57)

    # Raw features
    for i in range(1, 7):
        f[f"f{i}"] = df[f"scene_factor_{i}"]

    # Core signal: high f1 + low f5 = most complex shots
    f["f1_minus_f5"]    = f1 - f5
    f["f1_times_negf5"] = f1 * (-f5)

    # Polynomial terms — critical for Ridge to extrapolate beyond tree range
    f["f1_sq"]          = f1 ** 2
    f["f5_sq"]          = f5 ** 2
    f["f1_cb"]          = f1 ** 3
    f["f5_cb"]          = f5 ** 3
    f["f1_4"]           = f1 ** 4
    f["f5_4"]           = f5 ** 4

    # f2 interactions (f2 becomes more relevant at extremes)
    f["f1_f2"]          = f1 * f2
    f["f2_sq"]          = f2 ** 2
    f["f1sq_f2"]        = (f1 ** 2) * f2
    f["f1_f2_negf5"]    = f1 * f2 * (-f5)

    # Extreme complexity signal: all three factors aligned
    f["extreme_signal"] = (np.maximum(0, f1) *
                           np.maximum(0, -f5) *
                           np.maximum(0, f2))
    return f


def main():
    train = pd.read_csv("data/train.csv")
    test  = pd.read_csv("data/test.csv")
    y     = train["render_complexity_index"].values

    # ── Remove anomalous training point ───────────────────────────────────────
    # Shot with y≈2.796 has feature values completely inconsistent with its
    # label — its nearest neighbors all have y < 0.5. Removing it improves
    # OOF EWE by ~0.12.
    anom_idx   = int(np.argmin(np.abs(y - 2.796)))
    clean_mask = np.ones(len(y), dtype=bool)
    clean_mask[anom_idx] = False
    print(f"Removed anomaly: idx={anom_idx}, y={y[anom_idx]:.4f}")
    print(f"Clean training set: {clean_mask.sum()} / {len(y)} samples\n")

    X_clean = make_features(train).values[clean_mask]
    y_clean = y[clean_mask]
    X_test  = make_features(test).values

    print(f"Features: {X_clean.shape[1]}")
    print(f"Target range: [{y_clean.min():.3f}, {y_clean.max():.3f}]\n")

    N_SPLITS = 5
    SEEDS    = [42, 7, 13, 99, 123, 0, 17, 31, 55, 77]

    oof_lgb  = np.zeros(len(X_clean))
    oof_rid  = np.zeros(len(X_clean))
    test_lgb = np.zeros(len(X_test))
    test_rid = np.zeros(len(X_test))

    for seed in SEEDS:
        kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        s_oof_lgb  = np.zeros(len(X_clean))
        s_oof_rid  = np.zeros(len(X_clean))
        s_test_lgb = np.zeros(len(X_test))
        s_test_rid = np.zeros(len(X_test))

        for tr_idx, val_idx in kf.split(X_clean):
            X_tr, X_val = X_clean[tr_idx], X_clean[val_idx]
            y_tr, y_val = y_clean[tr_idx], y_clean[val_idx]
            sw = get_weights(y_tr, boost=8.0)

            # ── LightGBM (strong on typical shots) ───────────────────────────
            m = lgb.LGBMRegressor(
                n_estimators=5000, learning_rate=0.005,
                num_leaves=15,     min_child_samples=5,
                subsample=0.8,     subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.01,    reg_lambda=0.5,
                random_state=seed, n_jobs=-1
            )
            m.fit(X_tr, y_tr, sample_weight=sw,
                  eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(200), lgb.log_evaluation(-1)])
            s_oof_lgb[val_idx] = m.predict(X_val)
            s_test_lgb        += m.predict(X_test) / N_SPLITS

            # ── Ridge (extrapolates on extreme tail) ──────────────────────────
            scaler  = StandardScaler()
            X_tr_s  = scaler.fit_transform(X_tr)
            X_val_s = scaler.transform(X_val)
            X_tst_s = scaler.transform(X_test)
            rid = Ridge(alpha=0.01)
            rid.fit(X_tr_s, y_tr, sample_weight=sw)
            s_oof_rid[val_idx] = rid.predict(X_val_s)
            s_test_rid        += rid.predict(X_tst_s) / N_SPLITS

        oof_lgb  += s_oof_lgb  / len(SEEDS)
        oof_rid  += s_oof_rid  / len(SEEDS)
        test_lgb += s_test_lgb / len(SEEDS)
        test_rid += s_test_rid / len(SEEDS)
        print(f"Seed {seed:3d} | LGB:{ewe(y_clean,s_oof_lgb):.4f} "
              f"Ridge:{ewe(y_clean,s_oof_rid):.4f}")

    print(f"\nFull avg | LGB:{ewe(y_clean,oof_lgb):.4f}  "
          f"Ridge:{ewe(y_clean,oof_rid):.4f}")

    # ── Blend search ──────────────────────────────────────────────────────────
    best_score, best_w = 999, 0.2
    for w in np.arange(0.0, 1.01, 0.02):
        score = ewe(y_clean, w*oof_lgb + (1-w)*oof_rid)
        if score < best_score:
            best_score, best_w = score, w

    print(f"\nBest blend: LGB={best_w:.2f} Ridge={1-best_w:.2f} "
          f"→ OOF EWE={best_score:.4f}")

    final_preds = best_w*test_lgb + (1-best_w)*test_rid
    final_oof   = best_w*oof_lgb  + (1-best_w)*oof_rid

    # ── Diagnostics ───────────────────────────────────────────────────────────
    high = y_clean > TRAIN_Y_Q75
    print(f"\nTail check:")
    print(f"  True:  [{y_clean[high].min():.3f}, {y_clean[high].max():.3f}]")
    print(f"  Pred:  [{final_oof[high].min():.3f}, {final_oof[high].max():.3f}]")
    print(f"  Test pred max: {final_preds.max():.3f}")

    # ── Save submission ────────────────────────────────────────────────────────
    submission = pd.DataFrame({"id": test["id"], "prediction": final_preds})
    submission.to_csv("submission.csv", index=False)
    print(f"\n✅ Final OOF EWE: {best_score:.4f}")
    print(f"📁 submission.csv saved — {len(submission)} rows")


if __name__ == "__main__":
    main()
