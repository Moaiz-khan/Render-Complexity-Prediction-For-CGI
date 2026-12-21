# 🎬 Project Eris — Render Complexity Prediction for CGI

> **Platform:** [Shipd.ai / Datacurve](https://shipd.ai/quests/eris/)  
> **Challenge:** Render Complexity Prediction For CGI  
> **Metric:** Extrapolation-Weighted RMSE (EWE) — lower is better  
> **Best OOF EWE:** 0.7823  

---

## 📋 Problem Overview

VFX studios must schedule thousands of CGI shots across limited rendering hardware. This challenge predicts a continuous `render_complexity_index` for CGI shots using 6 anonymized scene factors (geometry, textures, lighting, animation, shaders, post-processing).

**The catch:** The metric (EWE) heavily penalizes mistakes on the most complex shots — so a model that's merely "good on average" won't win.

---

## 🔍 Key Findings

| Finding | Impact |
|---|---|
| `scene_factor_1` and `scene_factor_5` dominate (±0.57 correlation) | Core signal = `f1 - f5` |
| Tree models cap predictions at ~2.0, truth goes to 3.8 | Ridge regression extrapolates better on the tail |
| One anomalous training shot (y=2.796) had completely atypical features | Excluding it dropped EWE from 0.904 → 0.782 |
| EWE heavily weights the 25% high-complexity shots | Sample weights mirror EWE penalty during training |

---

## 🏗️ Solution Architecture

```
Raw Features (6)
      │
      ▼
Feature Engineering (19 features)
  - Polynomial terms: f1², f1³, f1⁴, f5², f5³, f5⁴
  - Interactions: f1×f2, f1²×f2, f1×f2×(-f5)
  - Extreme signal: max(0,f1) × max(0,-f5) × max(0,f2)
      │
      ▼
 ┌────────────┐    ┌─────────────────────┐
 │ LightGBM   │    │ Ridge Regression    │
 │ num_leaves=15   │ alpha=0.01          │
 │ lr=0.005   │    │ + StandardScaler    │
 │ weighted   │    │ + EWE sample weights│
 └────────────┘    └─────────────────────┘
      │                     │
      └──────── Blend ───────┘
          LGB=0.20, Ridge=0.80
                 │
                 ▼
          Final Prediction
```

**Why blend LGB + Ridge?**
- LightGBM is accurate on typical shots but **cannot extrapolate** beyond training range
- Ridge with polynomial features **freely extrapolates** to the extreme tail
- Optimal blend: 20% LGB + 80% Ridge

---

## 📁 Repository Structure

```
project-eris/
├── data/                    # Place downloaded data files here
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── solution.py              # Final solution (best score)
├── explore.py               # Data exploration & diagnostics
├── requirements.txt         # Python dependencies
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

```bash
# 1. Clone the repo
git clone https://github.com/Moaiz-khan/Render-Complexity-Prediction-For-CGI.git
cd Render-Complexity-Prediction-For-CGI

# 2. Create virtual environment
python -m venv eris-env
source eris-env/bin/activate      # Mac/Linux
eris-env\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add data files to data/ folder (download from platform)

# 5. Run solution
python solution.py
```

---

## 📊 Score Progression

| Iteration | Approach | OOF EWE |
|---|---|---|
| Baseline | LightGBM, 6 raw features | 1.008 |
| + Linear model | LGB + HuberRegressor blend | 0.922 |
| + Feature engineering | Polynomial + interaction features | 0.904 |
| + **Anomaly removal** | Excluded mislabeled training point | **0.782** |

---

## 💡 Lessons Learned

1. **Understand your metric first.** EWE penalizes tail errors quadratically — standard RMSE optimization is the wrong target.
2. **Tree models can't extrapolate.** For regression tasks with extreme outliers, linear models with polynomial features outperform trees on the tail.
3. **One bad data point can cost you 0.12 EWE.** Always investigate anomalies — the y=2.796 shot had feature values completely inconsistent with its label.
4. **Sample weights are not just a trick.** Mirroring the evaluation metric's weights during training directly improves test performance.

---

## 🛠️ Requirements

- Python 3.8+
- lightgbm
- scikit-learn
- pandas
- numpy

