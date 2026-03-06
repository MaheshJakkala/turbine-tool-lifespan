# ⚙️ Turbine Blade Tool Lifespan Prediction — Industrial ML Study

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2-yellow)](https://catboost.ai/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org/)
[![Domain](https://img.shields.io/badge/Domain-Aerospace%20Manufacturing-blueviolet)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Complete-brightgreen)]()

> **End-to-end industrial ML project** — predicting the operational lifespan of aerospace turbine blade components from manufacturing parameters and alloy composition. Two complete pipelines: a **regression model** achieving **R² = 0.984** and a **binary classifier** reaching **94.5% accuracy**, both with systematic hyperparameter tuning.

---

## 📌 Table of Contents

- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Data Exploration](#-data-exploration)
- [Part 1 — Regression Pipeline](#-part-1--regression-pipeline)
- [Part 2 — Classification Pipeline](#-part-2--classification-pipeline)
- [Results Summary](#-results-summary)
- [Tech Stack](#-tech-stack)
- [Setup & Usage](#-setup--usage)
- [Key Learnings](#-key-learnings)

---

## 🎯 Problem Statement

In aerospace manufacturing, turbine blade lifespan directly impacts maintenance schedules, safety margins, and operational costs. A blade predicted to fail early can ground an aircraft; one that lasts longer than expected offers cost savings.

This project answers two questions from the same manufacturing dataset:

1. **Regression:** Given manufacturing parameters and alloy composition, what is the exact predicted lifespan (in operating hours)?
2. **Classification:** Will this component last more than 1,500 hours — the critical maintenance threshold?

**Business impact:** Predictive lifespan modelling enables condition-based maintenance, reduces unplanned downtime, and supports quality control at the manufacturing stage.

---

## 📊 Dataset

| Property | Details |
|---|---|
| File | `COMP1801_Coursework_Dataset.csv` |
| Records | 1,000 turbine blade components |
| Features | 15 input features + 1 target |
| Target (Regression) | `Lifespan` — continuous (operating hours) |
| Target (Classification) | Binary — `0` if Lifespan ≤ 1500, `1` if Lifespan > 1500 |
| Missing values | None (clean dataset) |
| Class split | 495 below threshold / 505 above threshold (~balanced) |

### Feature Descriptions

| Feature | Type | Description |
|---|---|---|
| `partType` | Categorical | Component type: Blade / Nozzle / Block |
| `microstructure` | Categorical | Crystal structure: equiGrain / singleGrain / colGrain |
| `seedLocation` | Categorical | Position of grain seed during casting |
| `castType` | Categorical | Casting method used |
| `coolingRate` | Integer | Rate of post-forge cooling |
| `quenchTime` | Float | Duration of quench process (mins) |
| `forgeTime` | Float | Duration of forging (mins) |
| `HeatTreatTime` | Float | Heat treatment duration (hours) |
| `Nickel%` | Float | Nickel composition percentage |
| `Iron%` | Float | Iron composition percentage |
| `Cobalt%` | Float | Cobalt composition percentage |
| `Chromium%` | Float | Chromium composition percentage |
| `smallDefects` | Integer | Count of small surface defects |
| `largeDefects` | Integer | Count of large surface defects |
| `sliverDefects` | Integer | Count of sliver-type defects |

---

## 🗂 Project Structure

```
turbine-tool-lifespan/
│
├── 📓 notebooks/
│   └── turbine_tool_lifespan.ipynb     # Full analysis notebook (run top-to-bottom)
│
├── 🐍 src/
│   ├── preprocessing.py                # Feature encoding, scaling, train/test split
│   ├── regression.py                   # RF & GB regression pipelines + GridSearchCV
│   ├── classification.py               # SVC & CatBoost classification pipelines
│   └── utils.py                        # Metrics reporting, visualisation helpers
│
├── 📁 data/
│   └── README.md                       # Dataset description and placement guide
│
├── 📈 results/
│   ├── regression_results.csv          # MSE / R² across all regression stages
│   ├── classification_results.csv      # Accuracy across all classification stages
│   └── plots/                          # EDA and model plots
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔍 Data Exploration

### Categorical Feature Distributions

Understanding the manufacturing profile of the 1,000 components:

**Part Type Distribution:**

![Part Type Distribution](results/plots/parttype_distribution.png)

**Microstructure Distribution:**

![Microstructure Distribution](results/plots/microstructure_distribution.png)

**Seed Location Distribution:**

![Seed Location Distribution](results/plots/seedlocation_distribution.png)

**Cast Type Distribution:**

![Cast Type Distribution](results/plots/casttype_distribution.png)

Key insight: All four categorical features are well-distributed across their classes — no severe imbalance that would bias label encoding.

---

## 📉 Part 1 — Regression Pipeline

**Goal:** Predict the exact continuous lifespan value for each component.

### Pipeline Steps

1. **Label Encoding** — Encode 4 categorical columns (`partType`, `microstructure`, `seedLocation`, `castType`)
2. **Train/Test Split** — 80/20, `random_state=42`
3. **Baseline models** — Random Forest and Gradient Boosting before any scaling
4. **MinMaxScaler** — Scale both features and target (required for stable GB convergence)
5. **GridSearchCV** — Exhaustive hyperparameter search with 5-fold CV

### Regression Models Compared

| Stage | Model | MSE | R² |
|---|---|---|---|
| Before Scaling | Random Forest | 8035.21 | 0.922 |
| Before Scaling | Gradient Boosting | 3656.28 | 0.965 |
| After Scaling | Random Forest | 0.002665 | 0.924 |
| After Scaling | Gradient Boosting | 0.001239 | 0.965 |
| **Hyperparameter Tuning** | **Random Forest** | 0.002794 | 0.921 |
| **Hyperparameter Tuning** | **Gradient Boosting** | **0.000558** | **0.984** |

### GridSearchCV — Parameter Grids

**Random Forest** (81 combinations, 5-fold CV = 405 fits):
```python
param_grid_rf = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}
```

**Gradient Boosting** (243 combinations, 5-fold CV = 1215 fits):
```python
param_grid_gb = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.1, 0.2],
    'max_depth': [3, 5, 7],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}
```

**Best result — Gradient Boosting after tuning: R² = 0.984**

This means the tuned Gradient Boosting model explains **98.4%** of the variance in turbine blade lifespan from manufacturing parameters alone — a strong result for an industrial regression task.

---

## 🔬 Part 2 — Classification Pipeline

**Goal:** Predict whether a component will survive beyond the 1,500-hour maintenance threshold.

### Determining the Threshold with Clustering

Before training classifiers, **Agglomerative Clustering** was used to validate that 1,500 hours is a meaningful natural split — rather than an arbitrary cut-off.

![Silhouette Score vs k](results/plots/silhouette_score_vs_k.png)

The silhouette score analysis over k = 2 to 10 confirmed **k = 2 is the optimal number of natural clusters** in the Lifespan distribution, validating the binary classification approach.

### Binary Class Distribution

![Binary Class Distribution](results/plots/binary_class_distribution.png)

The resulting classes are nearly balanced — 495 below threshold (Class 0) and 505 above (Class 1) — ideal for classification without SMOTE or resampling.

### Classification Models Compared

| Model | Stage | Accuracy |
|---|---|---|
| SVC | Before Tuning | 65.5% |
| SVC | After GridSearchCV (48 combos, 5-fold) | **82.0%** |
| CatBoost | Before Tuning | 93.0% |
| **CatBoost** | **After GridSearchCV (54 combos, 3-fold)** | **94.5%** |

### SVC — Tuning Grid (48 combinations)
```python
hyper_params = {
    'C': [0.1, 1, 10, 100],
    'gamma': [1, 0.1, 0.01, 0.001],
    'kernel': ['rbf', 'poly', 'sigmoid']
}
```

Best SVC config: `C=0.1, kernel='poly', gamma=1` → 82.0% accuracy

### CatBoost — Best Parameters
```
depth: 4 | iterations: 200 | l2_leaf_reg: 3 | learning_rate: 0.1
```

### CatBoost Best Model — Classification Report
```
              precision    recall  f1-score   support

     Below (0)    0.93      0.96      0.94        91
     Above (1)    0.96      0.94      0.95       109

      accuracy                         0.945      200
     macro avg    0.94      0.95       0.94       200
  weighted avg    0.95      0.94       0.95       200
```

**CatBoost after tuning achieves 94.5% accuracy** — meaning the classifier correctly identifies whether a blade will survive the maintenance threshold in 189 out of 200 test cases.

---

## 🏆 Results Summary

### Regression

| Metric | Best Model | Value |
|---|---|---|
| R² Score | Gradient Boosting (tuned) | **0.984** |
| MSE (scaled) | Gradient Boosting (tuned) | **0.000558** |

### Classification

| Metric | Best Model | Value |
|---|---|---|
| Accuracy | CatBoost (tuned) | **94.5%** |
| Macro F1 | CatBoost (tuned) | **0.94** |
| Precision (Class 1) | CatBoost (tuned) | **0.96** |

---

## 🛠 Tech Stack

| Library | Purpose |
|---|---|
| `pandas`, `numpy` | Data loading and manipulation |
| `matplotlib`, `seaborn` | Visualisation |
| `scikit-learn` | RandomForest, GradientBoosting, SVC, GridSearchCV, MinMaxScaler, AgglomerativeClustering |
| `catboost` | CatBoost classifier with GPU support |

---

## ⚙️ Setup & Usage

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/turbine-tool-lifespan.git
cd turbine-tool-lifespan
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add the dataset
Place `COMP1801_Coursework_Dataset.csv` in the `data/` directory.  
See [`data/README.md`](data/README.md) for details.

### 4. Run the notebook
```bash
jupyter notebook notebooks/turbine_tool_lifespan.ipynb
```

---

## 💡 Key Learnings

- **Agglomerative Clustering to validate a threshold** is a rigorous, data-driven way to justify a classification split — it shows the 1,500-hour boundary isn't arbitrary, it's where the data naturally separates
- **Scaling the target variable** (Y) alongside features is important for Gradient Boosting convergence — skipping this caused inflated raw MSE values that made cross-model comparison misleading
- **CatBoost dramatically outperforms SVC** on this dataset (94.5% vs 82%) with far less preprocessing — a strong case for gradient boosting on tabular manufacturing data
- **GridSearchCV on 1215 Gradient Boosting combinations** (243 params × 5-fold CV) is computationally expensive but showed that `learning_rate=0.1`, `max_depth=5`, `n_estimators=200` with small leaf constraints was the sweet spot
- **R² = 0.984 from manufacturing features alone** suggests that turbine blade lifespan is highly deterministic from the production process — this has implications for quality control at the manufacturing stage, not just post-production testing

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙋 Author

**Mahesh Jakkala**
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/mahesh-jakkala-6632b330b/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/MaheshJakkala)

> *Open to internship opportunities in Data Science, Machine Learning, and AI Engineering.*
