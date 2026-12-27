# Employee Turnover Prediction

A machine learning classification project that predicts employee turnover (`0` = retained, `1` = left) and compares **Baseline Logistic Regression**, **L1 Regularization (Lasso)**, and **L2 Regularization (Ridge)** using `scikit-learn`[cite: 1, 2].

## Overview

- **Problem Type:** Binary Classification
- **Dataset:** `employee_turnover.csv` (15 features including job satisfaction, performance rating, tenure, work-life balance, monthly income, bonus, training hours, and engineered bonus features; 270 test samples from an 80/20 split with `random_state=42`)[cite: 1, 2]
- **Models Evaluated:**
  - Baseline `LogisticRegression(max_iter=200)`[cite: 1, 2]
  - L1 / Lasso `LogisticRegression(penalty='l1', solver='liblinear', C=0.5)`[cite: 1, 2]
  - L2 / Ridge `LogisticRegression(penalty='l2', C=1, max_iter=200)`[cite: 1, 2]

## Results (Test Set, n = 270)

| Model | Accuracy | Precision (0 / 1) | Recall (0 / 1) | F1-Score (0 / 1) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline Logistic Regression | 85.93% | 0.85 / 0.87 | 0.90 / 0.82 | 0.87 / 0.84 |
| **L1 (Lasso) Logistic Regression** | **87.04%** | **0.86 / 0.88** | **0.90 / 0.83** | **0.88 / 0.86** |
| L2 (Ridge) Logistic Regression | 85.93% | 0.85 / 0.87 | 0.90 / 0.82 | 0.87 / 0.84 |

**Key takeaway:** L1 (Lasso) regularization slightly outperformed both the baseline and L2 (Ridge) models on accuracy (87.04% vs. 85.93%), shrinking less informative interaction/polynomial terms toward zero[cite: 1, 2].

## Project Structure

```text
employee-turnover-prediction/
├── data/
│   └── employee_turnover.csv
├── notebooks/
│   └── employee_turnover_regularization.ipynb
├── requirements.txt
└── README.md
```

## Getting Started

1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/employee-turnover-prediction.git
   cd employee-turnover-prediction
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch Jupyter Notebook or JupyterLab and run the notebook cells in order[cite: 1, 2].

## Notes

- In newer `scikit-learn` versions (1.8+), `penalty` in `LogisticRegression` emits a deprecation warning in favor of `l1_ratio`; pinning `scikit-learn` or updating the estimator calls keeps logs clean[cite: 2].
- You currently have two notebook variants (`` and ``) with nearly identical modeling workflows—consider keeping one polished primary notebook (or consolidating the extra `classification_report` printout) before pushing[cite: 1, 2].
