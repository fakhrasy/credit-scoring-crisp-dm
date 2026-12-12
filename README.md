# Credit Scoring with CRISP-DM

[![CI](https://github.com/fakhrasy/credit-scoring-crisp-dm/actions/workflows/ci.yml/badge.svg)](https://github.com/fakhrasy/credit-scoring-crisp-dm/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat-square&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?style=flat-square&logo=jupyter&logoColor=white)
![Colab](https://img.shields.io/badge/Google-Colab-yellow?style=flat-square&logo=googlecolab&logoColor=white)


![Credit scoring preview — CRISP-DM, ROC-AUC 0.7951](docs/preview.svg)

A complete CRISP-DM credit-scoring pipeline: business understanding, data understanding, preparation, modeling, evaluation, and a deployment prototype, built for a Financial Technology midterm project. The notebook is leakage-safe, cost-aware, and honest about its limits.

## Dataset

- **Statlog (German Credit Data)**, Hofmann (1994), UCI Machine Learning Repository, DOI [10.24432/C5NC77](https://doi.org/10.24432/C5NC77), CC BY 4.0.
- 1,000 observations, 20 predictors, target 700 good / 300 bad, no missing values or duplicates.
- Stratified 80:20 split (seed 42): 800 development, 200 locked test.
- Age, personal status/sex, and foreign worker are excluded before modeling (17 features remain: 6 numeric, 11 categorical). Exclusion alone does not guarantee fairness, and the notebook says so.

## Method

- Preprocessing (median/mode imputation, scaling, one-hot encoding) is fitted only inside training folds through scikit-learn Pipelines, so no leakage.
- Four models with configurations fixed before touching the test set, no hyperparameter search: Dummy baseline, Logistic Regression, Random Forest (300 trees), Gradient Boosting.
- Model selection by mean 5-fold stratified ROC-AUC on development data.
- Decision threshold tuned on out-of-fold predictions with an asymmetric cost function, **cost = 5 x FN + FP**, because approving a bad credit costs more than rejecting a good one. Optimal threshold: **0.24**.
- Evaluation on the locked test set with ROC-AUC, average precision, Brier score, confusion matrix, cost, a 2,000-sample bootstrap confidence interval, permutation importance, and an age-group audit.

## Results (locked test set, 200 rows)

| Model | ROC-AUC | Avg. Precision | Brier |
|-------|---------|----------------|-------|
| Logistic Regression | 0.7994 | 0.6454 | 0.1568 |
| **Random Forest (selected)** | 0.7951 | **0.6526** | 0.1640 |
| Gradient Boosting | 0.7727 | 0.5829 | 0.1692 |
| Dummy | 0.5000 | 0.3000 | 0.2100 |

Random Forest won cross-validation (ROC-AUC 0.7905 +/- 0.0517). At the cost-tuned threshold 0.24 it catches 85% of bad credits (recall 0.85) at total cost 118, versus cost 189 at the default 0.50 threshold. ROC-AUC 95% bootstrap CI: [0.725, 0.864]. Strongest feature: checking account status.

## Deployment Prototype

The notebook saves a joblib bundle (pipeline + threshold + schema + training ranges), exposes a JSON scoring form with input validation, and maps probability to a 300-850 demo score. This is an academic benchmark, not a validated probability of default for Indonesian P2P lending.

## How to Run

1. Open `credit-scoring-crisp-dm.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Choose **Runtime > Run all** (CPU is enough). The dataset downloads automatically from UCI.

## Highlights

- Leakage-safe preprocessing: everything fitted inside training folds via Pipelines
- Cost-sensitive threshold (5 x FN + FP) tuned on out-of-fold predictions, not the test set
- Locked 200-row test set touched once, with bootstrap confidence interval
- Fairness-aware feature exclusion plus an age-group audit, limits stated honestly
- CI validates the notebook JSON and parses every code cell on each push

## Repository Structure

```
credit-scoring-crisp-dm.ipynb   Full CRISP-DM pipeline notebook (Colab-ready)
.github/workflows/ci.yml        Notebook validation CI
LICENSE                         MIT (dataset CC BY 4.0)
```

## Roadmap

- [ ] Probability calibration (Platt/isotonic) before the demo score mapping
- [ ] SHAP explanations per applicant next to permutation importance
- [ ] Small FastAPI wrapper around the joblib scoring bundle

## Credits

Financial Technology midterm (UTS) group project at **Cyber University** (Universitas Siber Indonesia): **Fakhri Rasyid**, **Muhammad Nabil Nurfadillah**, **Dimas Abimoza**, and **Widhy Fadhil Aldino**.

## License

MIT for the notebook code. Dataset under CC BY 4.0 (Hofmann, 1994).
