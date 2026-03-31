# Algorithmic Fairness Analysis: Who Bears the Cost of COMPAS Errors?

An analysis of racial and demographic disparities in the COMPAS recidivism prediction algorithm, moving beyond documenting *that* bias exists to investigating *what predicts* who is harmed by algorithmic errors.

## Motivation

In 2016, ProPublica's investigation revealed that COMPAS — a widely used criminal risk assessment tool — produced higher false positive rates for Black defendants than white defendants. Their analysis documented the disparity through descriptive statistics.

This project extends that work by asking a different question: **what features predict who gets misclassified?** Using regression modeling, generalized additive models, and gradient boosting with SHAP interpretability, we identify which demographic and criminal history factors drive error disparities and how those factors interact across racial groups.

## Key Findings

**COMPAS is wrong 37% of the time** — more than 1 in 3 predictions are errors.

The errors are not random. Four patterns emerged consistently across models:

| Finding | Evidence |
|---------|----------|
| **Age affects Black defendants differently** | The age × race interaction is the strongest predictor in linear models (coef = +0.44). Older Black defendants face higher misclassification rates — a disparity ProPublica's original analysis did not surface. |
| **Criminal history "helps" COMPAS for Black defendants** | Black defendants *without* prior records are more likely to be misclassified. COMPAS is more accurate when it has criminal history data to rely on (coef = -0.26). |
| **Error types differ by race** | Separating false positives from false negatives (AUC 0.80 and 0.81 respectively) reveals that Black defendants disproportionately receive false positives (wrongly labeled dangerous at 24.4%), while white defendants receive more false negatives (wrongly labeled safe at 17.7%). |
| **Non-linear effects matter** | The GAM (AUC = 0.62) and XGBoost (AUC = 0.70) models substantially outperform linear models (AUC = 0.57), confirming that the relationship between predictors and errors is non-linear — something quadratic terms alone cannot capture. |

<p align="center">
  <img src="figures/error_rates_by_race.png" width="600" alt="COMPAS error rates by race showing African-Americans have the highest false positive rate">
</p>

## Methods

### Regression Analysis
- **Logistic Regression** — baseline with 17 features including interaction terms (age × race, priors × race)
- **LASSO (L1)** — feature selection with 10-fold cross-validated lambda
- **Ridge (L2)** — coefficient shrinkage with cross-validated regularization

All three produced nearly identical coefficients, confirming findings are robust to regularization.

### Generalized Additive Model (GAM)
Smooth spline functions replace the crude quadratic terms used in the original analysis, revealing the true non-linear shape of how age, criminal history, and COMPAS scores relate to prediction errors.

<p align="center">
  <img src="figures/gam_partial_dependence.png" width="700" alt="GAM partial dependence plots showing non-linear effects of age, priors, and decile score">
</p>

### Gradient Boosting (XGBoost) + SHAP
Tree-based model capturing non-linear effects and interactions automatically. SHAP values provide individual-level explanations of which features drive each prediction.

### Separate False Positive / False Negative Models
Because false positives harm *individuals* (wrongly detained) and false negatives harm *society* (dangerous person released), modeling them separately reveals divergent predictors — explaining why `is_caucasian` had a counterintuitive positive coefficient in the combined model.

<p align="center">
  <img src="figures/fp_vs_fn_coefficients.png" width="600" alt="Coefficients diverge dramatically between false positive and false negative models">
</p>

### Model Comparison

| Model | Accuracy | AUC-ROC |
|-------|----------|---------|
| Logistic Regression | 0.632 | 0.570 |
| LASSO (CV) | 0.630 | 0.569 |
| Ridge (CV) | 0.628 | 0.570 |
| GAM | 0.629 | 0.618 |
| **XGBoost** | **0.670** | **0.702** |

## Data

ProPublica's COMPAS dataset from Broward County, Florida (2013-2014):
- **n = 17,479** after cleaning (removed unknown outcomes and invalid scores)
- **Outcome:** `is_recid` — whether the defendant was rearrested within two years
- **Prediction:** `decile_score >= 5` — COMPAS's high-risk classification

Source: [ProPublica COMPAS Analysis (2016)](https://github.com/propublica/compas-analysis)

## Repository Structure

```
├── data/                  # COMPAS dataset files
├── notebooks/
│   └── analysis.ipynb     # Full analysis notebook (runs end-to-end)
├── figures/               # All generated plots
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/apichardo1997/compas-fairness-analysis.git
cd compas-fairness-analysis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/analysis.ipynb
```

## Context

This project was originally completed as the final project for the Statistical Inference course at the Barcelona School of Economics (MSc in Data Science, 2025), in collaboration with Karthik Selvan. It has since been extended with GAM analysis, separate FP/FN modeling, and XGBoost with SHAP interpretability.

## License

This project uses publicly available data from ProPublica's COMPAS analysis. The analysis and code are provided for educational and research purposes.
