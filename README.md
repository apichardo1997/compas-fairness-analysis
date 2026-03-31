# Algorithmic Fairness Analysis: Who Bears the Cost of COMPAS Errors?

Most analyses of the COMPAS recidivism algorithm stop at showing *that* racial bias exists. This project goes further and asks *what predicts* who gets misclassified, and whether those patterns differ across racial groups.

## Motivation

ProPublica's 2016 investigation showed that COMPAS, the criminal risk assessment tool used across the US, produces higher false positive rates for Black defendants than white defendants. That work was largely descriptive.

I wanted to dig into the *why*. Instead of just documenting the disparity, I built predictive models to figure out which demographic and criminal history features actually drive these errors, and how they interact with race. The analysis uses logistic regression, GAMs, and XGBoost with SHAP to get at those patterns from different angles.

## Key Findings

**COMPAS is wrong 37% of the time.** More than 1 in 3 predictions are errors, and those errors are not random.

Four patterns came up consistently across models:

| Finding | What the data shows |
|---------|----------|
| **Age affects Black defendants differently** | The age x race interaction is the strongest predictor in the linear models (coef = +0.44). Older Black defendants face higher misclassification rates, something ProPublica's original analysis didn't pick up. |
| **Criminal history "helps" COMPAS for Black defendants** | Black defendants *without* prior records are more likely to be misclassified. COMPAS seems more accurate when it has criminal history data to work with (coef = -0.26). |
| **Error types split along racial lines** | Separating false positives from false negatives (AUC 0.80 and 0.81) shows that Black defendants disproportionately get false positives (wrongly labeled dangerous, 24.4%), while white defendants get more false negatives (wrongly labeled safe, 17.7%). |
| **Non-linear effects matter** | The GAM (AUC = 0.62) and XGBoost (AUC = 0.70) substantially outperform linear models (AUC = 0.57). The relationship between predictors and errors is non-linear in ways that quadratic terms alone can't capture. |

<p align="center">
  <img src="figures/error_rates_by_race.png" width="600" alt="COMPAS error rates by race showing African-Americans have the highest false positive rate">
</p>

## Methods

### Regression Analysis
- **Logistic Regression** as a baseline with 17 features including interaction terms (age x race, priors x race)
- **LASSO (L1)** for feature selection with 10-fold cross-validated lambda
- **Ridge (L2)** for coefficient shrinkage with cross-validated regularization

All three produced nearly identical coefficients, which is reassuring: the findings are robust to regularization choice.

### Generalized Additive Model (GAM)
Instead of the crude quadratic terms from the original analysis, the GAM fits smooth spline functions for each continuous predictor. This lets the data show us the actual shape of how age, criminal history, and COMPAS scores relate to prediction errors.

<p align="center">
  <img src="figures/gam_partial_dependence.png" width="700" alt="GAM partial dependence plots showing non-linear effects of age, priors, and decile score">
</p>

### Gradient Boosting (XGBoost) + SHAP
A tree-based model that captures non-linear effects and interactions automatically. SHAP values give individual-level explanations of which features drive each prediction.

### Separate False Positive / False Negative Models
False positives and false negatives are fundamentally different kinds of harm: a false positive means someone is wrongly detained, while a false negative means a dangerous person is released. Modeling them separately reveals divergent predictors and explains why `is_caucasian` had a counterintuitive positive coefficient in the combined model.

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
- **Outcome:** `is_recid`, whether the defendant was rearrested within two years
- **Prediction:** `decile_score >= 5`, COMPAS's high-risk classification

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

This started as the final project for the Statistical Inference course at the Barcelona School of Economics (MSc in Data Science, 2025), done in collaboration with Karthik Selvan. I've since extended it with GAM analysis, separate FP/FN modeling, and XGBoost with SHAP interpretability.

## License

This project uses publicly available data from ProPublica's COMPAS analysis. The analysis and code are provided for educational and research purposes.
