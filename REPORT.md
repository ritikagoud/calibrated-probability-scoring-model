# Calibrated Probability Scoring: Report

## 1. Setup

| Item | Choice |
|---|---|
| Data | Synthetic churn-like task: 20,000 rows, 20 features (6 informative, 4 redundant), 21% positives, 3% label noise |
| Split | 60% train (fit model) / 20% calibration (fit calibrator) / 20% test (evaluation only, 4,000 rows) |
| Models | Logistic Regression, Random Forest (300 trees), Gaussian Naive Bayes |
| Calibrators | Platt scaling (sigmoid on the logit of the score) and isotonic regression, each fitted on the calibration split |
| Metrics | ECE (10 equal-width bins) with bootstrap 95% CI, max calibration error (MCE), Brier score, log loss, ROC-AUC |

Calibrators never see training data or test data, so the improvements below are not an artefact of overfitting.

## 2. Results (test set)

| Model | Calibration | ECE | ECE 95% CI | Brier | Log loss | AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | None | 0.031 | [0.023, 0.042] | 0.102 | 0.344 | 0.858 |
| | Platt | 0.033 | [0.025, 0.043] | 0.103 | 0.345 | 0.858 |
| | Isotonic | **0.016** | [0.011, 0.028] | 0.101 | 0.338 | 0.858 |
| Random Forest | None | 0.046 | [0.040, 0.054] | 0.061 | 0.222 | 0.946 |
| | Platt | 0.016 | [0.014, 0.025] | 0.057 | 0.208 | 0.946 |
| | Isotonic | **0.009** | [0.007, 0.019] | 0.057 | 0.204 | 0.946 |
| Naive Bayes | None | 0.034 | [0.025, 0.043] | 0.097 | 0.334 | 0.885 |
| | Platt | 0.018 | [0.014, 0.030] | 0.096 | 0.321 | 0.885 |
| | Isotonic | **0.015** | [0.011, 0.027] | 0.096 | 0.320 | 0.885 |

Full numbers, including MCE and the decision-value columns, are in `results.csv`.
Figures: `figures/reliability_diagrams.png`, `figures/metric_comparison.png`, `figures/probability_distributions.png`.

## 3. Findings

**Ranking and calibration are different properties.** AUC is identical before and after calibration for every model (calibrators are monotone, so the order of customers cannot change). Yet the Random Forest, by far the best ranker (AUC 0.946), has the worst raw ECE (0.046). Choosing a model on AUC alone says nothing about whether its scores can be read as probabilities.

**Each model miscalibrates in its own way** (see the reliability diagrams):
- *Random Forest* is **under-confident**. Averaging trees pulls scores away from 0 and 1, so predictions of about 0.55 come true about 0.75 of the time (curve above the diagonal).
- *Naive Bayes* is **over-confident**. Its independence assumption double-counts correlated evidence, so predicted 0.85 comes true about 0.62 of the time (curve below the diagonal).
- *Logistic Regression* is close to calibrated out of the box, which is expected because it is trained directly on log loss.

**Calibration helps most where the distortion is largest.** For the Random Forest, Platt scaling cuts ECE by 65% and isotonic by 80%; log loss improves from 0.222 to 0.204. For Naive Bayes, ECE roughly halves.

**Logistic Regression is the honest counter-example.** Platt scaling did not help it (0.031 → 0.033) and the confidence intervals overlap, so that difference is noise. Calibration is not free: applying it to an already-calibrated model adds variance, so always check on held-out data before keeping it.

**Platt vs isotonic.** Isotonic scored best on ECE for all three models, but it is flexible and the calibration set is small. Its reliability curve for the Random Forest shows a spike at mid-range scores: one test bin holds a single sample (hence the MCE of 0.52 in `results.csv`, which is a sparse-bin artefact, not a real failure). Isotonic also produces tied scores because it outputs a step function. Platt is smoother and nearly as good here. With fewer than roughly 1,000 calibration points, prefer Platt.

## 4. Why calibrated scores matter for decisions

Suppose a retention offer costs 1 unit per customer and saves 5 units if the customer would have churned, so we act when p ≥ 0.2. The model's probabilities also forecast the campaign's value. On the 4,000 test customers:

| Model | Forecast value (uncalibrated) | Realised | Forecast value (isotonic) |
|---|---|---|---|
| Random Forest | 2,217 | 2,621 | 2,666 |
| Naive Bayes | 2,554 | 2,136 | 2,086 |

Uncalibrated, the Random Forest **under-forecasts by 15%** and Naive Bayes **over-forecasts by 20%**. A budget built on the Naive Bayes forecast would miss its target by about 400 units even though both models rank customers well. After calibration both forecasts land within a few percent of reality. The same logic applies to thresholds: "act when p ≥ 0.2" only has its intended cost-benefit meaning if p is a real probability. It also applies to risk communication, such as telling a patient there is a 70% chance, and to combining model scores with other estimates.

## 5. Limitations

- The data is synthetic, which allows a controlled comparison but may not reproduce real-world drift. The code can be run on any binary dataset by replacing `load_data()`.
- ECE depends on the binning scheme (10 equal-width bins here). Most samples fall in the lowest bin, so ECE is dominated by the low-probability region. The bootstrap intervals show that differences below about 0.01 are not reliable.
- A single split was used. Cross-fitted calibration (`CalibratedClassifierCV`) would use data more efficiently.
- Calibration can degrade under distribution shift, so scores should be re-checked on fresh data periodically.