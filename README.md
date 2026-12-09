# Calibrated Probability Scoring Model


Compares Logistic Regression, Random Forest and Naive Bayes before and after Platt scaling and
isotonic regression, using reliability diagrams, ECE, Brier score and log loss.

```bash
pip install -r requirements.txt
python run_experiment.py    # prints metrics, writes results.csv and figures/*.png
pytest                      # unit tests for the metrics and calibrators
```

| File | Purpose |
|---|---|
| `calibration.py` | ECE/MCE, reliability bins, `PlattCalibrator`, `IsotonicCalibrator` |
| `run_experiment.py` | data, models, evaluation, plots |
| `test_calibration.py` | sanity tests |
| `REPORT.md` | findings and discussion |
