"""Train classifiers, calibrate their probabilities, and evaluate/plot the results."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from calibration import (IsotonicCalibrator, PlattCalibrator, expected_calibration_error,
                         maximum_calibration_error, reliability_bins)

SEED = 42
FIG_DIR = Path("figures")
N_BINS = 10
N_BOOTSTRAP = 300
# Illustrative retention campaign: contacting a customer costs 1; a contacted churner saves value 5.
ACTION_COST, SAVE_VALUE = 1.0, 5.0
THRESHOLD = ACTION_COST / SAVE_VALUE

STAGES = ["Uncalibrated", "Platt", "Isotonic"]


def load_data():
    """Synthetic churn-like task: 20k rows, ~20% positives, label noise, correlated features."""
    X, y = make_classification(n_samples=20_000, n_features=20, n_informative=6, n_redundant=4,
                               weights=[0.8], flip_y=0.03, class_sep=0.8, random_state=SEED)
    # 60% train (fit model) / 20% calibration (fit calibrator) / 20% test (evaluate only)
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_cal, X_te, y_cal, y_te = train_test_split(X_rest, y_rest, test_size=0.5, stratify=y_rest,
                                                random_state=SEED)
    return (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te)


def build_models():
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                n_jobs=-1, random_state=SEED),
        "Naive Bayes": GaussianNB(),
    }


def bootstrap_ece(y, p, rng) -> tuple[float, float]:
    """95% percentile interval for ECE under resampling of the test set."""
    n = len(y)
    eces = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        eces.append(expected_calibration_error(y[idx], p[idx], N_BINS))
    return tuple(np.percentile(eces, [2.5, 97.5]))


def decision_value(y, p):
    """Return (forecast value, realised value) of acting on everyone with p >= THRESHOLD."""
    act = p >= THRESHOLD
    forecast = np.sum(SAVE_VALUE * p[act] - ACTION_COST)
    realised = np.sum(SAVE_VALUE * y[act] - ACTION_COST)
    return forecast, realised


def evaluate(models_probs, y_te):
    rng = np.random.default_rng(SEED)
    rows = []
    for model_name, stages in models_probs.items():
        for stage, p in stages.items():
            lo, hi = bootstrap_ece(y_te, p, rng)
            forecast, realised = decision_value(y_te, p)
            rows.append({
                "model": model_name, "calibration": stage,
                "ECE": expected_calibration_error(y_te, p, N_BINS), "ECE_95CI": f"[{lo:.3f}, {hi:.3f}]",
                "MCE": maximum_calibration_error(y_te, p, N_BINS),
                "Brier": brier_score_loss(y_te, p), "LogLoss": log_loss(y_te, np.clip(p, 1e-6, 1 - 1e-6)),
                "AUC": roc_auc_score(y_te, p),
                "mean_pred": p.mean(), "base_rate": y_te.mean(),
                "forecast_value": forecast, "realised_value": realised,
            })
    return pd.DataFrame(rows)


def plot_reliability(models_probs, y_te):
    fig, axes = plt.subplots(len(models_probs), 3, figsize=(12, 3.9 * len(models_probs)), sharex=True, sharey=True)
    for r, (model_name, stages) in enumerate(models_probs.items()):
        for c, stage in enumerate(STAGES):
            ax, p = axes[r, c], stages[stage]
            pred, obs, count = reliability_bins(y_te, p, N_BINS)
            ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
            ax.plot(pred, obs, "-", color="#1f6f8b", lw=1.2)
            ax.scatter(pred, obs, s=20 + 600 * count / count.sum(), color="#1f6f8b", zorder=3,
                       label="Bin (size ∝ count)")
            ece = expected_calibration_error(y_te, p, N_BINS)
            ax.set_title(f"{model_name} | {stage}\nECE = {ece:.3f}", fontsize=10)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.25)
            if r == len(models_probs) - 1: ax.set_xlabel("Mean predicted probability")
            if c == 0: ax.set_ylabel("Observed fraction of positives")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Reliability diagrams on held-out test data", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "reliability_diagrams.png", dpi=150)
    plt.close(fig)


def plot_metric_bars(results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["ECE", "Brier"]):
        table = results.pivot(index="model", columns="calibration", values=metric)[STAGES]
        table.plot.bar(ax=ax, color=["#c0504d", "#1f6f8b", "#e0a100"], rot=0, width=0.75)
        ax.set_title(f"{metric} (lower is better)"); ax.set_xlabel(""); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "metric_comparison.png", dpi=150)
    plt.close(fig)


def plot_distributions(models_probs):
    fig, axes = plt.subplots(1, len(models_probs), figsize=(4.2 * len(models_probs), 3.6), sharey=True)
    for ax, (model_name, stages) in zip(axes, models_probs.items()):
        for stage, colour in zip(STAGES, ["#c0504d", "#1f6f8b", "#e0a100"]):
            ax.hist(stages[stage], bins=30, range=(0, 1), histtype="step", lw=1.6, color=colour, label=stage)
        ax.set_title(model_name); ax.set_xlabel("Predicted probability"); ax.set_yscale("log")
    axes[0].set_ylabel("Test samples (log scale)"); axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "probability_distributions.png", dpi=150)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    (X_tr, y_tr), (X_cal, y_cal), (X_te, y_te) = load_data()
    print(f"train={len(y_tr)} calib={len(y_cal)} test={len(y_te)} | positive rate={y_te.mean():.3f}")

    models_probs: dict[str, dict[str, np.ndarray]] = {}
    for name, model in build_models().items():
        model.fit(X_tr, y_tr)
        p_cal, p_te = model.predict_proba(X_cal)[:, 1], model.predict_proba(X_te)[:, 1]
        platt = PlattCalibrator().fit(p_cal, y_cal)
        isotonic = IsotonicCalibrator().fit(p_cal, y_cal)
        models_probs[name] = {"Uncalibrated": p_te, "Platt": platt.predict(p_te), "Isotonic": isotonic.predict(p_te)}

    results = evaluate(models_probs, y_te)
    results.to_csv("results.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(results.drop(columns=["base_rate"]).to_string(index=False))

    plot_reliability(models_probs, y_te)
    plot_metric_bars(results)
    plot_distributions(models_probs)
    print("Saved results.csv and figures/*.png")


if __name__ == "__main__":
    main()
