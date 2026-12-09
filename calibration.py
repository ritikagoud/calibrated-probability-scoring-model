"""Calibration utilities: metrics and post-hoc calibrators (Platt scaling, isotonic regression)."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def reliability_bins(y_true, y_prob, n_bins: int = 10):
    """Equal-width bins on [0, 1]. Returns (mean predicted, observed rate, count) per non-empty bin."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    bin_ids = np.minimum((y_prob * n_bins).astype(int), n_bins - 1)
    stats = []
    for b in range(n_bins):
        in_bin = bin_ids == b
        if in_bin.any():
            stats.append((y_prob[in_bin].mean(), y_true[in_bin].mean(), in_bin.sum()))
    return np.array(stats).T


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """ECE = sum_b (n_b / N) * |observed_b - predicted_b|."""
    pred, obs, count = reliability_bins(y_true, y_prob, n_bins)
    return float(np.sum(count / count.sum() * np.abs(obs - pred)))


def maximum_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    pred, obs, _ = reliability_bins(y_true, y_prob, n_bins)
    return float(np.max(np.abs(obs - pred)))


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """Sigmoid calibration: fits P(y=1 | s) = sigmoid(a * logit(s) + b) on held-out data."""

    def fit(self, scores, y):
        self._lr = LogisticRegression(C=1e6).fit(_logit(np.asarray(scores)).reshape(-1, 1), y)
        return self

    def predict(self, scores):
        return self._lr.predict_proba(_logit(np.asarray(scores)).reshape(-1, 1))[:, 1]


class IsotonicCalibrator:
    """Non-parametric monotone calibration; flexible but needs more data and can create ties."""

    def fit(self, scores, y):
        self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores, y)
        return self

    def predict(self, scores):
        return self._iso.predict(scores)
