"""Sanity tests for the calibration metrics and calibrators (run with `pytest`)."""
import numpy as np

from calibration import IsotonicCalibrator, PlattCalibrator, expected_calibration_error


def test_ece_is_near_zero_for_perfectly_calibrated_scores():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=50_000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.01


def test_ece_detects_overconfidence():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=50_000)
    y = (rng.uniform(size=p.size) < 0.5).astype(int)
    assert expected_calibration_error(y, p) > 0.2


def test_calibrators_fix_a_distorted_score():
    rng = np.random.default_rng(1)
    true_p = rng.uniform(size=40_000)
    y = (rng.uniform(size=true_p.size) < true_p).astype(int)
    distorted = true_p**3
    before = expected_calibration_error(y, distorted)
    for cal in (PlattCalibrator(), IsotonicCalibrator()):
        fixed = cal.fit(distorted[:20_000], y[:20_000]).predict(distorted[20_000:])
        assert expected_calibration_error(y[20_000:], fixed) < before
