import numpy as np
import pytest

from src.models.conformal import fit_conformal, interval


def _noisy(n, seed, sigma=0.2):
    rng = np.random.default_rng(seed)
    pred = rng.uniform(0.5, 6.0, n)
    return pred * np.exp(rng.normal(0, sigma, n)), pred


def test_empirical_coverage_is_close_to_target():
    y_cal, p_cal = _noisy(2000, 1)
    conf = fit_conformal(y_cal, p_cal, coverage=0.8)
    y_new, p_new = _noisy(6000, 2)
    lows, highs = zip(*(interval(p, conf) for p in p_new))
    covered = np.mean((y_new >= np.array(lows)) & (y_new <= np.array(highs)))
    assert covered == pytest.approx(0.8, abs=0.05)


def test_quantiles_bracket_zero_and_interval_brackets_estimate():
    y_cal, p_cal = _noisy(500, 3)
    conf = fit_conformal(y_cal, p_cal)
    assert conf["q_low"] < 0 < conf["q_high"]
    lo, hi = interval(2.0, conf)
    assert lo < 2.0 < hi


def test_higher_coverage_gives_wider_interval():
    y_cal, p_cal = _noisy(800, 4)
    narrow, wide = fit_conformal(y_cal, p_cal, 0.6), fit_conformal(y_cal, p_cal, 0.9)
    assert (wide["q_high"] - wide["q_low"]) > (narrow["q_high"] - narrow["q_low"])


def test_tiny_calibration_set_still_returns_finite_values():
    conf = fit_conformal(np.array([1.0, 2.0, 3.0]), np.array([1.1, 1.9, 3.5]), 0.8)
    assert np.isfinite(conf["q_low"]) and np.isfinite(conf["q_high"])
