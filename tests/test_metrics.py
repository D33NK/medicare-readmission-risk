import numpy as np
from scipy.special import expit

from medrisk import metrics as M


def _sim(n=40_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p = expit(-2 + x)
    y = rng.binomial(1, p)
    return y, p


def test_perfect_calibration_recovers_zero_one():
    y, p = _sim()
    c = M.calibration_intercept_slope(y, p)
    assert abs(c["cal_intercept"]) < 0.05
    assert abs(c["cal_slope"] - 1) < 0.05


def test_overconfident_predictions_have_slope_below_one():
    y, p = _sim()
    too_extreme = expit(2 * (np.log(p / (1 - p)) + 2) - 2)
    assert M.calibration_intercept_slope(y, too_extreme)["cal_slope"] < 0.7


def test_capture_at_full_population_is_everything():
    y, p = _sim(5_000)
    t = M.capture_at_k(y, p, fracs=(1.0,))
    assert np.isclose(t.loc[0, "recall"], 1.0)
    assert np.isclose(t.loc[0, "lift"], 1.0)


def test_cluster_bootstrap_ci_contains_point_estimate():
    y, p = _sim(5_000)
    groups = np.arange(len(y)) // 3
    r = M.cluster_bootstrap_auc(y, {"a": p, "b": p + 0.01 * np.random.default_rng(1).normal(size=len(p))},
                                groups, n_boot=100)
    assert r["a"]["ci_lo"] <= r["a"]["auc"] <= r["a"]["ci_hi"]
    assert "difference" in r
