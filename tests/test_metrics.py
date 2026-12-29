import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from ra_stgnn import calibration, metrics


def test_ranking_metrics_match_scikit_learn():
    rng = np.random.default_rng(0)
    label = rng.random(500) < 0.1
    score = np.round(label * 0.3 + rng.random(500), 2)  # rounding creates ties
    weight = rng.integers(0, 4, 500).astype(float)
    assert metrics.average_precision(score, label) == pytest.approx(average_precision_score(label, score))
    assert metrics.roc_auc(score, label) == pytest.approx(roc_auc_score(label, score))
    assert metrics.RankedScores(score, label).average_precision(weight) == \
        pytest.approx(average_precision_score(label, score, sample_weight=weight))


def test_contingency_definitions():
    forecast = np.array([1, 1, 1, 0, 0, 0], bool)
    observed = np.array([1, 0, 0, 1, 0, 0], bool)
    t = metrics.contingency(forecast, observed)
    assert (t["csi"], t["pod"], t["far"], t["frequency_bias"]) == (0.25, 0.5, pytest.approx(2 / 3), 1.5)
    assert np.isnan(metrics.contingency(observed & False, observed)["far"])


def test_fss_limits_and_displacement():
    row, col = np.divmod(np.arange(25), 5)
    valid = np.ones((1, 25), bool)
    observed = np.zeros((1, 25), bool)
    observed[0, 12] = True
    shifted = np.zeros((1, 25), bool)
    shifted[0, 13] = True
    assert metrics.fss(observed, observed, valid, row, col, 1) == pytest.approx(1)
    assert metrics.fss(shifted, observed, valid, row, col, 1) == pytest.approx(0)
    assert metrics.fss(shifted, observed, valid, row, col, 3) > 0.5
    nothing = np.zeros((1, 25), bool)
    assert np.isnan(metrics.fss(nothing, nothing, valid, row, col, 3))


def test_calibration_corrects_overconfidence():
    rng = np.random.default_rng(1)
    true_p = rng.random(20000) * 0.3
    event = rng.random(20000) < true_p
    overconfident = np.clip(true_p * 3, 0, 0.999)
    params = calibration.fit_platt(overconfident, event)
    fixed = calibration.apply_platt(overconfident, params)
    assert np.mean((fixed - event) ** 2) < np.mean((overconfident - event) ** 2)
    assert calibration.fit_platt(overconfident, np.zeros(20000, bool)) == (1.0, 0.0)
    cutoff = calibration.best_cutoff(fixed, event)
    csi = metrics.contingency(fixed >= cutoff, event)["csi"]
    assert all(csi >= metrics.contingency(fixed >= c, event)["csi"] for c in np.quantile(fixed, [0.5, 0.8, 0.95]))


def test_blocks_stop_at_season_gaps():
    dates = np.concatenate([np.arange(np.datetime64("2000-09-25"), np.datetime64("2000-10-01")),
                            np.arange(np.datetime64("2001-06-01"), np.datetime64("2001-06-11"))])
    blocks = metrics.time_blocks(dates, 7)
    assert [len(b) for b in blocks] == [6, 7, 3]
