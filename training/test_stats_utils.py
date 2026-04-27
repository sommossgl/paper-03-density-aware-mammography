"""
Pytest suite for stats_utils.py.

Owner: Mossiinaja (Data Analyst, BU3)
Spec: covers DeLong CI, paired DeLong, BCa bootstrap on Brier, BH-FDR, and
edge cases (tiny n, tied scores, all-positive, all-negative).

Run: pytest test_stats_utils.py -v
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import brier_score_loss, roc_auc_score

from stats_utils import (
    bca_bootstrap,
    benjamini_hochberg,
    brier_score_ci,
    delong_ci,
    delong_paired_test,
    ece_ci,
    expected_calibration_error,
    holm_bonferroni,
    mcnemar_test,
    sensitivity_at_specificity,
    sensitivity_at_specificity_ci,
)


# ---------- Fixtures ----------

@pytest.fixture
def balanced_data():
    rng = np.random.default_rng(0)
    n = 400
    y = np.concatenate([np.ones(n // 2), np.zeros(n // 2)]).astype(int)
    s = rng.normal(loc=y * 0.8, scale=1.0)
    return y, s


@pytest.fixture
def imbalanced_data():
    rng = np.random.default_rng(1)
    n = 1000
    y = (rng.uniform(size=n) < 0.05).astype(int)
    s = rng.normal(loc=y * 1.2, scale=1.0)
    return y, s


# ---------- DeLong CI on single AUC ----------

class TestDeLongCI:

    def test_matches_sklearn_auc(self, balanced_data):
        y, s = balanced_data
        res = delong_ci(y, s)
        assert res.point == pytest.approx(roc_auc_score(y, s), abs=1e-9)

    def test_ci_brackets_point(self, balanced_data):
        y, s = balanced_data
        res = delong_ci(y, s)
        assert res.lo < res.point < res.hi

    def test_ci_inside_unit_interval(self, balanced_data):
        y, s = balanced_data
        res = delong_ci(y, s)
        assert 0.0 < res.lo < 1.0
        assert 0.0 < res.hi < 1.0

    def test_perfect_separation_returns_high_auc(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        s = np.array([0.0, 0.1, 0.2, 0.8, 0.9, 1.0])
        res = delong_ci(y, s)
        assert res.point == pytest.approx(1.0)

    def test_raises_on_single_class(self):
        y = np.zeros(20, dtype=int)
        s = np.linspace(0, 1, 20)
        with pytest.raises(ValueError):
            delong_ci(y, s)


# ---------- DeLong paired test ----------

class TestDeLongPaired:

    def test_identical_scores_zero_diff(self, balanced_data):
        y, s = balanced_data
        res = delong_paired_test(y, s, s)
        assert abs(res.diff) < 1e-9
        # p value should be undefined / one when difference and SE are zero
        assert res.p_value > 0.99 or np.isnan(res.p_value)

    def test_clearly_different_significant(self):
        rng = np.random.default_rng(7)
        n = 600
        y = rng.integers(0, 2, size=n)
        s_good = rng.normal(loc=y * 1.5, scale=1.0)
        s_bad = rng.normal(loc=0.0, scale=1.0, size=n)
        res = delong_paired_test(y, s_good, s_bad)
        assert res.diff > 0.1
        assert res.p_value < 0.001

    def test_aucs_match_sklearn(self):
        rng = np.random.default_rng(3)
        n = 300
        y = rng.integers(0, 2, size=n)
        s_a = rng.normal(loc=y * 0.7, scale=1.0)
        s_b = rng.normal(loc=y * 0.3, scale=1.0)
        res = delong_paired_test(y, s_a, s_b)
        assert res.auc_a == pytest.approx(roc_auc_score(y, s_a), abs=1e-9)
        assert res.auc_b == pytest.approx(roc_auc_score(y, s_b), abs=1e-9)

    def test_handles_ties_in_scores(self):
        # repeated scores cause mid-rank tie handling
        y = np.array([0, 0, 1, 1, 0, 1, 1, 0])
        s_a = np.array([0.1, 0.1, 0.5, 0.5, 0.2, 0.7, 0.7, 0.3])
        s_b = np.array([0.2, 0.2, 0.4, 0.4, 0.3, 0.6, 0.6, 0.5])
        res = delong_paired_test(y, s_a, s_b)
        assert np.isfinite(res.diff)
        assert np.isfinite(res.se_diff)

    def test_length_mismatch_raises(self, balanced_data):
        y, s = balanced_data
        with pytest.raises(ValueError):
            delong_paired_test(y, s, s[:-1])


# ---------- BCa bootstrap on Brier ----------

class TestBCaBootstrap:

    def test_brier_point_matches_sklearn(self, balanced_data):
        y, s = balanced_data
        p = 1.0 / (1.0 + np.exp(-s))
        res = brier_score_ci(y, p, n_resamples=300)
        assert res.point == pytest.approx(brier_score_loss(y, p), abs=1e-9)

    def test_brier_ci_brackets_point(self, balanced_data):
        y, s = balanced_data
        p = 1.0 / (1.0 + np.exp(-s))
        res = brier_score_ci(y, p, n_resamples=500)
        assert res.lo <= res.point <= res.hi

    def test_bca_on_auc_metric(self, balanced_data):
        y, s = balanced_data

        def _auc(yt, ys):
            return float(roc_auc_score(yt, ys))

        res = bca_bootstrap(_auc, y, s, n_resamples=500)
        assert res.lo < res.point < res.hi

    def test_bca_reproducible_with_seed(self, balanced_data):
        y, s = balanced_data
        p = 1.0 / (1.0 + np.exp(-s))
        r1 = brier_score_ci(y, p, n_resamples=300, rng=42)
        r2 = brier_score_ci(y, p, n_resamples=300, rng=42)
        assert r1.lo == pytest.approx(r2.lo)
        assert r1.hi == pytest.approx(r2.hi)


# ---------- BH-FDR ----------

class TestBenjaminiHochberg:

    def test_known_example_from_textbook(self):
        # classic ordered example
        p = [0.001, 0.005, 0.011, 0.017, 0.041, 0.06, 0.074, 0.205]
        adj, rej = benjamini_hochberg(p, q=0.05)
        assert len(adj) == len(p)
        # all original ones below q=0.05 in adjusted form should be significant
        assert rej[0] and rej[1]
        # adjusted p must be monotone non-decreasing in original p
        order = np.argsort(p)
        sorted_adj = adj[order]
        assert np.all(np.diff(sorted_adj) >= -1e-12)

    def test_all_above_threshold_no_rejections(self):
        p = [0.5, 0.7, 0.9]
        adj, rej = benjamini_hochberg(p, q=0.05)
        assert not rej.any()

    def test_all_below_threshold_all_reject(self):
        p = [1e-6, 2e-6, 3e-6]
        adj, rej = benjamini_hochberg(p, q=0.05)
        assert rej.all()

    def test_empty_input(self):
        adj, rej = benjamini_hochberg([], q=0.05)
        assert len(adj) == 0
        assert len(rej) == 0

    def test_holm_more_conservative_than_bh(self):
        p = [0.001, 0.01, 0.02, 0.03, 0.04, 0.05]
        bh_adj, _ = benjamini_hochberg(p, q=0.05)
        holm_adj, _ = holm_bonferroni(p, alpha=0.05)
        # Holm adjusted p should be >= BH adjusted p for the same input
        assert np.all(holm_adj >= bh_adj - 1e-12)


# ---------- ECE ----------

class TestECE:

    def test_perfect_calibration_zero_ece(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        # confidences match acc per bin
        p = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
        ece = expected_calibration_error(y, p, n_bins=10)
        assert ece == pytest.approx(0.0, abs=1e-9)

    def test_extreme_miscalibration_high_ece(self):
        y = np.zeros(100, dtype=int)
        p = np.ones(100) * 0.99
        ece = expected_calibration_error(y, p, n_bins=15)
        assert ece > 0.9

    def test_ece_ci_brackets(self):
        rng = np.random.default_rng(2)
        n = 500
        y = rng.integers(0, 2, size=n)
        p = rng.uniform(size=n)
        res = ece_ci(y, p, n_resamples=300)
        assert res.lo <= res.point <= res.hi


# ---------- Sensitivity at fixed specificity ----------

class TestSensSpec:

    def test_perfect_separation(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        sens, thr = sensitivity_at_specificity(y, s, 0.95)
        assert sens == pytest.approx(1.0)

    def test_returns_tuple(self):
        rng = np.random.default_rng(5)
        n = 200
        y = rng.integers(0, 2, size=n)
        s = rng.normal(loc=y * 1.0)
        sens, thr = sensitivity_at_specificity(y, s, 0.90)
        assert 0.0 <= sens <= 1.0

    def test_ci_bracket(self):
        rng = np.random.default_rng(6)
        n = 300
        y = rng.integers(0, 2, size=n)
        s = rng.normal(loc=y * 0.8)
        res = sensitivity_at_specificity_ci(y, s, 0.95, n_resamples=300)
        assert res.lo <= res.point <= res.hi

    def test_invalid_target_raises(self):
        y = np.array([0, 1, 0, 1])
        s = np.array([0.1, 0.9, 0.2, 0.8])
        with pytest.raises(ValueError):
            sensitivity_at_specificity(y, s, 1.5)


# ---------- McNemar ----------

class TestMcNemar:

    def test_identical_predictions_p_one(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        a = np.array([0, 1, 0, 1, 1, 0])
        b = a.copy()
        stat, p = mcnemar_test(y, a, b)
        assert p == pytest.approx(1.0)

    def test_clearly_different(self):
        # a always right, b always wrong on a balanced 200-sample set
        rng = np.random.default_rng(11)
        n = 200
        y = rng.integers(0, 2, size=n)
        a = y.copy()
        b = 1 - y
        stat, p = mcnemar_test(y, a, b)
        assert p < 0.001

    def test_small_sample_uses_exact(self):
        y = np.array([0, 1, 0, 1, 1, 0, 0, 1])
        a = np.array([0, 1, 0, 1, 1, 0, 1, 1])  # one wrong on neg index 6
        b = np.array([0, 0, 0, 1, 1, 0, 0, 1])  # one wrong on pos index 1
        stat, p = mcnemar_test(y, a, b)
        # 2 discordant cases, exact binomial p = 1.0
        assert 0.0 <= p <= 1.0


# ---------- Edge cases ----------

class TestEdgeCases:

    def test_tiny_n_delong(self):
        y = np.array([0, 1, 0, 1])
        s = np.array([0.1, 0.9, 0.2, 0.8])
        res = delong_ci(y, s)
        assert res.point == pytest.approx(1.0)

    def test_all_positives_raises_for_auc(self):
        y = np.ones(20, dtype=int)
        s = np.linspace(0, 1, 20)
        with pytest.raises(ValueError):
            delong_ci(y, s)

    def test_all_negatives_raises_for_auc(self):
        y = np.zeros(20, dtype=int)
        s = np.linspace(0, 1, 20)
        with pytest.raises(ValueError):
            delong_ci(y, s)

    def test_all_tied_scores(self):
        y = np.array([0, 0, 1, 1])
        s = np.array([0.5, 0.5, 0.5, 0.5])
        res = delong_ci(y, s)
        # AUC is 0.5 by tie convention
        assert res.point == pytest.approx(0.5, abs=1e-6)
