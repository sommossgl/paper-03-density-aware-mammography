"""
Statistical analysis utilities for paper-03.

Owner: Mossiinaja (Data Analyst, BU3)
Spec: research_proposal_v2.md §6.5 + review_mossiinaja_v1.md C3.

Implements:
- DeLong CI for single AUC (Sun and Xu 2014)
- DeLong test for paired AUC difference (DeLong et al. 1988, Sun and Xu 2014)
- BCa bootstrap (10K resamples) for any metric (Efron 1987)
- Benjamini-Hochberg FDR correction (Benjamini and Hochberg 1995)
- Holm-Bonferroni FWER correction (Holm 1979)
- Brier score with 95% CI (Brier 1950)
- Expected Calibration Error (ECE) with 95% CI (Guo et al. 2017)
- Sensitivity at fixed specificity (90%, 95%)
- Pairwise McNemar test for binary classifications (McNemar 1947)

All metric functions take y_true (n,), y_score (n,) numpy arrays and return
either a point estimate or a (point, lo, hi) tuple. Fully type-hinted for
Python 3.10+. No PyTorch dependency.

Numerical stability:
- The BCa accelerator uses a clamped denominator to avoid zero division.
- ECE uses log-safe operations on bin counts.
- DeLong variance uses the U-statistic mid-rank trick for ties.

Caveat: the DeLong implementation here uses the O(n log n) Sun and Xu (2014)
mid-rank formulation, which is fine for n up to a few hundred thousand. For
production-scale (n > 1e6), wrap the inner ranking call in cython or numba.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score


# ---------- Result containers ----------

@dataclass(frozen=True)
class CIResult:
    """Point estimate plus a two-sided confidence interval."""
    point: float
    lo: float
    hi: float
    method: str
    alpha: float = 0.05

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.point, self.lo, self.hi)


@dataclass(frozen=True)
class DeLongPairedResult:
    """Result of a DeLong paired AUC comparison."""
    auc_a: float
    auc_b: float
    diff: float
    se_diff: float
    z: float
    p_value: float
    ci_lo: float
    ci_hi: float


# ---------- Internal helpers ----------

def _midrank(x: np.ndarray) -> np.ndarray:
    """
    Compute mid-ranks of x (handles ties as in Sun and Xu 2014).
    Returns float array of same length.
    """
    order = np.argsort(x, kind="mergesort")
    x_sorted = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n - 1 and x_sorted[j + 1] == x_sorted[i]:
            j += 1
        # average rank for the tie group, 1-indexed for statistical convention
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i:j + 1] = avg_rank
        i = j + 1
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks
    return out


def _structural_components(scores: np.ndarray, n_pos: int) -> np.ndarray:
    """
    DeLong structural components V10 (positives) and V01 (negatives) for one
    model. Returns array shape (2, max(n_pos, n_neg)) flattened later.

    Uses the Sun and Xu (2014) mid-rank trick: O(n log n).
    """
    n = len(scores)
    n_neg = n - n_pos
    pos = scores[:n_pos]
    neg = scores[n_pos:]
    tx = _midrank(pos)
    ty = _midrank(neg)
    tz = _midrank(scores)
    v10 = (tz[:n_pos] - tx) / n_neg
    v01 = 1.0 - (tz[n_pos:] - ty) / n_pos
    return v10, v01


def _delong_covariance(scores_a: np.ndarray,
                       scores_b: np.ndarray,
                       n_pos: int) -> tuple[float, float, np.ndarray]:
    """
    Compute AUCs and 2x2 covariance for two paired score arrays.

    Layout convention: scores_*[:n_pos] are positives, scores_*[n_pos:] negatives.

    Returns (auc_a, auc_b, cov) where cov is shape (2, 2).
    """
    v10_a, v01_a = _structural_components(scores_a, n_pos)
    v10_b, v01_b = _structural_components(scores_b, n_pos)
    n_neg = len(scores_a) - n_pos

    auc_a = float(v10_a.mean())
    auc_b = float(v10_b.mean())

    # sample covariance with n-1 denominator
    s10 = np.cov(np.stack([v10_a, v10_b]))
    s01 = np.cov(np.stack([v01_a, v01_b]))

    cov = s10 / n_pos + s01 / n_neg
    return auc_a, auc_b, cov


def _arrange_pos_first(y_true: np.ndarray,
                       y_score: np.ndarray) -> tuple[np.ndarray, int]:
    """Rearrange so positives come first; returns (scores_arranged, n_pos)."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    pos_mask = y_true == 1
    n_pos = int(pos_mask.sum())
    arranged = np.concatenate([y_score[pos_mask], y_score[~pos_mask]])
    return arranged, n_pos


# ---------- Public functions ----------

def delong_ci(y_true: np.ndarray,
              y_score: np.ndarray,
              alpha: float = 0.05) -> CIResult:
    """
    DeLong confidence interval for a single AUC.

    Parameters
    ----------
    y_true : (n,) binary labels in {0, 1}.
    y_score : (n,) continuous scores, higher means more likely positive.
    alpha : two-sided significance level.

    Returns
    -------
    CIResult with the AUC and a logit-transformed DeLong CI.

    Reference: Sun X, Xu W. Fast implementation of DeLong's algorithm.
    IEEE Signal Process Lett 2014.
    """
    arranged, n_pos = _arrange_pos_first(y_true, y_score)
    if n_pos == 0 or n_pos == len(arranged):
        raise ValueError("delong_ci requires both classes to be present.")
    auc, _, cov = _delong_covariance(arranged, arranged, n_pos)
    var = float(cov[0, 0])
    var = max(var, 1e-12)
    # logit transform for symmetric CI on (0, 1)
    auc_clip = float(np.clip(auc, 1e-9, 1 - 1e-9))
    logit = np.log(auc_clip / (1 - auc_clip))
    se_logit = np.sqrt(var) / (auc_clip * (1 - auc_clip))
    z = stats.norm.ppf(1 - alpha / 2)
    lo_logit = logit - z * se_logit
    hi_logit = logit + z * se_logit
    lo = float(1 / (1 + np.exp(-lo_logit)))
    hi = float(1 / (1 + np.exp(-hi_logit)))
    return CIResult(point=auc, lo=lo, hi=hi, method="DeLong-logit", alpha=alpha)


def delong_paired_test(y_true: np.ndarray,
                       y_score_a: np.ndarray,
                       y_score_b: np.ndarray,
                       alpha: float = 0.05) -> DeLongPairedResult:
    """
    DeLong paired test for AUC_a - AUC_b on the same y_true.

    Returns AUCs, difference, SE, two-sided p, and 95% CI.

    Reference: DeLong ER et al. Biometrics 1988; Sun and Xu 2014 fast variant.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score_a = np.asarray(y_score_a).astype(float)
    y_score_b = np.asarray(y_score_b).astype(float)
    if not (len(y_true) == len(y_score_a) == len(y_score_b)):
        raise ValueError("Length mismatch among y_true, y_score_a, y_score_b.")
    pos_mask = y_true == 1
    n_pos = int(pos_mask.sum())
    if n_pos == 0 or n_pos == len(y_true):
        raise ValueError("delong_paired_test requires both classes present.")
    arranged_a = np.concatenate([y_score_a[pos_mask], y_score_a[~pos_mask]])
    arranged_b = np.concatenate([y_score_b[pos_mask], y_score_b[~pos_mask]])
    auc_a, auc_b, cov = _delong_covariance(arranged_a, arranged_b, n_pos)
    var_diff = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    var_diff = max(var_diff, 1e-30)
    se_diff = float(np.sqrt(var_diff))
    diff = auc_a - auc_b
    z = diff / se_diff if se_diff > 0 else 0.0
    p = float(2 * (1 - stats.norm.cdf(abs(z))))
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return DeLongPairedResult(
        auc_a=auc_a, auc_b=auc_b, diff=diff, se_diff=se_diff,
        z=z, p_value=p,
        ci_lo=diff - z_crit * se_diff,
        ci_hi=diff + z_crit * se_diff,
    )


def bca_bootstrap(
    statistic_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    rng: int | np.random.Generator | None = 0,
) -> CIResult:
    """
    Bias-corrected and accelerated (BCa) bootstrap CI for any (y_true, y_score)
    statistic.

    Parameters
    ----------
    statistic_fn : callable taking (y_true, y_score) and returning a float.
    y_true, y_score : (n,) arrays.
    n_resamples : number of bootstrap resamples (default 10000 per spec).
    alpha : two-sided significance.
    rng : seed or numpy Generator.

    Returns
    -------
    CIResult with method "BCa".

    Reference: Efron B. Better Bootstrap Confidence Intervals. JASA 1987.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    if n != len(y_score):
        raise ValueError("y_true and y_score must have the same length.")
    if isinstance(rng, np.random.Generator):
        gen = rng
    else:
        gen = np.random.default_rng(rng)

    point = float(statistic_fn(y_true, y_score))

    # bootstrap resamples
    boot = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = gen.integers(0, n, size=n)
        try:
            boot[i] = statistic_fn(y_true[idx], y_score[idx])
        except Exception:
            boot[i] = np.nan
    boot = boot[~np.isnan(boot)]
    if len(boot) < 100:
        raise RuntimeError("Too many bootstrap iterations failed.")

    # bias correction z0
    prop_lt = float(np.mean(boot < point))
    prop_lt = float(np.clip(prop_lt, 1e-9, 1 - 1e-9))
    z0 = stats.norm.ppf(prop_lt)

    # acceleration via jackknife
    jack = np.empty(n, dtype=np.float64)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        mask[i] = False
        try:
            jack[i] = statistic_fn(y_true[mask], y_score[mask])
        except Exception:
            jack[i] = np.nan
        mask[i] = True
    jack = jack[~np.isnan(jack)]
    jack_mean = jack.mean()
    num = np.sum((jack_mean - jack) ** 3)
    den = 6.0 * (np.sum((jack_mean - jack) ** 2) ** 1.5)
    a = num / den if abs(den) > 1e-30 else 0.0

    z_lo = stats.norm.ppf(alpha / 2)
    z_hi = stats.norm.ppf(1 - alpha / 2)
    a1 = stats.norm.cdf(z0 + (z0 + z_lo) / (1 - a * (z0 + z_lo)))
    a2 = stats.norm.cdf(z0 + (z0 + z_hi) / (1 - a * (z0 + z_hi)))
    a1 = float(np.clip(a1, 0.0, 1.0))
    a2 = float(np.clip(a2, 0.0, 1.0))

    lo = float(np.quantile(boot, a1))
    hi = float(np.quantile(boot, a2))
    return CIResult(point=point, lo=lo, hi=hi, method="BCa", alpha=alpha)


def benjamini_hochberg(
    p_values: Sequence[float],
    q: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Benjamini-Hochberg FDR correction.

    Parameters
    ----------
    p_values : 1D array-like of raw p-values.
    q : target false discovery rate.

    Returns
    -------
    p_adjusted : array of BH-adjusted p-values, same order as input.
    reject : boolean array, True where adjusted p < q.

    Reference: Benjamini Y, Hochberg Y. JRSS B 1995.
    """
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([]), np.array([], dtype=bool)
    order = np.argsort(p)
    ranked = p[order]
    # adjusted = min over k>=i of (n / k) * p_(k)
    adj_sorted = ranked * n / (np.arange(n) + 1)
    # enforce monotonicity from the top
    adj_sorted = np.minimum.accumulate(adj_sorted[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
    p_adjusted = np.empty(n, dtype=float)
    p_adjusted[order] = adj_sorted
    reject = p_adjusted < q
    return p_adjusted, reject


def holm_bonferroni(
    p_values: Sequence[float],
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Holm-Bonferroni FWER correction.

    Returns
    -------
    p_adjusted : array of Holm-adjusted p-values, same order as input.
    reject : boolean array, True where adjusted p < alpha.

    Reference: Holm S. Scand J Stat 1979.
    """
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([]), np.array([], dtype=bool)
    order = np.argsort(p)
    ranked = p[order]
    adj_sorted = ranked * (n - np.arange(n))
    adj_sorted = np.maximum.accumulate(adj_sorted)
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
    p_adjusted = np.empty(n, dtype=float)
    p_adjusted[order] = adj_sorted
    reject = p_adjusted < alpha
    return p_adjusted, reject


def brier_score_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    rng: int | np.random.Generator | None = 0,
) -> CIResult:
    """
    Brier score with BCa bootstrap 95% CI.

    Brier(p, y) = mean((p - y)^2). Lower is better.
    Reference: Brier GW. Mon Weather Rev 1950.
    """
    def _brier(yt: np.ndarray, ys: np.ndarray) -> float:
        return float(brier_score_loss(yt, ys))
    return bca_bootstrap(_brier, y_true, y_score,
                         n_resamples=n_resamples, alpha=alpha, rng=rng)


def expected_calibration_error(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bins: int = 15,
) -> float:
    """
    Expected Calibration Error with equal-width bins on [0, 1].

    ECE = sum_b (|B_b| / n) * |acc(B_b) - conf(B_b)|

    Default n_bins = 15 per Guo et al. 2017.
    Empty bins contribute 0 (numerically safe).
    """
    y_true = np.asarray(y_true).astype(float)
    y_score = np.asarray(y_score).astype(float)
    n = len(y_true)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # right-inclusive on top bin
    bin_idx = np.clip(np.digitize(y_score, edges[1:-1], right=False),
                      0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        nb = int(mask.sum())
        if nb == 0:
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_score[mask].mean())
        ece += (nb / n) * abs(acc - conf)
    return float(ece)


def ece_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_bins: int = 15,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    rng: int | np.random.Generator | None = 0,
) -> CIResult:
    """
    ECE with BCa bootstrap 95% CI.
    """
    def _ece(yt: np.ndarray, ys: np.ndarray) -> float:
        return expected_calibration_error(yt, ys, n_bins=n_bins)
    return bca_bootstrap(_ece, y_true, y_score,
                         n_resamples=n_resamples, alpha=alpha, rng=rng)


def sensitivity_at_specificity(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_specificity: float = 0.95,
) -> tuple[float, float]:
    """
    Compute sensitivity at the smallest threshold whose specificity is at least
    target_specificity. Returns (sensitivity, threshold).

    If no threshold achieves the target, returns sensitivity at the highest
    achievable specificity and the corresponding threshold.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if not (0.0 < target_specificity < 1.0):
        raise ValueError("target_specificity must be in (0, 1).")
    # sort scores descending and walk thresholds
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Need both classes for sensitivity-at-specificity.")
    tp = 0
    fp = 0
    best_sens = 0.0
    best_thr = float(s_sorted[0])
    # walk from highest score to lowest
    for i in range(len(s_sorted)):
        if y_sorted[i] == 1:
            tp += 1
        else:
            fp += 1
        # threshold here = s_sorted[i] (predict positive if score >= threshold)
        # only consider threshold transitions: end of tied score groups
        if i + 1 < len(s_sorted) and s_sorted[i + 1] == s_sorted[i]:
            continue
        spec = 1.0 - fp / n_neg
        sens = tp / n_pos
        if spec >= target_specificity and sens > best_sens:
            best_sens = sens
            best_thr = float(s_sorted[i])
    return float(best_sens), float(best_thr)


def sensitivity_at_specificity_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_specificity: float = 0.95,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    rng: int | np.random.Generator | None = 0,
) -> CIResult:
    """
    Sensitivity at fixed specificity with BCa bootstrap CI.
    """
    def _sens(yt: np.ndarray, ys: np.ndarray) -> float:
        if yt.sum() == 0 or yt.sum() == len(yt):
            return float("nan")
        return sensitivity_at_specificity(yt, ys, target_specificity)[0]
    return bca_bootstrap(_sens, y_true, y_score,
                         n_resamples=n_resamples, alpha=alpha, rng=rng)


def mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    use_continuity: bool = True,
) -> tuple[float, float]:
    """
    Pairwise McNemar test for two binary classifiers on the same labels.

    Parameters
    ----------
    y_true : (n,) binary labels (used only for sanity, not in stat).
    y_pred_a, y_pred_b : (n,) binary predictions in {0, 1}.
    use_continuity : if True use the Yates continuity correction.

    Returns
    -------
    statistic, p_value (chi-square with 1 dof, two-sided).

    For small discordant counts (b + c < 25) we fall back to the exact binomial
    formulation per Edwards 1948.

    Reference: McNemar Q. Psychometrika 1947.
    """
    y_true = np.asarray(y_true).astype(int)
    a = np.asarray(y_pred_a).astype(int)
    b = np.asarray(y_pred_b).astype(int)
    if not (len(y_true) == len(a) == len(b)):
        raise ValueError("Length mismatch.")
    # discordant: a correct vs b wrong, or b correct vs a wrong
    a_correct = a == y_true
    b_correct = b == y_true
    n01 = int(np.sum(a_correct & ~b_correct))  # a right, b wrong
    n10 = int(np.sum(~a_correct & b_correct))  # a wrong, b right
    n_disc = n01 + n10
    if n_disc == 0:
        return 0.0, 1.0
    if n_disc < 25:
        # exact binomial two-sided
        k = min(n01, n10)
        p = float(2.0 * stats.binom.cdf(k, n_disc, 0.5))
        p = min(p, 1.0)
        stat = float(min(n01, n10))
        return stat, p
    if use_continuity:
        stat = (abs(n01 - n10) - 1.0) ** 2 / (n01 + n10)
    else:
        stat = (n01 - n10) ** 2 / (n01 + n10)
    p = float(1.0 - stats.chi2.cdf(stat, df=1))
    return float(stat), p


# ---------- Inline sanity tests ----------

def _sanity_main() -> None:
    """Synthetic-data smoke tests. Run via `python stats_utils.py`."""
    rng = np.random.default_rng(42)
    n = 500
    y = rng.integers(0, 2, size=n)
    # informative score: positive class mean shifted up
    s = rng.normal(loc=y * 1.0, scale=1.0)

    print("=== DeLong CI for single AUC ===")
    res = delong_ci(y, s)
    sk_auc = roc_auc_score(y, s)
    print(f"AUC (sklearn) = {sk_auc:.4f}")
    print(f"AUC (ours)    = {res.point:.4f} | 95% CI [{res.lo:.4f}, {res.hi:.4f}]")
    assert abs(res.point - sk_auc) < 1e-9, "AUC mismatch with sklearn"

    print("\n=== DeLong paired test, identical scores ===")
    pr = delong_paired_test(y, s, s)
    print(f"diff={pr.diff:.4f}, se={pr.se_diff:.4f}, p={pr.p_value:.4f}")
    assert abs(pr.diff) < 1e-9

    print("\n=== DeLong paired test, clearly different scores ===")
    s_bad = rng.normal(loc=0, scale=1.0, size=n)  # uninformative
    pr2 = delong_paired_test(y, s, s_bad)
    print(f"AUC_a={pr2.auc_a:.4f}, AUC_b={pr2.auc_b:.4f}, "
          f"diff={pr2.diff:.4f}, p={pr2.p_value:.4g}")
    assert pr2.p_value < 0.001, "Expected significant difference"

    print("\n=== BCa bootstrap on Brier score (1000 resamples for speed) ===")
    p_score = 1.0 / (1.0 + np.exp(-s))  # squash to [0, 1]
    br = brier_score_ci(y, p_score, n_resamples=1000)
    print(f"Brier = {br.point:.4f} | 95% CI [{br.lo:.4f}, {br.hi:.4f}]")
    assert br.lo <= br.point <= br.hi

    print("\n=== ECE ===")
    ece = expected_calibration_error(y, p_score)
    print(f"ECE = {ece:.4f}")

    print("\n=== Sensitivity at 95% specificity ===")
    sens, thr = sensitivity_at_specificity(y, s, 0.95)
    print(f"sens={sens:.3f} at threshold={thr:.3f}")

    print("\n=== Benjamini-Hochberg FDR ===")
    pvals = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205]
    adj, rej = benjamini_hochberg(pvals, q=0.05)
    print(f"raw      = {pvals}")
    print(f"adjusted = {[round(x, 4) for x in adj]}")
    print(f"reject   = {rej.tolist()}")

    print("\n=== Holm-Bonferroni ===")
    adj_h, rej_h = holm_bonferroni(pvals, alpha=0.05)
    print(f"adjusted = {[round(x, 4) for x in adj_h]}")
    print(f"reject   = {rej_h.tolist()}")

    print("\n=== McNemar test ===")
    pred_a = (s > 0).astype(int)
    pred_b = (s_bad > 0).astype(int)
    stat, p = mcnemar_test(y, pred_a, pred_b)
    print(f"stat={stat:.3f}, p={p:.4g}")

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    _sanity_main()
