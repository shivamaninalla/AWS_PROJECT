"""Statistical tests for the S3 storage-class study.

Paired design: every object is observed under every arm, so all tests are
paired.
- friedman: omnibus test across three or more arms (per-object cost regret).
- pairwise_wilcoxon_holm: Wilcoxon signed-rank for each pair of arms, Holm
  correction, matched-pairs rank-biserial correlation as the effect size.
- mcnemar_exact: two classifiers' correct/incorrect outcomes on the same objects.
- bootstrap_ci: percentile CI for the total of paired differences (savings).
- head_to_head: one arm against one other arm (regret, correctness and saving), used for
  hypothesis D (recommender against the pricing rule) as a separate test family.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Sequence

import numpy as np
from scipy import stats


def friedman(samples: Dict[str, Sequence[float]], alpha: float = 0.05) -> Dict:
    """Friedman test across k >= 3 paired arms."""
    names = list(samples)
    if len(names) < 3:
        raise ValueError("Friedman test needs at least three arms")
    data = [np.asarray(samples[name], dtype=float) for name in names]
    if np.ptp(np.stack(data), axis=0).max() == 0:
        return {"test": "friedman", "arms": names, "statistic": 0.0, "p_value": 1.0,
                "alpha": alpha, "significant": False, "n": len(data[0]),
                "note": "all arms identical on every object"}
    statistic, p_value = stats.friedmanchisquare(*data)
    return {"test": "friedman", "arms": names, "statistic": float(statistic),
            "p_value": float(p_value), "alpha": alpha,
            "significant": bool(p_value < alpha), "n": len(data[0])}


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def rank_biserial(sample1: Sequence[float], sample2: Sequence[float]) -> float:
    """Matched-pairs rank-biserial correlation (positive: sample1 > sample2)."""
    diff = np.asarray(sample1, dtype=float) - np.asarray(sample2, dtype=float)
    diff = diff[diff != 0]
    if diff.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(diff))
    positive = ranks[diff > 0].sum()
    negative = ranks[diff < 0].sum()
    return float((positive - negative) / (positive + negative))


def pairwise_wilcoxon_holm(samples: Dict[str, Sequence[float]], alpha: float = 0.05) -> List[Dict]:
    """Wilcoxon signed-rank for every pair of arms, Holm-corrected."""
    results = []
    for a, b in combinations(samples, 2):
        x = np.asarray(samples[a], dtype=float)
        y = np.asarray(samples[b], dtype=float)
        nonzero = int(np.count_nonzero(x - y))
        if nonzero == 0:
            p_value, statistic = 1.0, None
        else:
            statistic, p_value = stats.wilcoxon(x, y, zero_method="wilcox",
                                                alternative="two-sided")
            statistic = float(statistic)
        results.append({
            "arm_a": a, "arm_b": b, "statistic": statistic, "p_value": float(p_value),
            "n_nonzero_pairs": nonzero,
            "median_difference": float(np.median(x - y)),
            "rank_biserial": rank_biserial(x, y),
        })
    for result, adjusted in zip(results, holm_adjust([r["p_value"] for r in results])):
        result["p_holm"] = adjusted
        result["significant"] = bool(adjusted < alpha)
    return results


def paired_error_test(errors_a: Sequence[float], errors_b: Sequence[float],
                      alpha: float = 0.05) -> Dict:
    """Two-sided Wilcoxon signed-rank test on paired absolute errors of two forecasts
    (e.g. one pair per forecast day). lower_error names the method with the lower median
    error when the test is significant, otherwise None."""
    a = np.abs(np.asarray(errors_a, dtype=float))
    b = np.abs(np.asarray(errors_b, dtype=float))
    nonzero = int(np.count_nonzero(a - b))
    if nonzero == 0:
        p_value = 1.0
    else:
        p_value = float(stats.wilcoxon(a, b, zero_method="wilcox",
                                       alternative="two-sided").pvalue)
    median_diff = float(np.median(a - b))
    significant = bool(p_value < alpha)
    lower = None
    if significant and median_diff != 0:
        lower = "a" if median_diff < 0 else "b"
    return {"test": "wilcoxon_signed_rank_abs_error", "n_pairs": int(a.size),
            "n_nonzero_pairs": nonzero, "p_value": p_value, "alpha": alpha,
            "median_difference_a_minus_b": median_diff, "rank_biserial": rank_biserial(a, b),
            "significant": significant, "lower_error": lower}


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool], alpha: float = 0.05) -> Dict:
    """Exact McNemar test on paired correct/incorrect outcomes."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    discordant = only_a + only_b
    p_value = 1.0 if discordant == 0 else float(
        stats.binomtest(only_a, discordant, 0.5, alternative="two-sided").pvalue)
    return {"test": "mcnemar_exact", "only_a_correct": only_a, "only_b_correct": only_b,
            "accuracy_a": float(a.mean()), "accuracy_b": float(b.mean()),
            "p_value": p_value, "alpha": alpha, "significant": bool(p_value < alpha)}


def bootstrap_ci(differences: Sequence[float], n_resamples: int = 10000,
                 confidence: float = 0.95, seed: int = 0) -> Dict:
    """Percentile bootstrap CI for the sum of paired differences (resampling objects)."""
    d = np.asarray(differences, dtype=float)
    rng = np.random.default_rng(seed)
    totals = np.empty(n_resamples)
    for i in range(n_resamples):
        totals[i] = d[rng.integers(0, d.size, d.size)].sum()
    tail = (1 - confidence) / 2 * 100
    return {"total": float(d.sum()), "ci_low": float(np.percentile(totals, tail)),
            "ci_high": float(np.percentile(totals, 100 - tail)),
            "confidence": confidence, "n_resamples": n_resamples}


def head_to_head(arm: str, other: str, regret_arm: Sequence[float], regret_other: Sequence[float],
                 correct_arm: Sequence[bool], correct_other: Sequence[bool],
                 cost_arm: Sequence[float], cost_other: Sequence[float], alpha: float = 0.05,
                 n_resamples: int = 10000, seed: int = 0) -> Dict:
    """
    Compare `arm` with one `other` arm on the same objects, with the test structure of
    hypotheses A to C: two-sided Wilcoxon signed-rank on per-object regret with the
    matched-pairs rank-biserial effect size, exact McNemar on correctness, and a bootstrap
    CI on the total saving (cost of `other` minus cost of `arm`; positive: `arm` is cheaper).
    This is its own test family of one comparison, so the Holm-adjusted p equals the
    unadjusted p, and the A/B family (Friedman and Holm over Lifecycle, Intelligent-Tiering
    and the recommender) is not changed.
    """
    regret_arm = np.asarray(regret_arm, dtype=float)
    regret_other = np.asarray(regret_other, dtype=float)
    wilcoxon = pairwise_wilcoxon_holm({arm: regret_arm, other: regret_other}, alpha)[0]
    lower = bool(regret_arm.sum() < regret_other.sum())
    return {
        "arm": arm,
        "against": other,
        "wilcoxon_regret": wilcoxon,
        "mcnemar": mcnemar_exact(correct_arm, correct_other, alpha),
        "bootstrap_saving": bootstrap_ci(np.asarray(cost_other, dtype=float)
                                         - np.asarray(cost_arm, dtype=float), n_resamples, seed=seed),
        "total_regret_usd": {arm: float(regret_arm.sum()), other: float(regret_other.sum())},
        "arm_lower_regret": lower,
        "arm_significantly_lower_regret": bool(wilcoxon["significant"] and lower),
    }
