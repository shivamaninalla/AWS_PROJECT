"""Tests for analysis/statistics.py."""
import numpy as np
import pytest

from analysis.statistics import (bootstrap_ci, friedman, head_to_head, holm_adjust,
                                 mcnemar_exact, paired_error_test,
                                 pairwise_wilcoxon_holm, rank_biserial)


def test_friedman_detects_shift_and_needs_three_arms():
    rng = np.random.default_rng(0)
    base = rng.normal(size=60)
    r = friedman({"a": base, "b": base + 1.0, "c": base + 2.0})
    assert r["significant"]
    with pytest.raises(ValueError):
        friedman({"a": base, "b": base})


def test_friedman_identical_arms():
    x = np.ones(10)
    assert friedman({"a": x, "b": x, "c": x})["p_value"] == 1.0


def test_holm_adjust_known_values():
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_rank_biserial_extremes():
    assert rank_biserial([2, 3, 4], [1, 1, 1]) == 1.0
    assert rank_biserial([1, 1, 1], [2, 3, 4]) == -1.0
    assert rank_biserial([1, 2], [1, 2]) == 0.0


def test_pairwise_wilcoxon_holm():
    rng = np.random.default_rng(1)
    base = rng.normal(size=50)
    results = pairwise_wilcoxon_holm({"a": base, "b": base + 1.0, "c": base})
    by_pair = {(r["arm_a"], r["arm_b"]): r for r in results}
    assert by_pair[("a", "b")]["significant"]
    assert by_pair[("a", "c")]["p_holm"] == 1.0  # identical arms
    assert all(r["p_holm"] >= r["p_value"] for r in results)


def test_mcnemar_counts_discordant_pairs():
    a = [True] * 20 + [False] * 2 + [True] * 10
    b = [False] * 20 + [True] * 2 + [True] * 10
    r = mcnemar_exact(a, b)
    assert (r["only_a_correct"], r["only_b_correct"]) == (20, 2)
    assert r["significant"]
    assert mcnemar_exact(a, a)["p_value"] == 1.0


def test_bootstrap_ci_contains_total():
    d = np.random.default_rng(2).normal(1.0, 0.5, size=200)
    r = bootstrap_ci(d, n_resamples=2000, seed=0)
    assert r["ci_low"] < r["total"] < r["ci_high"]
    assert r["ci_low"] > 0


def test_paired_error_test_names_the_better_forecast():
    rng = np.random.default_rng(3)
    small = rng.normal(0, 1, size=40)
    large = small * 3 + 0.5
    r = paired_error_test(small, large)
    assert r["significant"] and r["lower_error"] == "a"
    same = paired_error_test(small, small)
    assert same["p_value"] == 1.0 and same["lower_error"] is None


def test_head_to_head_is_a_single_unadjusted_comparison():
    rng = np.random.default_rng(4)
    regret_rule = rng.gamma(2.0, 1.0, size=80)
    regret_rec = regret_rule * 0.6  # recommender always lower
    correct_rec = np.ones(80, dtype=bool)
    correct_rule = np.r_[np.ones(60, dtype=bool), np.zeros(20, dtype=bool)]
    r = head_to_head("recommender", "pricing_rule", regret_rec, regret_rule, correct_rec,
                     correct_rule, regret_rec + 1.0, regret_rule + 1.0, n_resamples=500)
    single = pairwise_wilcoxon_holm({"recommender": regret_rec, "pricing_rule": regret_rule})[0]
    assert r["wilcoxon_regret"]["p_holm"] == r["wilcoxon_regret"]["p_value"] == single["p_value"]
    assert r["arm_significantly_lower_regret"]
    assert r["bootstrap_saving"]["total"] > 0  # positive: recommender cheaper
    assert r["mcnemar"]["only_a_correct"] == 20
    same = head_to_head("recommender", "pricing_rule", regret_rule, regret_rule, correct_rule,
                        correct_rule, regret_rule, regret_rule, n_resamples=100)
    assert same["wilcoxon_regret"]["p_value"] == 1.0
    assert not same["arm_significantly_lower_regret"]
