"""Integration tests: full simulated study on the pilot config."""

import numpy as np
import pytest
from pathlib import Path

from analysis.statistics import pairwise_wilcoxon_holm
from src.recommendation.pricing_rule import PricingRuleRecommender
from src.runner.experiment import ExperimentRunner
from src.simulator.cost_engine import STANDARD, STANDARD_IA, hindsight_oracle

PILOT = str(Path(__file__).parent.parent / "configs" / "pilot.yaml")


@pytest.fixture(scope="module")
def results():
    return ExperimentRunner(PILOT).run()


def test_runner_initialization():
    runner = ExperimentRunner(PILOT)
    assert runner.experiment_name == "pilot"
    assert runner.decision_day < runner.window_days


def test_cohorts_have_distinct_seeds():
    cohorts = ExperimentRunner(PILOT).generate_cohorts()
    seeds = [c.params["seed"] for c in cohorts.values()]
    assert len(set(seeds)) == len(seeds)
    assert {"train", "holdout_h1", "holdout_h2"} <= set(cohorts)


def test_all_cohorts_and_arms_reported(results):
    assert set(results["primary"]["cohorts"]) == {"test_development", "holdout_h1", "holdout_h2"}
    for res in results["primary"]["cohorts"].values():
        assert set(res["arms"]) == {"always_standard", "always_standard_ia", "lifecycle",
                                    "intelligent_tiering", "pricing_rule", "recommender",
                                    "recommender_ablation"}
        assert "friedman_regret" in res["statistics"]
        assert set(res["statistics"]["mcnemar"]) == {
            "recommender_vs_always_standard", "recommender_vs_always_standard_ia",
            "recommender_vs_pricing_rule", "recommender_vs_recommender_ablation"}


def test_trivial_baselines_never_beat_the_oracle(results):
    for res in results["primary"]["cohorts"].values():
        assert res["arms"]["always_standard"]["total_regret_usd"] >= 0
        assert res["arms"]["always_standard_ia"]["total_regret_usd"] >= 0


def test_oracle_regret_is_zero():
    runner = ExperimentRunner(PILOT)
    cohort = runner.generate_cohorts()["holdout_h1"]
    oracle = hindsight_oracle(runner.engine, cohort)
    std = runner.engine.always(cohort, STANDARD)["total"]
    ia = runner.engine.always(cohort, STANDARD_IA)["total"]
    assert np.allclose(np.minimum(std, ia) - oracle["oracle_cost"], 0)


def test_leakage_check_reported(results):
    lc = results["primary"]["leakage_check"]
    assert 0 <= lc["shuffled_target_accuracy"] <= 1
    assert lc["majority_class_rate"] >= 0.5


def test_export_schedule():
    schedule = ExperimentRunner(PILOT).export_schedule("holdout_h1")
    assert schedule["window_days"] == 45
    assert len(schedule["objects"]) == 100
    assert all(len(o["daily_gets"]) == 45 for o in schedule["objects"])


def test_repeats_and_success_rule(results):
    assert results["seeds"] == [7, 8]
    for name, arms in results["repeat_summary"].items():
        assert 0 <= arms["success_rate"] <= 1
        assert arms["always_standard"]["mean_total_regret_usd"] >= 0
    overall = results["primary"]["overall_success"]
    won = sum(c["success"]["success"] for c in results["primary"]["cohorts"].values())
    assert overall["cohorts_won"] == won
    assert overall["success"] == (won >= 2)


def test_forecasting_reported(results):
    for res in results["primary"]["cohorts"].values():
        fc = res["forecasting_and_savings_estimate"]
        assert fc["horizon_days"] == 38
        for method in ("model", "naive"):
            assert fc[method]["daily_cost_mape"] >= 0
            assert fc[method]["forecast_total_cost_usd"] > 0


def test_cohort_success_rule():
    arms = {"recommender": {"total_regret_usd": 1.0}, "lifecycle": {"total_regret_usd": 2.0},
            "intelligent_tiering": {"total_regret_usd": 3.0}}
    pairwise = [{"arm_a": "lifecycle", "arm_b": "recommender", "significant": True},
                {"arm_a": "intelligent_tiering", "arm_b": "recommender", "significant": True}]
    assert ExperimentRunner.cohort_success(pairwise, arms)["success"]
    pairwise[1]["significant"] = False
    assert not ExperimentRunner.cohort_success(pairwise, arms)["success"]
    pairwise[1]["significant"] = True
    arms["recommender"]["total_regret_usd"] = 2.5  # significant but worse than Lifecycle
    assert not ExperimentRunner.cohort_success(pairwise, arms)["success"]


def test_hypothesis_d_reported(results):
    for name, res in results["primary"]["cohorts"].items():
        hd = res["statistics"]["hypothesis_d"]
        assert (hd["arm"], hd["against"]) == ("recommender", "pricing_rule")
        assert hd["total_regret_usd"]["pricing_rule"] == pytest.approx(
            res["arms"]["pricing_rule"]["total_regret_usd"])
        assert hd["mcnemar"]["p_value"] == res["statistics"]["mcnemar"][
            "recommender_vs_pricing_rule"]["p_value"]
        assert 0 <= results["repeat_summary"][name]["hypothesis_d"]["significant_rate"] <= 1


def test_hypothesis_d_does_not_change_hypotheses_a_and_b():
    """The A/B family is still Friedman + Holm over exactly Lifecycle, Intelligent-Tiering and
    the recommender: recomputing it without the pricing rule gives the same p-values."""
    runner = ExperimentRunner(PILOT)
    cohorts = runner.generate_cohorts()
    train = cohorts.pop("train")
    rec = runner.fit_recommender(train)
    abl = runner.fit_recommender(train, ablation=True)
    cohort = cohorts["holdout_h1"]
    res = runner.evaluate_cohort(cohort, rec, abl)
    st = res["statistics"]
    assert st["friedman_regret"]["arms"] == ["lifecycle", "intelligent_tiering", "recommender"]
    oracle = hindsight_oracle(runner.engine, cohort)["oracle_cost"]
    d = runner.decision_day
    regret = {"lifecycle": runner.engine.lifecycle(cohort, runner.lifecycle_days)["total"] - oracle,
              "intelligent_tiering": runner.engine.intelligent_tiering(cohort)["total"] - oracle,
              "recommender": runner.engine.move_at(cohort, rec.recommend(cohort, d)["move"], d)["total"]
              - oracle}
    expected = {(t["arm_a"], t["arm_b"]): t["p_holm"] for t in pairwise_wilcoxon_holm(regret)}
    got = {(t["arm_a"], t["arm_b"]): t["p_holm"] for t in st["pairwise_wilcoxon_regret"]}
    assert got == pytest.approx(expected)
    rule = PricingRuleRecommender(runner.pricing).recommend(cohort, d)
    assert res["arms"]["pricing_rule"]["total_cost_usd"] == pytest.approx(
        runner.engine.move_at(cohort, rule["move"], d)["total"].sum())


def test_threshold_sweep_reproduces_the_study_at_one_half():
    """At the frozen threshold 0.5 the exploratory sweep must give the study's own decisions."""
    from src.runner.sensitivity import threshold_decisions, threshold_sweep

    runner = ExperimentRunner(PILOT)
    cohorts = runner.generate_cohorts()
    train = cohorts.pop("train")
    rec = runner.fit_recommender(train)
    for cohort in cohorts.values():
        score = rec.score(cohort, runner.decision_day)
        same = threshold_decisions(runner, cohort, score, 0.5)
        assert (same == rec.recommend(cohort, runner.decision_day)["move"]).all()
        assert threshold_decisions(runner, cohort, score, 0.3).sum() >= same.sum()

    study = ExperimentRunner(PILOT).run()
    sweep = threshold_sweep(PILOT, thresholds=[0.5])
    for name, rows in sweep["summary"].items():
        assert rows["0.5"]["mean_total_regret_usd"] == pytest.approx(
            study["repeat_summary"][name]["recommender"]["mean_total_regret_usd"])
        assert rows["0.5"]["seeds_meeting_success_rule"] == round(
            study["repeat_summary"][name]["success_rate"] * len(study["seeds"]))
