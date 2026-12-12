#!/usr/bin/env python3
"""
Simulation experiment for the Standard vs Standard-IA recommendation study.
Student: Varun Gampa (23398639)

Pipeline:
1. Generate a training cohort (development process) and evaluation cohorts:
   an in-distribution test cohort and holdouts H1 (age-decay) and H2 (bursty).
2. Label the training cohort with the hindsight oracle and fit the recommender
   (primary model) and the other model type (ablation arm).
3. Leakage check: refit on shuffled targets; accuracy should fall to the base rate.
4. For every evaluation cohort, cost each arm over the window on the simulated
   clock, compute regret against the oracle, and run the statistical tests.

Usage:
  python src/runner/experiment.py --config configs/study.yaml --output results/data/study.json
  python src/runner/experiment.py --config configs/study.yaml --export-schedule holdout_h1 \
      --output results/data/h1_schedule.json
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from analysis.statistics import (bootstrap_ci, friedman, head_to_head,  # noqa: E402
                                 mcnemar_exact, pairwise_wilcoxon_holm)
from src.forecasting.cost_forecast import CostForecaster  # noqa: E402
from src.pricing.s3_pricing import S3Pricing  # noqa: E402
from src.recommendation.ml_recommender import MLRecommender  # noqa: E402
from src.recommendation.pricing_rule import PricingRuleRecommender  # noqa: E402
from src.simulator.arrival_processes import Cohort, generate_cohort  # noqa: E402
from src.simulator.cost_engine import (STANDARD, STANDARD_IA, CostEngine,  # noqa: E402
                                       hindsight_oracle)

TRAIN_COHORT = "train"
CLASS_ARMS = ["always_standard", "always_standard_ia", "pricing_rule", "recommender",
              "recommender_ablation"]


class ExperimentRunner:
    """Runs the simulated study from one YAML config."""

    def __init__(self, config_path: str):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.experiment_name = self.config["experiment"]["name"]
        self.base_seed = int(self.config["experiment"].get("seed", 42))
        self.seed = self.base_seed
        self.repeats = int(self.config["experiment"].get("repeats", 1))
        self.window_days = int(self.config["window_days"])
        self.decision_day = int(self.config["decision_day"])
        self.lifecycle_days = int(self.config.get("lifecycle_transition_days", 30))
        self.end_of_window = self.config.get("end_of_window", "retain")
        self.stats_config = self.config.get("statistics", {})
        self.alpha = float(self.stats_config.get("alpha", 0.05))

        self.pricing = S3Pricing()
        self.engine = CostEngine(self.pricing, self.end_of_window)
        self.results = {}

    def generate_cohorts(self) -> Dict[str, Cohort]:
        """Every cohort gets its own seed so no two cohorts share random draws."""
        cohorts = {}
        for i, (name, block) in enumerate(self.config["cohorts"].items()):
            block = {"sizes": self.config.get("sizes", {}), **block}
            cohorts[name] = generate_cohort(name, block, self.window_days,
                                            seed=self.seed + 1000 * (i + 1))
        return cohorts

    def recommender_config(self, ablation: bool = False) -> Dict:
        """Config of the primary model, or of the other model type for the ablation arm."""
        config = dict(self.config.get("recommender", {}))
        primary = config.get("model", "classifier")
        if ablation:
            config["model"] = "count" if primary == "classifier" else "classifier"
        else:
            config["model"] = primary
        return config

    def fit_recommender(self, train: Cohort, ablation: bool = False,
                        shuffle_targets: bool = False) -> MLRecommender:
        labels = hindsight_oracle(self.engine, train)["oracle_class"]
        recommender = MLRecommender(self.recommender_config(ablation), self.pricing,
                                    self.end_of_window, seed=self.seed)
        info = recommender.fit(train, labels, self.decision_day, shuffle_targets=shuffle_targets)
        if not shuffle_targets:
            key = "training_ablation" if ablation else "training"
            self.results[key] = {"cohort": train.name, **info}
        return recommender

    def leakage_check(self, train: Cohort, test: Cohort) -> Dict:
        """Model refitted on shuffled targets: accuracy should fall to about the majority rate."""
        shuffled = self.fit_recommender(train, shuffle_targets=True)
        oracle = hindsight_oracle(self.engine, test)["oracle_class"]
        predicted = shuffled.recommend(test, self.decision_day)["recommended_class"]
        majority = max((oracle == STANDARD).mean(), (oracle == STANDARD_IA).mean())
        result = {"test_cohort": test.name,
                  "shuffled_target_accuracy": float((predicted == oracle).mean()),
                  "majority_class_rate": float(majority)}
        self.results["leakage_check"] = result
        return result

    def evaluate_cohort(self, cohort: Cohort, recommender: MLRecommender,
                        ablation: MLRecommender) -> Dict:
        """Cost every arm on one cohort and run the paired tests."""
        oracle = hindsight_oracle(self.engine, cohort)
        rule = PricingRuleRecommender(self.pricing, self.end_of_window).recommend(
            cohort, self.decision_day)
        rec = recommender.recommend(cohort, self.decision_day)
        alt = ablation.recommend(cohort, self.decision_day)

        costs = {
            "always_standard": self.engine.always(cohort, STANDARD),
            "always_standard_ia": self.engine.always(cohort, STANDARD_IA),
            "lifecycle": self.engine.lifecycle(cohort, self.lifecycle_days),
            "intelligent_tiering": self.engine.intelligent_tiering(cohort),
            "pricing_rule": self.engine.move_at(cohort, rule["move"], self.decision_day),
            "recommender": self.engine.move_at(cohort, rec["move"], self.decision_day),
            "recommender_ablation": self.engine.move_at(cohort, alt["move"], self.decision_day),
        }
        regret = {arm: c["total"] - oracle["oracle_cost"] for arm, c in costs.items()}
        chosen = {
            "always_standard": np.full(cohort.n_objects, STANDARD),
            "always_standard_ia": np.full(cohort.n_objects, STANDARD_IA),
            "pricing_rule": rule["recommended_class"],
            "recommender": rec["recommended_class"],
            "recommender_ablation": alt["recommended_class"],
        }
        correct = {arm: chosen[arm] == oracle["oracle_class"] for arm in CLASS_ARMS}

        arms = {}
        for arm, c in costs.items():
            arms[arm] = {
                "total_cost_usd": float(c["total"].sum()),
                "cost_items_usd": {k: float(v.sum()) for k, v in c.items() if k != "total"},
                "total_regret_usd": float(regret[arm].sum()),
                "mean_regret_usd": float(regret[arm].mean()),
            }
            if arm in correct:
                arms[arm]["accuracy_vs_oracle"] = float(correct[arm].mean())

        friedman_arms = self.stats_config.get(
            "friedman_arms", ["lifecycle", "intelligent_tiering", "recommender"])
        comparison = {arm: regret[arm] for arm in friedman_arms}
        n_boot = int(self.stats_config.get("bootstrap_resamples", 10000))
        savings = {
            f"recommender_vs_{base}": bootstrap_ci(
                costs[base]["total"] - costs["recommender"]["total"], n_boot, seed=self.seed)
            for base in ["lifecycle", "intelligent_tiering", "always_standard"]
        }
        it_tiers = self.engine.intelligent_tiering_tiers(cohort)
        count_model = recommender if recommender.model_type == "count" else ablation
        forecasting = CostForecaster(self.engine, count_model, self.alpha).evaluate(
            cohort, rec["move"], self.decision_day)
        pairwise = pairwise_wilcoxon_holm(comparison, self.alpha)

        return {
            "cohort": cohort.name,
            "process": cohort.process,
            "n_objects": cohort.n_objects,
            "oracle": {
                "share_standard_ia": float((oracle["oracle_class"] == STANDARD_IA).mean()),
                "total_cost_usd": float(oracle["oracle_cost"].sum()),
            },
            "arms": arms,
            "recommender_model": recommender.model_type,
            "recommender_ablation_model": ablation.model_type,
            "recommender_moved_share": float(rec["move"].mean()),
            "intelligent_tiering_objects_reaching_infrequent": int(it_tiers.any(axis=1).sum()),
            "statistics": {
                "friedman_regret": friedman(comparison, self.alpha),
                "pairwise_wilcoxon_regret": pairwise,
                "mcnemar": {
                    f"recommender_vs_{other}": mcnemar_exact(
                        correct["recommender"], correct[other], self.alpha)
                    for other in ["always_standard", "always_standard_ia", "pricing_rule",
                                  "recommender_ablation"]
                },
                "bootstrap_savings": savings,
                # Hypothesis D, added on 17 October 2026 after supervisor feedback and before
                # any live result: the recommender against the pricing rule. A separate test
                # family, so the Friedman/Holm results of hypotheses A and B are unchanged.
                "hypothesis_d": head_to_head(
                    "recommender", "pricing_rule", regret["recommender"], regret["pricing_rule"],
                    correct["recommender"], correct["pricing_rule"],
                    costs["recommender"]["total"], costs["pricing_rule"]["total"],
                    self.alpha, n_boot, self.seed),
            },
            "forecasting_and_savings_estimate": forecasting,
            "success": self.cohort_success(pairwise, arms),
        }

    @staticmethod
    def cohort_success(pairwise, arms: Dict) -> Dict:
        """
        CA2 success rule, per cohort: the recommender has significantly lower
        regret (Holm-corrected Wilcoxon) than BOTH Lifecycle and Intelligent-Tiering.
        """
        beats = {}
        for base in ("lifecycle", "intelligent_tiering"):
            test = next((t for t in pairwise if {t["arm_a"], t["arm_b"]} == {base, "recommender"}),
                        None)
            lower = arms["recommender"]["total_regret_usd"] < arms[base]["total_regret_usd"]
            beats[base] = bool(test is not None and test["significant"] and lower)
        return {"beats": beats, "success": all(beats.values())}

    def run_once(self, seed: int) -> Dict:
        """Full pipeline for one seed: generate, train, leakage check, evaluate."""
        self.seed = seed
        self.results = {"seed": seed}
        cohorts = self.generate_cohorts()
        if TRAIN_COHORT not in cohorts:
            raise ValueError(f"Config must define a '{TRAIN_COHORT}' cohort")
        train = cohorts.pop(TRAIN_COHORT)

        recommender = self.fit_recommender(train)
        ablation = self.fit_recommender(train, ablation=True)
        if cohorts:
            self.leakage_check(train, next(iter(cohorts.values())))

        self.results["cohorts"] = {name: self.evaluate_cohort(cohort, recommender, ablation)
                                   for name, cohort in cohorts.items()}
        wins = sum(c["success"]["success"] for c in self.results["cohorts"].values())
        self.results["overall_success"] = {
            "rule": "recommender significantly beats Lifecycle and Intelligent-Tiering "
                    "on at least 2 of 3 evaluation cohorts (CA2)",
            "cohorts_won": int(wins),
            "success": bool(wins >= 2),
        }
        return self.results

    def run(self) -> Dict:
        """Run the pipeline for `repeats` consecutive seeds; the first seed is reported in full."""
        print(f"\n{'=' * 60}\nS3 storage-class study - {self.experiment_name}\n{'=' * 60}")
        runs = []
        for k in range(self.repeats):
            seed = self.base_seed + k
            print(f"Seed {seed} ({k + 1}/{self.repeats})...")
            runs.append(self.run_once(seed))

        summary = {}
        for name in runs[0]["cohorts"]:
            summary[name] = {}
            for arm in runs[0]["cohorts"][name]["arms"]:
                regrets = np.array([r["cohorts"][name]["arms"][arm]["total_regret_usd"]
                                    for r in runs])
                summary[name][arm] = {"mean_total_regret_usd": float(regrets.mean()),
                                      "sd_total_regret_usd": float(regrets.std(ddof=1))
                                      if len(regrets) > 1 else 0.0}
            summary[name]["success_rate"] = float(np.mean(
                [r["cohorts"][name]["success"]["success"] for r in runs]))
            hd = [r["cohorts"][name]["statistics"]["hypothesis_d"] for r in runs]
            summary[name]["hypothesis_d"] = {
                "recommender_significantly_lower_rate": float(np.mean(
                    [h["arm_significantly_lower_regret"] for h in hd])),
                "pricing_rule_significantly_lower_rate": float(np.mean(
                    [h["wilcoxon_regret"]["significant"] and not h["arm_lower_regret"] for h in hd])),
                "significant_rate": float(np.mean([h["wilcoxon_regret"]["significant"] for h in hd])),
            }
            summary[name]["forecast_model_significantly_better_rate"] = float(np.mean(
                [r["cohorts"][name]["forecasting_and_savings_estimate"]
                 ["model_significantly_better_than_naive"] for r in runs]))
            summary[name]["forecast_naive_significantly_better_rate"] = float(np.mean(
                [r["cohorts"][name]["forecasting_and_savings_estimate"]["daily_abs_error_test"]
                 ["lower_error"] == "naive" for r in runs]))
        self.results = {
            "experiment": self.config["experiment"],
            "timestamp": datetime.now().isoformat(),
            "config": self.config,
            "seeds": [r["seed"] for r in runs],
            "primary": runs[0],
            "repeat_summary": summary,
            "overall_success_rate": float(np.mean([r["overall_success"]["success"] for r in runs])),
            "per_seed_overall_success": [r["overall_success"] for r in runs],
        }
        return self.results

    def export_schedule(self, cohort_name: str) -> Dict:
        """Daily GET schedule of one cohort (input for the live access job)."""
        cohort = self.generate_cohorts()[cohort_name]
        return {"cohort": cohort.name, "process": cohort.process,
                "window_days": cohort.window_days, "decision_day": self.decision_day,
                "objects": cohort.to_records()}

    def save_results(self, output_path: str, payload: Dict = None):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(self.results if payload is None else payload, f, indent=2)
        print(f"Results saved to: {output_path}")


def print_summary(results: Dict):
    primary = results["primary"]
    print(f"\nDetailed results for seed {primary['seed']}:")
    for name, res in primary["cohorts"].items():
        print(f"\n=== {name} ({res['process']}) - oracle picks IA for "
              f"{res['oracle']['share_standard_ia']:.1%} of objects ===")
        print(f"{'arm':<22}{'total $':>12}{'regret $':>12}{'accuracy':>10}")
        for arm, a in res["arms"].items():
            acc = f"{a['accuracy_vs_oracle']:.1%}" if "accuracy_vs_oracle" in a else "-"
            print(f"{arm:<22}{a['total_cost_usd']:>12.4f}{a['total_regret_usd']:>12.4f}{acc:>10}")
        fr = res["statistics"]["friedman_regret"]
        fc = res["forecasting_and_savings_estimate"]
        print(f"Friedman p = {fr['p_value']:.4g}; success vs both AWS baselines: "
              f"{res['success']['success']}")
        hd = res["statistics"]["hypothesis_d"]
        print(f"Hypothesis D (recommender vs pricing rule): Wilcoxon p = "
              f"{hd['wilcoxon_regret']['p_value']:.4g}, McNemar p = {hd['mcnemar']['p_value']:.4g}, "
              f"recommender significantly lower regret: {hd['arm_significantly_lower_regret']}")
        print(f"Forecast MAPE model {fc['model']['daily_cost_mape']:.2f}% vs naive "
              f"{fc['naive']['daily_cost_mape']:.2f}%; estimated saving "
              f"${fc['model']['estimated_saving_usd']:.4f} vs realised "
              f"${fc['realised_saving_usd']:.4f}")
    lc = primary["leakage_check"]
    print(f"\nLeakage check: shuffled-target accuracy {lc['shuffled_target_accuracy']:.1%} "
          f"vs majority rate {lc['majority_class_rate']:.1%}")
    print(f"\nAcross {len(results['seeds'])} seeds (mean +/- sd of total regret, $):")
    for name, arms in results["repeat_summary"].items():
        print(f"  {name} (success rate {arms['success_rate']:.0%}):")
        for arm, v in arms.items():
            if isinstance(v, dict) and "mean_total_regret_usd" in v:
                print(f"    {arm:<22}{v['mean_total_regret_usd']:.4f} +/- "
                      f"{v['sd_total_regret_usd']:.4f}")
    print(f"Overall CA2 success rate (>= 2 of 3 cohorts): {results['overall_success_rate']:.0%}")


def main():
    parser = argparse.ArgumentParser(description="Run the S3 storage-class simulation study")
    parser.add_argument("--config", required=True, help="Path to experiment YAML")
    parser.add_argument("--output", required=True, help="Path to save results JSON")
    parser.add_argument("--export-schedule", metavar="COHORT",
                        help="Write the daily GET schedule of COHORT instead of running")
    parser.add_argument("--check-reproducible", action="store_true",
                        help="Run the study a second time from scratch and record whether every "
                             "result is identical (written next to --output)")
    args = parser.parse_args()

    runner = ExperimentRunner(args.config)
    if args.export_schedule:
        runner.save_results(args.output, runner.export_schedule(args.export_schedule))
        return
    results = runner.run()
    runner.save_results(args.output)
    print_summary(results)
    if args.check_reproducible:
        second = ExperimentRunner(args.config).run()
        check = reproducibility_check(results, second)
        path = Path(args.output).with_name(Path(args.output).stem + "_reproducibility.json")
        path.write_text(json.dumps(check, indent=2))
        print(f"\nReproducibility: identical = {check['identical']} ({path})")


def reproducibility_check(first: Dict, second: Dict) -> Dict:
    """Compare two independent runs, ignoring only the wall-clock timestamp."""
    import hashlib

    def digest(results):
        payload = {k: v for k, v in results.items() if k != "timestamp"}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    a, b = digest(first), digest(second)
    return {"identical": a == b, "sha256_first": a, "sha256_second": b,
            "compared": "all results except the 'timestamp' field"}


if __name__ == "__main__":
    main()
