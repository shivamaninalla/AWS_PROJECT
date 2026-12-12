"""
Sensitivity of the simulation result to the settings that are assumptions rather than
values taken from a published source (object size, H1 peak rate, share of H1 objects
never read). One setting changes at a time; everything else stays as in the config.

Threshold sensitivity (exploratory, added 17 October 2026 after supervisor feedback): the
classifier moves an object when P(Standard-IA) > 0.5. threshold_sweep() re-applies the same
trained models' scores with other thresholds on the simulated test cohorts of every seed.
The frozen study and the live run keep 0.5; this only shows how much the result depends on
that choice. At 0.5 the sweep reproduces the main study.

Usage:
  python -m src.runner.sensitivity --config configs/study.yaml --output results/simulation/sensitivity.json
  python -m src.runner.sensitivity --config configs/study.yaml --only-thresholds \
      --threshold-output results/simulation/threshold_sensitivity.json
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from analysis.statistics import head_to_head, pairwise_wilcoxon_holm
from src.recommendation.pricing_rule import PricingRuleRecommender, decision_economics
from src.runner.experiment import TRAIN_COHORT, ExperimentRunner
from src.simulator.cost_engine import STANDARD, STANDARD_IA, hindsight_oracle

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]

VARIATIONS = {
    "sizes.median_mb": [1.0, 4.0, 16.0],
    "cohorts.holdout_h1.params.max_initial_rate": [5.0, 20.0, 50.0],
    "cohorts.holdout_h1.params.never_accessed_fraction": [0.0, 0.2],
}


def set_path(config: dict, dotted: str, value) -> None:
    *parents, leaf = dotted.split(".")
    node = config
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = value


def run(config_path: str) -> dict:
    base = ExperimentRunner(config_path)
    out = {"seed": base.base_seed, "variations": []}
    for setting, values in VARIATIONS.items():
        for value in values:
            runner = ExperimentRunner(config_path)
            runner.config = copy.deepcopy(base.config)
            set_path(runner.config, setting, value)
            result = runner.run_once(base.base_seed)
            out["variations"].append({
                "setting": setting, "value": value,
                "cohorts": {name: {"total_regret_usd": {arm: a["total_regret_usd"]
                                                        for arm, a in c["arms"].items()},
                                   "success": c["success"]["success"]}
                            for name, c in result["cohorts"].items()},
            })
    return out


def threshold_decisions(runner: ExperimentRunner, cohort, score: np.ndarray,
                        threshold: float) -> np.ndarray:
    """The classifier rule of MLRecommender with another threshold: move when a saving is
    possible under the price list and P(Standard-IA) > threshold."""
    econ = decision_economics(runner.pricing, cohort, runner.decision_day, runner.end_of_window)
    return (econ["saving_if_cold"] > 0) & (score > threshold)


def threshold_sweep(config_path: str, thresholds=THRESHOLDS) -> dict:
    """Success rule, regret, moves and hypothesis D for each threshold, per seed and cohort."""
    base = ExperimentRunner(config_path)
    seeds = [base.base_seed + k for k in range(base.repeats)]
    per_seed = []
    for seed in seeds:
        runner = ExperimentRunner(config_path)
        runner.seed = seed
        runner.results = {"seed": seed}
        cohorts = runner.generate_cohorts()
        train = cohorts.pop(TRAIN_COHORT)
        recommender = runner.fit_recommender(train)
        d = runner.decision_day
        seed_out = {"seed": seed, "cohorts": {}}
        for name, cohort in cohorts.items():
            oracle = hindsight_oracle(runner.engine, cohort)
            score = recommender.score(cohort, d)
            lc = runner.engine.lifecycle(cohort, runner.lifecycle_days)["total"]
            it = runner.engine.intelligent_tiering(cohort)["total"]
            rule = PricingRuleRecommender(runner.pricing, runner.end_of_window).recommend(cohort, d)
            rule_cost = runner.engine.move_at(cohort, rule["move"], d)["total"]
            rule_correct = rule["recommended_class"] == oracle["oracle_class"]
            rows = {}
            for t in thresholds:
                move = threshold_decisions(runner, cohort, score, t)
                cost = runner.engine.move_at(cohort, move, d)["total"]
                regret = {"lifecycle": lc - oracle["oracle_cost"],
                          "intelligent_tiering": it - oracle["oracle_cost"],
                          "recommender": cost - oracle["oracle_cost"]}
                tests = pairwise_wilcoxon_holm(regret, runner.alpha)
                beats = {}
                for b in ("lifecycle", "intelligent_tiering"):
                    test = next(x for x in tests if {x["arm_a"], x["arm_b"]} == {b, "recommender"})
                    beats[b] = bool(test["significant"]
                                    and regret["recommender"].sum() < regret[b].sum())
                correct = np.where(move, STANDARD_IA, STANDARD) == oracle["oracle_class"]
                hd = head_to_head("recommender", "pricing_rule", regret["recommender"],
                                  rule_cost - oracle["oracle_cost"], correct, rule_correct, cost,
                                  rule_cost, runner.alpha, n_resamples=1000, seed=seed)
                rows[str(t)] = {
                    "moved_share": float(move.mean()),
                    "accuracy_vs_oracle": float(correct.mean()),
                    "total_regret_usd": float(regret["recommender"].sum()),
                    "success": all(beats.values()),
                    "beats": beats,
                    "recommender_significantly_lower_than_pricing_rule":
                        hd["arm_significantly_lower_regret"],
                    "pricing_rule_significantly_lower":
                        bool(hd["wilcoxon_regret"]["significant"] and not hd["arm_lower_regret"]),
                }
            seed_out["cohorts"][name] = {
                "lifecycle_regret_usd": float((lc - oracle["oracle_cost"]).sum()),
                "intelligent_tiering_regret_usd": float((it - oracle["oracle_cost"]).sum()),
                "pricing_rule_regret_usd": float((rule_cost - oracle["oracle_cost"]).sum()),
                "thresholds": rows}
        per_seed.append(seed_out)

    summary = {}
    for name in per_seed[0]["cohorts"]:
        summary[name] = {}
        for t in thresholds:
            rows = [s["cohorts"][name]["thresholds"][str(t)] for s in per_seed]
            summary[name][str(t)] = {
                "mean_total_regret_usd": float(np.mean([r["total_regret_usd"] for r in rows])),
                "mean_moved_share": float(np.mean([r["moved_share"] for r in rows])),
                "mean_accuracy_vs_oracle": float(np.mean([r["accuracy_vs_oracle"] for r in rows])),
                "seeds_meeting_success_rule": int(sum(r["success"] for r in rows)),
                "seeds_recommender_lower_than_pricing_rule": int(
                    sum(r["recommender_significantly_lower_than_pricing_rule"] for r in rows)),
                "seeds_pricing_rule_lower": int(sum(r["pricing_rule_significantly_lower"] for r in rows)),
            }
        summary[name]["mean_pricing_rule_regret_usd"] = float(np.mean(
            [s["cohorts"][name]["pricing_rule_regret_usd"] for s in per_seed]))
        summary[name]["mean_intelligent_tiering_regret_usd"] = float(np.mean(
            [s["cohorts"][name]["intelligent_tiering_regret_usd"] for s in per_seed]))
    return {"status": "exploratory: the frozen study and the live run use 0.5",
            "thresholds": thresholds, "seeds": seeds, "summary": summary, "per_seed": per_seed}


def main():
    parser = argparse.ArgumentParser(description="Sensitivity of the simulation to assumed settings")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", help="sensitivity.json (assumed settings)")
    parser.add_argument("--threshold-output", help="threshold_sensitivity.json (classifier threshold)")
    parser.add_argument("--only-thresholds", action="store_true",
                        help="run only the threshold sweep")
    args = parser.parse_args()
    if not args.only_thresholds:
        if not args.output:
            parser.error("--output is required unless --only-thresholds is given")
        result = run(args.config)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2))
        for v in result["variations"]:
            wins = {n: c["success"] for n, c in v["cohorts"].items()}
            print(f"{v['setting']} = {v['value']}: success per cohort {wins}")
    if args.threshold_output:
        sweep = threshold_sweep(args.config)
        Path(args.threshold_output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.threshold_output).write_text(json.dumps(sweep, indent=2))
        for name, rows in sweep["summary"].items():
            print(name)
            for t in sweep["thresholds"]:
                r = rows[str(t)]
                print(f"  threshold {t}: regret {r['mean_total_regret_usd']:.4f}, moved "
                      f"{r['mean_moved_share']:.1%}, success seeds {r['seeds_meeting_success_rule']}")


if __name__ == "__main__":
    main()
