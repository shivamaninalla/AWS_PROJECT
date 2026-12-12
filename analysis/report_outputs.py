"""
Tables, figures and number macros for the report, built only from stored results.

Every number in the Evaluation section comes from this script, so the report can be
regenerated from the raw evidence (senior-lessons checks 8 and 15):
- results/simulation/study_results.json and sensitivity.json (simulated);
- results/live/analysis/summary.json and data_quality.json (live, derived from observed
  usage), when the live analysis exists, plus the frozen plan in results/live/raw/plan/
  for the simulated cost of the same schedule.

A value that cannot be computed is written as N/A, never as 0. Live tables are written
only when the live analysis exists; otherwise a placeholder table says so.

Output: results/report/ - *.tex tables, values.tex (\\newcommand macros), *.png figures.

Usage:
  python -m analysis.report_outputs
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COHORTS = [
    ("test_development", "Development test"),
    ("holdout_h1", "Holdout H1"),
    ("holdout_h2", "Holdout H2"),
]
ARMS = [
    ("always_standard", "Always Standard"),
    ("always_standard_ia", "Always Standard-IA"),
    ("lifecycle", "Lifecycle"),
    ("intelligent_tiering", "Intelligent-Tiering"),
    ("pricing_rule", "Pricing rule"),
    ("recommender", "Recommender (classifier)"),
    ("recommender_ablation", "Ablation (count model)"),
]
CLASS_ARMS = [
    "always_standard",
    "always_standard_ia",
    "pricing_rule",
    "recommender",
    "recommender_ablation",
]
LIVE_ARMS = [
    ("lifecycle", "Lifecycle"),
    ("intelligent_tiering", "Intelligent-Tiering"),
    ("recommender", "Recommender"),
]
NA = "N/A"
SHORT_COHORT = {"test_development": "Dev.", "holdout_h1": "H1", "holdout_h2": "H2"}
SENSITIVITY_LABELS = {
    "sizes.median_mb": "Median object size (MB)",
    "cohorts.holdout_h1.params.max_initial_rate": "H1 maximum initial rate (GETs/day)",
    "cohorts.holdout_h1.params.never_accessed_fraction": "H1 share of never-read objects",
}


# --- formatting --------------------------------------------------------------------------------


def usd(x, digits=4):
    return NA if x is None else f"{x:.{digits}f}"


def pct(x, digits=1):
    return NA if x is None else f"{100 * x:.{digits}f}\\%"


def pval(p):
    if p is None:
        return NA
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def num(x, digits=2):
    return NA if x is None else f"{x:.{digits}f}"


def yes_no(b):
    return NA if b is None else ("Yes" if b else "No")


def table(caption, label, colspec, header, rows, note=None, size="\\small", fit=False):
    lines = [
        "\\begin{table}[!htb]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        size + ("\\setlength{\\tabcolsep}{3pt}" if size == "\\footnotesize" else ""),
        "\\resizebox{\\textwidth}{!}{%" if fit else "",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\hline",
        " & ".join(f"\\textbf{{{h}}}" for h in header) + " \\\\",
        "\\hline",
    ]
    lines += [" & ".join(str(c) for c in row) + " \\\\" for row in rows]
    lines.append("\\hline")
    lines.append("\\end{tabular}" + ("}" if fit else ""))
    if note:
        lines.append(f"\\par\\smallskip\\parbox{{0.95\\textwidth}}{{\\footnotesize {note}}}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


def pair(tests, arm, base):
    """Holm-corrected Wilcoxon result for (arm, base), with r_rb oriented so that a positive
    value means `base` has the higher regret (the arm is better)."""
    for t in tests:
        if {t["arm_a"], t["arm_b"]} == {arm, base}:
            r = t["rank_biserial"]
            if r is not None and t["arm_a"] == arm:
                r = -r
            return t["p_holm"], r, t["n_nonzero_pairs"]
    return None, None, None


TESTS_HEADER = [
    "Cohort",
    "Friedman $p$",
    "Against",
    "Holm $p$",
    "$r$",
    "Pairs",
    "Saving, US\\$ [95\\% CI]",
    "Success",
]


def tests_rows(groups):
    """Two rows per group (against Lifecycle and against Intelligent-Tiering).
    groups: (name, friedman, pairwise tests, bootstrap savings, success) or (name, None)."""
    rows = []
    for name, *g in groups:
        if not g or g[0] is None:
            rows.append([name, NA, NA, NA, NA, NA, NA, NA])
            continue
        friedman_res, tests, boot, success = g
        for i, (base, label) in enumerate((("lifecycle", "LC"), ("intelligent_tiering", "IT"))):
            p, r, n = pair(tests, "recommender", base)
            ci = boot[f"recommender_vs_{base}"]
            rows.append(
                [
                    name if i == 0 else "",
                    pval(friedman_res["p_value"]) if i == 0 else "",
                    label,
                    pval(p),
                    num(r),
                    NA if n is None else str(n),
                    f"{usd(ci['total'])} [{usd(ci['ci_low'])}, {usd(ci['ci_high'])}]",
                    yes_no(success) if i == 0 else "",
                ]
            )
    return rows


HYPD_HEADER = ["Cohort", "Wilcoxon $p$", "$r$", "Pairs", "McNemar $p$",
               "Saving, US\\$ [95\\% CI]", "Recommender lower"]


def hypothesis_d_rows(groups):
    """One row per (name, hypothesis_d result); (name, None) gives an N/A row.
    r is oriented so that a positive value means the recommender has the lower regret."""
    rows = []
    for name, hd in groups:
        if hd is None:
            rows.append([name] + [NA] * 6)
            continue
        _, r, n = pair([hd["wilcoxon_regret"]], "recommender", "pricing_rule")
        ci = hd["bootstrap_saving"]
        rows.append([name, pval(hd["wilcoxon_regret"]["p_value"]), num(r),
                     NA if n is None else str(n), pval(hd["mcnemar"]["p_value"]),
                     f"{usd(ci['total'], 5)} [{usd(ci['ci_low'], 5)}, {usd(ci['ci_high'], 5)}]",
                     yes_no(hd["arm_significantly_lower_regret"])])
    return rows


FORECAST_ERROR_HEADER = ["Cohort", "MAPE, model", "MAPE, naive", "MASE, model", "MASE, naive",
                         "$p$", "Lower"]
FORECAST_SAVING_HEADER = ["Cohort", "Saving est., model", "Saving est., naive", "Realised"]


def forecast_error_rows(groups):
    rows = []
    for name, f in groups:
        if f is None:
            rows.append([name] + [NA] * 6)
            continue
        t = f.get("daily_abs_error_test")
        rows.append([
            name,
            num(f["model"]["daily_cost_mape"], 1),
            num(f["naive"]["daily_cost_mape"], 1),
            num(f["model"].get("daily_cost_mase"), 2),
            num(f["naive"].get("daily_cost_mase"), 2),
            pval(t["p_value"]) if t else NA,
            (t["lower_error"] or "neither") if t else NA,
        ])
    return rows


def forecast_saving_rows(groups):
    rows = []
    for name, f in groups:
        if f is None:
            rows.append([name] + [NA] * 3)
            continue
        rows.append([
            name,
            usd(f["model"]["estimated_saving_usd"]),
            usd(f["naive"]["estimated_saving_usd"]),
            usd(f["realised_saving_usd"]),
        ])
    return rows


def forecast_tables(groups, seed_label, note, out_name, error_label, saving_label):
    """Two tables: daily-error scores, then estimated vs realised saving. Avoids one squeezed row."""
    return table(
        f"Cost forecast for days 7--44{seed_label}: MAPE of the daily cost (\\%, days with an "
        "actual cost of at least US\\$0.0001), MASE (scaled by the one-step naive error on "
        "days 1--6), Wilcoxon signed-rank $p$ on the paired daily absolute errors, and the "
        "method with the significantly lower error.",
        error_label,
        "@{}lrrrrll@{}",
        FORECAST_ERROR_HEADER,
        forecast_error_rows(groups),
        note=note,
        size="\\footnotesize",
    ) + table(
        f"Estimated saving of the recommendation against the realised saving (US\\$)"
        f"{seed_label}.",
        saving_label,
        "@{}lrrr@{}",
        FORECAST_SAVING_HEADER,
        forecast_saving_rows(groups),
        note=note,
        size="\\footnotesize",
    )


def lambda_time(q):
    durations = [d for d in q.get("lambda_duration_s_per_day", []) if d is not None]
    if not durations:
        return NA
    return f"{sum(durations):.0f} / {max(durations):.0f}"


# --- simulation --------------------------------------------------------------------------------


def simulation_outputs(study, sens, out, macros):
    seeds = study["seeds"]
    primary = study["primary"]
    rs = study["repeat_summary"]
    n_seeds = len(seeds)

    rows = []
    for arm, label in ARMS:
        row = [label]
        for c, _ in COHORTS:
            v = rs[c][arm]
            row.append(f"{usd(v['mean_total_regret_usd'])} $\\pm$ {usd(v['sd_total_regret_usd'])}")
        rows.append(row)
    rows.append(
        ["Seeds meeting success rule"]
        + [f"{round(rs[c]['success_rate'] * n_seeds)} of {n_seeds}" for c, _ in COHORTS]
    )
    (out / "sim_regret.tex").write_text(
        table(
            f"Simulated total cost regret (US\\$ per 1,000 objects over 45 days), mean $\\pm$ "
            f"standard deviation over {n_seeds} seeds ({seeds[0]}--{seeds[-1]}).",
            "tab:sim-regret",
            "@{}lrrr@{}",
            ["Arm"] + [n for _, n in COHORTS],
            rows,
            note="Simulated. Regret is the cost of an arm minus the cost of the class that was "
            "cheapest in hindsight, summed over the objects of the cohort.",
        )
    )

    groups = []
    for c, name in COHORTS:
        res = primary["cohorts"][c]
        st = res["statistics"]
        groups.append(
            (
                SHORT_COHORT[c],
                st["friedman_regret"],
                st["pairwise_wilcoxon_regret"],
                st["bootstrap_savings"],
                res["success"]["success"],
            )
        )
    (out / "sim_tests.tex").write_text(
        table(
            f"Tests on per-object regret of the recommender, seed {primary['seed']} (1,000 objects "
            "per cohort): Friedman test over Lifecycle, Intelligent-Tiering and the recommender; "
            "Holm-corrected Wilcoxon $p$; rank-biserial $r$ (positive: the recommender has lower "
            "regret); pairs with a non-zero difference; total saving of the recommender.",
            "tab:sim-tests",
            "@{}llllrrll@{}",
            TESTS_HEADER,
            tests_rows(groups),
            size="\\footnotesize",
            note="Simulated. LC: Lifecycle; IT: Intelligent-Tiering. Dev.: development test cohort. "
            "Success: significant and lower total regret against both baselines.",
        )
    )

    groups = [(SHORT_COHORT[c], primary["cohorts"][c]["statistics"].get("hypothesis_d"))
              for c, _ in COHORTS]
    seeds_d = ", ".join(
        f"{SHORT_COHORT[c]} {round(rs[c]['hypothesis_d']['recommender_significantly_lower_rate'] * n_seeds)}"
        f" of {n_seeds}" for c, _ in COHORTS if "hypothesis_d" in rs[c])
    (out / "sim_hypothesis_d.tex").write_text(
        table(
            f"Hypothesis D: the recommender against the pricing rule, seed {primary['seed']} (1,000 "
            "objects per cohort): two-sided Wilcoxon signed-rank $p$ on per-object regret; "
            "rank-biserial $r$ (positive: the recommender has lower regret); pairs with a non-zero "
            "difference; exact McNemar $p$ on correctness; total saving of the recommender over the "
            "pricing rule.",
            "tab:sim-hypothesis-d",
            "@{}lllrlll@{}",
            HYPD_HEADER,
            hypothesis_d_rows(groups),
            size="\\footnotesize",
            note="Simulated. A separate test family of one comparison per cohort, so the Friedman "
            "and Holm results of hypotheses A and B are unchanged. Seeds where the recommender has "
            f"significantly lower regret: {seeds_d or NA}.",
        )
    )

    rows = []
    for arm in CLASS_ARMS:
        label = dict(ARMS)[arm]
        row = [label]
        for c, _ in COHORTS:
            res = primary["cohorts"][c]
            acc = res["arms"][arm].get("accuracy_vs_oracle")
            if arm == "recommender":
                row.append(pct(acc))
            else:
                mc = res["statistics"]["mcnemar"].get(f"recommender_vs_{arm}")
                row.append(f"{pct(acc)} ({pval(mc['p_value']) if mc else NA})")
        rows.append(row)
    rows.append(
        ["Oracle share of Standard-IA"]
        + [pct(primary["cohorts"][c]["oracle"]["share_standard_ia"]) for c, _ in COHORTS]
    )
    (out / "sim_accuracy.tex").write_text(
        table(
            f"Agreement with the hindsight oracle class, seed {primary['seed']}. In brackets: exact "
            "McNemar $p$ for the recommender against that arm.",
            "tab:sim-accuracy",
            "@{}lrrr@{}",
            ["Arm"] + [n for _, n in COHORTS],
            rows,
            note="Simulated.",
        )
    )

    groups = [(SHORT_COHORT[c], primary["cohorts"][c]["forecasting_and_savings_estimate"])
              for c, _ in COHORTS]
    (out / "sim_forecast.tex").write_text(
        forecast_tables(
            groups,
            f", seed {primary['seed']}",
            "Simulated. Naive: naive persistence of the day-6 GETs. Dev.: development test cohort.",
            "sim_forecast.tex",
            "tab:sim-forecast",
            "tab:sim-forecast-saving",
        )
    )

    rows = []
    for v in sens["variations"]:
        label = SENSITIVITY_LABELS.get(v["setting"], v["setting"].replace("_", "\\_"))
        row = [f"{label} = {v['value']:g}"]
        for c, _ in COHORTS:
            row.append(yes_no(v["cohorts"][c]["success"]))
        rows.append(row)
    (out / "sim_sensitivity.tex").write_text(
        table(
            f"Sensitivity analysis (seed {sens['seed']}): does the recommender meet the cohort success "
            "rule when one assumption is changed?",
            "tab:sim-sensitivity",
            "@{}lccc@{}",
            ["Changed setting"] + [n for _, n in COHORTS],
            rows,
            note="Simulated.",
            fit=True,
        )
    )

    # Upper limit of the break-even number of future GETs (pricing_rule.decision_economics) as
    # the object size grows: storage saving per GB over the remaining days / retrieval per GB.
    from src.pricing.s3_pricing import S3Pricing

    pricing = S3Pricing()
    remaining = study["config"]["window_days"] - study["config"]["decision_day"]
    saving_per_gb = (
        remaining
        / pricing.days_per_month
        * (
            pricing.price("STANDARD", "storage_gb_month")
            - pricing.price("STANDARD_IA", "storage_gb_month")
        )
    )
    macros["BreakEvenMaxGets"] = num(
        saving_per_gb / pricing.price("STANDARD_IA", "retrieval_per_gb"), 2
    )
    macros["RemainingDays"] = str(remaining)
    forecasts = [primary["cohorts"][c]["forecasting_and_savings_estimate"] for c, _ in COHORTS]
    if all("actual_min_daily_cost_usd" in f for f in forecasts):
        macros["SimForecastMinDailyCost"] = num(min(f["actual_min_daily_cost_usd"] for f in forecasts), 4)
        macros["SimForecastDaysBelowFloor"] = str(sum(f["mape_days_below_floor"] for f in forecasts))

    tr = primary["training"]
    lc = primary["leakage_check"]
    macros.update(
        {
            "SimSeeds": str(n_seeds),
            "SimFirstSeed": str(seeds[0]),
            "SimLastSeed": str(seeds[-1]),
            "SimOverallSuccess": f"{round(study['overall_success_rate'] * n_seeds)} of {n_seeds}",
            "SimTrainOOFAccuracy": pct(tr["oof_decision_accuracy"]),
            "SimTrainShareIA": pct(tr["share_standard_ia"]),
            "SimLeakAccuracy": pct(lc["shuffled_target_accuracy"]),
            "SimLeakMajority": pct(lc["majority_class_rate"]),
        }
    )
    for c, key in (("test_development", "Dev"), ("holdout_h1", "HOne"), ("holdout_h2", "HTwo")):
        res = primary["cohorts"][c]
        macros[f"Sim{key}Wins"] = f"{round(rs[c]['success_rate'] * n_seeds)} of {n_seeds}"
        macros[f"Sim{key}RecAccuracy"] = pct(res["arms"]["recommender"]["accuracy_vs_oracle"])
        macros[f"Sim{key}MovedShare"] = pct(res["recommender_moved_share"])
        macros[f"Sim{key}OracleIA"] = pct(res["oracle"]["share_standard_ia"])
        macros[f"Sim{key}ITReachedIA"] = str(res["intelligent_tiering_objects_reaching_infrequent"])
        for arm, akey in (
            ("recommender", "Rec"),
            ("lifecycle", "LC"),
            ("intelligent_tiering", "IT"),
            ("pricing_rule", "Rule"),
            ("always_standard", "Std"),
            ("recommender_ablation", "Abl"),
        ):
            macros[f"Sim{key}{akey}Regret"] = usd(rs[c][arm]["mean_total_regret_usd"])
            macros[f"Sim{key}{akey}Cost"] = usd(res["arms"][arm]["total_cost_usd"])
        rec_cost = res["arms"]["recommender"]["total_cost_usd"]
        for base, bkey in (("lifecycle", "LC"), ("intelligent_tiering", "IT")):
            base_cost = res["arms"][base]["total_cost_usd"]
            macros[f"Sim{key}RecSavingPctVs{bkey}"] = pct((base_cost - rec_cost) / base_cost)
        macros[f"Sim{key}OracleCost"] = usd(res["oracle"]["total_cost_usd"])
        macros[f"Sim{key}RecCostRatioIT"] = num(
            rec_cost / res["arms"]["intelligent_tiering"]["total_cost_usd"], 1
        )
        macros[f"Sim{key}StdAccuracy"] = pct(res["arms"]["always_standard"]["accuracy_vs_oracle"])
        f = res["forecasting_and_savings_estimate"]
        macros[f"Sim{key}EstSavingModel"] = usd(f["model"]["estimated_saving_usd"])
        macros[f"Sim{key}EstSavingNaive"] = usd(f["naive"]["estimated_saving_usd"])
        macros[f"Sim{key}RealisedSaving"] = usd(f["realised_saving_usd"])
        macros[f"Sim{key}ForecastModelBetterSeeds"] = (
            f"{round(rs[c]['forecast_model_significantly_better_rate'] * n_seeds)} of {n_seeds}")
        macros[f"Sim{key}ForecastNaiveBetterSeeds"] = (
            f"{round(rs[c]['forecast_naive_significantly_better_rate'] * n_seeds)} of {n_seeds}")
        hd = res["statistics"].get("hypothesis_d")
        if hd is not None:
            macros[f"Sim{key}HypDp"] = pval(hd["wilcoxon_regret"]["p_value"])
            macros[f"Sim{key}HypDMcNemarp"] = pval(hd["mcnemar"]["p_value"])
            macros[f"Sim{key}HypDSaving"] = usd(hd["bootstrap_saving"]["total"], 5)
            macros[f"Sim{key}HypDPairs"] = str(hd["wilcoxon_regret"]["n_nonzero_pairs"])
            macros[f"Sim{key}HypDRecLowerSeeds"] = (
                f"{round(rs[c]['hypothesis_d']['recommender_significantly_lower_rate'] * n_seeds)}"
                f" of {n_seeds}")
            macros[f"Sim{key}HypDRuleLowerSeeds"] = (
                f"{round(rs[c]['hypothesis_d']['pricing_rule_significantly_lower_rate'] * n_seeds)}"
                f" of {n_seeds}")
    return study


def threshold_outputs(sweep, out, macros):
    """Exploratory threshold sensitivity (results/simulation/threshold_sensitivity.json)."""
    thresholds = sweep["thresholds"]
    n = len(sweep["seeds"])
    rows = []
    for t in thresholds:
        row = [f"{t:g}" + (" (frozen)" if t == 0.5 else "")]
        for c, _ in COHORTS:
            r = sweep["summary"][c][str(t)]
            row.append(f"{usd(r['mean_total_regret_usd'])} / {pct(r['mean_moved_share'])} / "
                       f"{r['seeds_meeting_success_rule']} of {n}")
        rows.append(row)
    rows.append(["Intelligent-Tiering regret"] + [
        usd(sweep["summary"][c]["mean_intelligent_tiering_regret_usd"]) for c, _ in COHORTS])
    rows.append(["Pricing rule regret"] + [
        usd(sweep["summary"][c]["mean_pricing_rule_regret_usd"]) for c, _ in COHORTS])
    (out / "sim_threshold.tex").write_text(
        table(
            f"Threshold sensitivity (exploratory): the same trained classifiers with another "
            f"probability threshold. Each cell: mean total regret (US\\$ per 1,000 objects) / mean "
            f"share of objects moved / seeds meeting the success rule, over {n} seeds.",
            "tab:sim-threshold",
            "@{}lrrr@{}",
            ["Threshold"] + [name for _, name in COHORTS],
            rows,
            size="\\footnotesize",
            note="Simulated. The study and the live run use the frozen threshold 0.5; the other "
            "values are not used for any reported result.",
            fit=True,
        )
    )
    same = all(len({sweep["summary"][c][str(t)]["seeds_meeting_success_rule"] for t in thresholds}) == 1
               for c, _ in COHORTS)
    macros["SimThresholdRange"] = f"{min(thresholds):g}--{max(thresholds):g}"
    macros["SimThresholdSuccessUnchanged"] = "Yes" if same else "No"


def simulation_figure(study, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rs = study["repeat_summary"]
    short = {
        "always_standard": "Std",
        "always_standard_ia": "IA",
        "lifecycle": "LC",
        "intelligent_tiering": "IT",
        "pricing_rule": "Rule",
        "recommender": "Rec",
        "recommender_ablation": "Abl",
    }
    colours = ["#9e9e9e", "#bdbdbd", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
    x = np.arange(len(ARMS))
    fig, axes = plt.subplots(1, len(COHORTS), figsize=(7.5, 2.8))
    for ax, (c, name) in zip(axes, COHORTS):
        mean = [rs[c][arm]["mean_total_regret_usd"] for arm, _ in ARMS]
        sd = [rs[c][arm]["sd_total_regret_usd"] for arm, _ in ARMS]
        ax.bar(x, mean, 0.7, yerr=sd, capsize=2, color=colours)
        ax.set_xticks(x, [short[a] for a, _ in ARMS], fontsize=7, rotation=90)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(name, fontsize=8)
    axes[0].set_ylabel("Total regret (US$)", fontsize=8)
    fig.suptitle(
        f"Simulated regret, mean and SD over {len(study['seeds'])} seeds "
        "(note the different y-axis scales)",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(out / "fig_sim_regret.png", dpi=200)
    plt.close(fig)


# --- live --------------------------------------------------------------------------------------


def simulated_same_schedule(raw):
    """Simulated cost of the three live arms for the frozen live schedule and plan models."""
    import numpy as np

    from src.recommendation.ml_recommender import MLRecommender
    from src.simulator.arrival_processes import Cohort
    from src.simulator.cost_engine import CostEngine

    plan_dir = raw / "plan"
    if not (plan_dir / "schedule.json").exists():
        return None
    sched = json.loads((plan_dir / "schedule.json").read_text())
    objs = sched["objects"]
    cohort = Cohort(
        "live",
        "age_decay",
        [o["object_id"] for o in objs],
        np.array([o["size_bytes"] for o in objs]),
        np.array([o["daily_gets"] for o in objs]),
    )
    move = np.zeros(len(objs), dtype=bool)
    for rep in sched["replicates"]:
        members = np.array([o["replicate"] == rep["replicate"] for o in objs])
        sub = Cohort(
            "s",
            "s",
            list(np.array(cohort.object_ids)[members]),
            cohort.size_bytes[members],
            cohort.gets[members],
        )
        move[members] = MLRecommender.load(str(plan_dir / rep["model"])).recommend(
            sub, sched["decision_day"]
        )["move"]
    engine = CostEngine()
    return {
        "lifecycle": float(engine.lifecycle(cohort)["total"].sum()),
        "intelligent_tiering": float(engine.intelligent_tiering(cohort)["total"].sum()),
        "recommender": float(engine.move_at(cohort, move, sched["decision_day"])["total"].sum()),
    }


# Expected direction of live against simulated cost, fixed 30 October 2026 (day 20), before
# any cost of days 7-44 was computed. The live run replays the simulated schedule, so a gap can
# only come from AWS behaviour: the recommender's copy ran on day 7 as simulated, while
# Lifecycle and Intelligent-Tiering move objects asynchronously, no earlier than the day-30
# rule the simulation applies exactly.
PREDICTED_LIVE_VS_SIM = {
    "lifecycle": ("higher or equal", lambda d: d >= -0.01),
    "intelligent_tiering": ("higher or equal", lambda d: d >= -0.01),
    "recommender": ("equal", lambda d: abs(d) <= 0.01),
}

AGREEMENT_HEADER = ["Hypothesis", "Rec. better", "Significant", "Same direction",
                    "Rep. significant", "Consistent"]
AGREEMENT_ROWS = [("A_vs_lifecycle", "A: vs Lifecycle"),
                  ("B_vs_intelligent_tiering", "B: vs Intelligent-Tiering"),
                  ("C_vs_always_standard", "C: vs always Standard"),
                  ("C_vs_always_standard_ia", "C: vs always Standard-IA"),
                  ("D_vs_pricing_rule", "D: vs pricing rule")]


def live_outputs(summary, quality, simulated, out, macros):
    reps = sorted(summary["per_replicate"])
    groups = [(r, summary["per_replicate"][r]) for r in reps] + [("Pooled", summary["pooled"])]
    header = ["Arm"] + [g for g, _ in groups]

    def cost_rows(key):
        rows = []
        for arm, label in LIVE_ARMS:
            rows.append([label] + [usd(g[key][arm]) if g else NA for _, g in groups])
        return rows

    rows = cost_rows("arms_derived_cost_usd")
    rows.append(
        ["Always Standard (modelled)"]
        + [
            usd(g["modelled_trivial_baselines_cost_usd"]["always_standard"]) if g else NA
            for _, g in groups
        ]
    )
    rows.append(
        ["Always Standard-IA (modelled)"]
        + [
            usd(g["modelled_trivial_baselines_cost_usd"]["always_standard_ia"]) if g else NA
            for _, g in groups
        ]
    )
    rows.append(
        ["Pricing rule (modelled)"]
        + [usd(g.get("modelled_pricing_rule_cost_usd")) if g else NA for _, g in groups]
    )
    rows.append(
        ["Hindsight oracle (modelled)"]
        + [usd(g["oracle_cost_usd"]) if g else NA for _, g in groups]
    )
    rows += [[f"Regret: {row[0]}"] + row[1:] for row in cost_rows("arms_total_regret_usd")]
    (out / "live_cost.tex").write_text(
        table(
            "Live evaluation run: cost of each arm over the 45-day window, and total cost regret of "
            "the live arms (US\\$), per replicate and pooled.",
            "tab:live-cost",
            "@{}l" + "r" * len(groups) + "@{}",
            header,
            rows,
            note="Live arms: derived (observed GETs and storage classes $\\times$ published prices). "
            "Trivial baselines, pricing rule and oracle: modelled from the observed GETs.",
        )
    )

    rows = cost_rows("arms_total_regret_usd")
    (out / "live_regret.tex").write_text(
        table(
            "Live evaluation run: total cost regret (US\\$), per replicate and pooled.",
            "tab:live-regret",
            "@{}l" + "r" * len(groups) + "@{}",
            header,
            rows,
            note="Derived from observed usage.",
        )
    )

    test_groups = [
        (
            name,
            g["friedman_regret"],
            g["pairwise_wilcoxon_regret"],
            g["bootstrap_savings"],
            g["success"]["success"],
        )
        if g
        else (name, None)
        for name, g in groups
    ]
    (out / "live_tests.tex").write_text(
        table(
            "Live evaluation run: tests on per-object regret of the recommender, per replicate and "
            "pooled. Columns as in Table~\\ref{tab:sim-tests}.",
            "tab:live-tests",
            "@{}llllrrll@{}",
            ["Replicate"] + TESTS_HEADER[1:],
            tests_rows(test_groups),
            size="\\footnotesize",
            note="Derived from observed usage. LC: Lifecycle; IT: Intelligent-Tiering.",
        )
    )

    (out / "live_hypothesis_d.tex").write_text(
        table(
            "Live evaluation run, hypothesis D: the recommender against the pricing rule, per "
            "replicate and pooled. Columns as in Table~\\ref{tab:sim-hypothesis-d}.",
            "tab:live-hypothesis-d",
            "@{}lllrlll@{}",
            ["Replicate"] + HYPD_HEADER[1:],
            hypothesis_d_rows([(name, g.get("hypothesis_d") if g else None) for name, g in groups]),
            size="\\footnotesize",
            note="Recommender: derived from observed usage. Pricing rule: decision computed from "
            "the observed GETs of days 0--6 and modelled (not executed in AWS).",
        )
    )

    agree = summary.get("replicate_agreement")
    spread = summary.get("hypothesis_d_replicates") or {}
    if agree:
        agree_rows = [[label, yes_no(a["pooled_recommender_better"]),
                       yes_no(a["pooled_recommender_significantly_better"]),
                       f"{a['replicates_same_direction_as_pooled']} of {a['replicates']}",
                       f"{a['replicates_recommender_significantly_better']} of {a['replicates']}",
                       yes_no(a["consistent_across_replicates"])]
                      for key, label in AGREEMENT_ROWS for a in [agree[key]]]
    else:
        agree_rows = [[label] + [NA] * 5 for _, label in AGREEMENT_ROWS]
    (out / "live_replicate_agreement.tex").write_text(
        table(
            "Live evaluation run: the pooled result (primary) of each hypothesis and the "
            "agreement of the three replicates with it.",
            "tab:live-replicate-agreement",
            "@{}llllll@{}",
            AGREEMENT_HEADER,
            agree_rows,
            size="\\footnotesize",
            note="Rec. better and Significant: the pooled result. Same direction and Rep. "
            "significant: number of replicates. Consistent: every replicate points the same way (same sign) as the pooled "
            "result; individual significance is reported but not required. SD of the total "
            "regret across replicates (US\\$): recommender "
            f"{usd(spread.get('recommender_sd_total_regret_usd'))}, pricing rule "
            f"{usd(spread.get('pricing_rule_sd_total_regret_usd'))}. Objects excluded from the "
            f"tests: {summary.get('n_objects_excluded', NA)}.",
        )
    )

    rows = []
    for name, g in groups:
        if not g:
            rows.append([name] + [NA] * 4)
            continue
        acc = g["accuracy_vs_oracle"]
        mc = g["mcnemar"]
        rows.append(
            [
                name,
                pct(acc["recommender"]),
                f"{pct(acc['always_standard'])} ({pval(mc['recommender_vs_always_standard']['p_value'])})",
                f"{pct(acc['always_standard_ia'])} ({pval(mc['recommender_vs_always_standard_ia']['p_value'])})",
                pct(g["oracle_share_standard_ia"]),
            ]
        )
    (out / "live_accuracy.tex").write_text(
        table(
            "Live evaluation run: agreement with the hindsight oracle class. In brackets: exact McNemar "
            "$p$ for the recommender against that baseline.",
            "tab:live-accuracy",
            "@{}lrrrr@{}",
            [
                "Replicate",
                "Recommender",
                "Always Standard",
                "Always Standard-IA",
                "Oracle share IA",
            ],
            rows,
            size="\\footnotesize",
            note="Correctness is judged on observed GETs.",
        )
    )

    q = quality
    src_days = q["placement_day_source"]
    rows = [
        ["Scheduled GETs per arm", q["scheduled_gets_per_arm"]],
        [
            "Executed GETs (LC / IT / Rec)",
            " / ".join(str(q["executed_gets"][a]) for a, _ in LIVE_ARMS),
        ],
        [
            "Failed reads (LC / IT / Rec)",
            " / ".join(str(q["failed_reads"][a]) for a, _ in LIVE_ARMS),
        ],
        [
            "Days without a read record",
            ", ".join(map(str, q["days_without_read_record"])) or "none",
        ],
        [
            "Days with class from inventory (LC / IT / Rec)",
            " / ".join(str(src_days[a]["inventory"]) for a, _ in LIVE_ARMS),
        ],
        [
            "Days carried forward (LC / IT / Rec)",
            " / ".join(str(src_days[a]["carried_forward"]) for a, _ in LIVE_ARMS),
        ],
        [
            "Days from setup record (LC / IT / Rec)",
            " / ".join(str(src_days[a]["setup_record"]) for a, _ in LIVE_ARMS),
        ],
        ["Daily Lambda run time, total / maximum (s)", lambda_time(q)],
        ["Objects moved by Lifecycle", q["objects_moved_by_lifecycle"]],
        [
            "Objects in IT Infrequent Access on at least one day",
            q["objects_in_it_infrequent_at_least_one_day"],
        ],
        ["Recommender copy failures", NA if q["copy_failures"] is None else len(q["copy_failures"])],
        [
            "Days where access logs differ from Lambda records (LC / IT / Rec)",
            " / ".join(str(len(q["lambda_vs_access_log_mismatch_days"][a])) for a, _ in LIVE_ARMS),
        ],
    ]
    (out / "live_quality.tex").write_text(
        table(
            "Live evaluation run: data quality.",
            "tab:live-quality",
            "@{}lr@{}",
            ["Check", "Value"],
            rows,
            note="Observed.",
        )
    )

    if simulated is not None:
        # The simulated cost covers every object, so compare with the all-objects result.
        pooled = summary["pooled_all_objects"] if isinstance(summary.get("pooled_all_objects"),
                                                             dict) else summary["pooled"]
        rows = []
        for arm, label in LIVE_ARMS:
            live = pooled["arms_derived_cost_usd"][arm] if pooled else None
            sim = simulated[arm]
            diff = None if live is None else (live - sim) / sim
            predicted, met = PREDICTED_LIVE_VS_SIM[arm]
            rows.append([label, usd(live), usd(sim), pct(diff, 2), predicted,
                         NA if diff is None else yes_no(met(diff))])
        (out / "live_vs_sim.tex").write_text(
            table(
                "Live (derived) against simulated cost of the same schedule (US\\$, all replicates).",
                "tab:live-vs-sim",
                "@{}lrrrll@{}",
                ["Arm", "Live", "Simulated", "Difference", "Predicted", "As predicted"],
                rows,
                note="Live: derived from observed usage. Simulated: cost engine applied to the planned "
                "schedule and the same models. Predicted before the result: "
                "equal means within $\\pm$1\\%; higher or equal means a difference of at least "
                "$-$1\\%.",
            )
        )

    fc = summary.get("forecasting")
    if fc and fc.get("status") == "computed":
        groups = [(name, entry["forecast"]) for name, entry in sorted(fc["per_replicate"].items())]
        retrain = all(e["classifier_retrain_matches_plan"] for e in fc["per_replicate"].values())
        note = ("Forecasts: modelled on day 7. Actual cost: derived from observed GETs and the "
                "recorded decisions. The count model was retrained from the frozen config; the "
                "retrained classifier " + ("gave the same scores as" if retrain else
                                          "did NOT give the same scores as") +
                " the plan's classifier.")
    else:
        groups = [("All", None)]
        note = "N/A: " + (fc["status"] if fc else "computed only for a finished run") + "."
    (out / "live_forecast.tex").write_text(
        forecast_tables(
            groups,
            ", per replicate",
            note,
            "live_forecast.tex",
            "tab:live-forecast",
            "tab:live-forecast-saving",
        )
    )

    macros.update(
        {
            "LiveStatus": summary["status"],
            "LiveReplicates": str(len(reps)),
            "LiveReplicatesMeetingRule": NA
            if summary.get("replicates_meeting_success_rule") is None
            else str(summary["replicates_meeting_success_rule"]),
            "LivePooledSuccess": yes_no(summary["pooled"]["success"]["success"])
            if summary["pooled"]
            else NA,
            "LiveReplicatesRecBeatsRule": NA
            if summary.get("replicates_recommender_beats_pricing_rule") is None
            else str(summary["replicates_recommender_beats_pricing_rule"]),
            "LiveObjectsExcluded": str(summary.get("n_objects_excluded", NA)),
        }
    )
    macros.update(live_text_macros(summary["pooled"], simulated))
    macros.update(live_forecast_macros(fc))


LIVE_TEXT_MACROS = (
    "LiveRecSavingPctVsLC", "LiveRecSavingPctVsIT", "LiveAdvantageLC", "LiveAdvantageIT",
    "SimSameAdvantageLC", "SimSameAdvantageIT", "LiveMovedCorrect", "LiveMovedWrong",
    "LiveMissedMoves", "LiveDPairs", "LiveDSavingPct", "LiveDRecOnlyCorrect",
    "LiveDRuleOnlyCorrect", "LiveDRuleAccuracy", "LiveDRecAccuracy", "LiveStdAccuracy",
    "LiveIAAccuracy",
)
LIVE_FORECAST_MACROS = (
    "LiveForecastMapeModel", "LiveForecastMapeNaive", "LiveForecastMaseModel",
    "LiveForecastMaseNaive", "LiveForecastSavingModel", "LiveForecastSavingNaive",
    "LiveForecastSavingRealised",
)


def live_forecast_macros(fc):
    """Range over the replicates of the forecast errors, and the summed savings."""
    if not fc or fc.get("status") != "computed":
        return {k: NA for k in LIVE_FORECAST_MACROS}
    runs = [e["forecast"] for e in fc["per_replicate"].values()]

    def span(method, key, digits, unit=""):
        v = [f[method][key] for f in runs]
        return f"{min(v):.{digits}f}--{max(v):.{digits}f}{unit}"

    return {
        "LiveForecastMapeModel": span("model", "daily_cost_mape", 1, "\\%"),
        "LiveForecastMapeNaive": span("naive", "daily_cost_mape", 1, "\\%"),
        "LiveForecastMaseModel": span("model", "daily_cost_mase", 0),
        "LiveForecastMaseNaive": span("naive", "daily_cost_mase", 0),
        "LiveForecastSavingModel": usd(sum(f["model"]["estimated_saving_usd"] for f in runs)),
        "LiveForecastSavingNaive": usd(sum(f["naive"]["estimated_saving_usd"] for f in runs)),
        "LiveForecastSavingRealised": usd(sum(f["realised_saving_usd"] for f in runs)),
    }


def live_text_macros(pooled, simulated):
    """Numbers quoted in the text of the live evaluation, from the pooled result."""
    if not pooled:
        return {k: NA for k in LIVE_TEXT_MACROS}
    cost, d = pooled["arms_derived_cost_usd"], pooled["hypothesis_d"]
    std = pooled["mcnemar"]["recommender_vs_always_standard"]
    ia = pooled["mcnemar"]["recommender_vs_always_standard_ia"]
    out = {
        # Objects the recommender moved, by whether Standard-IA was the oracle class.
        "LiveMovedCorrect": f"{std['only_a_correct']:,}",
        "LiveMovedWrong": f"{std['only_b_correct']:,}",
        "LiveMissedMoves": f"{ia['only_b_correct']:,}",
        "LiveDPairs": str(d["wilcoxon_regret"]["n_nonzero_pairs"]),
        "LiveDSavingPct": pct(d["bootstrap_saving"]["total"]
                              / pooled["modelled_pricing_rule_cost_usd"], 1),
        "LiveDRecOnlyCorrect": str(d["mcnemar"]["only_a_correct"]),
        "LiveDRuleOnlyCorrect": str(d["mcnemar"]["only_b_correct"]),
        "LiveDRecAccuracy": pct(d["mcnemar"]["accuracy_a"], 1),
        "LiveStdAccuracy": pct(std["accuracy_b"], 1),
        "LiveIAAccuracy": pct(ia["accuracy_b"], 1),
        "LiveDRuleAccuracy": pct(d["mcnemar"]["accuracy_b"], 1),
    }
    for arm, tag in (("lifecycle", "LC"), ("intelligent_tiering", "IT")):
        gap = cost[arm] - cost["recommender"]
        out[f"LiveRecSavingPctVs{tag}"] = pct(gap / cost[arm], 1)
        out[f"LiveAdvantage{tag}"] = usd(gap)
        out[f"SimSameAdvantage{tag}"] = (NA if simulated is None
                                         else usd(simulated[arm] - simulated["recommender"]))
    return out


LIVE_ERROR_MACROS = (
    "LiveMissedOneRead", "LiveMissedZeroRead", "LiveMissedNeverReadAgain", "LiveMissedRuleAlsoKept",
    "LiveOneReadObjects", "LiveOneReadNeverAgain", "LiveMissedProjectedRatio",
    "LiveMissedZeroReadSizeMB", "LiveRegretShareMissed", "LiveRegretShareWrong",
    "LiveRegretShareRightMove",
)


def live_error_macros(raw, analysis_dir):
    """Profile of the recommender's live errors, from the per-object analysis and the raw reads."""
    import numpy as np
    import pandas as pd

    from src.live.analysis import load_json, observed_gets
    from src.pricing.s3_pricing import S3Pricing
    from src.recommendation.pricing_rule import decision_economics
    from src.simulator.arrival_processes import Cohort
    from src.simulator.cost_engine import STANDARD, STANDARD_IA, CostEngine, hindsight_oracle

    plan = load_json(raw / "plan" / "plan.json")
    per_object = analysis_dir / "per_object.csv"
    if plan is None or not per_object.exists():
        return {k: NA for k in LIVE_ERROR_MACROS}
    po = pd.read_csv(per_object)
    po = po[po["excluded_from_tests"] == 0]
    day, window = plan["decision_day"], plan["window_days"]
    ids = list(po["object_id"])
    gets = observed_gets(raw, ids, window)["gets"]["recommender"]
    cohort = Cohort("recommender", "live", ids, po["size_bytes"].to_numpy(), gets)
    pricing = S3Pricing()
    breakeven = decision_economics(pricing, cohort, day)["breakeven_gets"]
    oracle_cost = hindsight_oracle(CostEngine(pricing, "retain"), cohort)["oracle_cost"]
    first, later = gets[:, :day].sum(axis=1), gets[:, day:].sum(axis=1)
    truth = po["oracle_class"].to_numpy()
    rec = po["recommended_class"].to_numpy()
    rule = po["pricing_rule_class_modelled"].to_numpy()
    missed = (truth == STANDARD_IA) & (rec == STANDARD)
    wrong = (truth == STANDARD) & (rec == STANDARD_IA)
    right_move = (truth == STANDARD_IA) & (rec == STANDARD_IA)
    one = first == 1
    regret = po["cost_recommender_usd"].to_numpy() - oracle_cost
    total = regret.sum()
    projected = first / day * (window - day)
    m1 = missed & one & (breakeven > 0)
    return {
        "LiveMissedOneRead": f"{int((missed & one).sum()):,}",
        "LiveMissedZeroRead": f"{int((missed & (first == 0)).sum()):,}",
        "LiveMissedNeverReadAgain": f"{int((missed & (later == 0)).sum()):,}",
        "LiveMissedRuleAlsoKept": f"{int((missed & (rule == STANDARD)).sum()):,}",
        "LiveOneReadObjects": f"{int(one.sum()):,}",
        "LiveOneReadNeverAgain": f"{int((one & (later == 0)).sum()):,}",
        "LiveMissedProjectedRatio": NA if not m1.any() else f"{np.median(projected[m1] / breakeven[m1]):.1f}",
        "LiveMissedZeroReadSizeMB": NA if not (missed & (first == 0)).any()
        else f"{np.median(po['size_bytes'].to_numpy()[missed & (first == 0)]) / 2**20:.2f}",
        "LiveRegretShareMissed": pct(regret[missed].sum() / total, 1),
        "LiveRegretShareWrong": pct(regret[wrong].sum() / total, 1),
        "LiveRegretShareRightMove": pct(regret[right_move].sum() / total, 1),
    }


def placeholder(out, name, label, caption):
    (out / name).write_text(f"% {caption}\n")


def write_macros(macros, out):
    lines = ["% Generated by analysis/report_outputs.py - do not edit by hand."]
    for k, v in sorted(macros.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (out / "values.tex").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build report tables, figures and macros")
    parser.add_argument("--simulation", default=str(ROOT / "results" / "simulation"))
    parser.add_argument("--live-raw", default=str(ROOT / "results" / "live" / "raw"))
    parser.add_argument("--live-analysis", default=str(ROOT / "results" / "live" / "analysis"))
    parser.add_argument("--out", default=str(ROOT / "results" / "report"))
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = Path(args.simulation)
    study = json.loads((sim / "study_results.json").read_text())
    sens = json.loads((sim / "sensitivity.json").read_text())
    macros = {}
    simulation_outputs(study, sens, out, macros)
    if (sim / "threshold_sensitivity.json").exists():
        threshold_outputs(json.loads((sim / "threshold_sensitivity.json").read_text()), out, macros)
    if not args.no_figures:
        simulation_figure(study, out)

    live = Path(args.live_analysis)
    if (live / "summary.json").exists():
        summary = json.loads((live / "summary.json").read_text())
        quality = json.loads((live / "data_quality.json").read_text())
        live_outputs(summary, quality, simulated_same_schedule(Path(args.live_raw)), out, macros)
        macros.update(live_error_macros(Path(args.live_raw), live))
    else:
        for name, label in (
            ("live_cost.tex", "tab:live-cost"),
            ("live_regret.tex", "tab:live-regret"),
            ("live_tests.tex", "tab:live-tests"),
            ("live_accuracy.tex", "tab:live-accuracy"),
            ("live_quality.tex", "tab:live-quality"),
            ("live_vs_sim.tex", "tab:live-vs-sim"),
            ("live_forecast.tex", "tab:live-forecast"),
            ("live_hypothesis_d.tex", "tab:live-hypothesis-d"),
            ("live_replicate_agreement.tex", "tab:live-replicate-agreement"),
        ):
            placeholder(out, name, label, "Live evaluation run (not yet available).")
        macros.update(
            {
                "LiveStatus": "not analysed",
                "LiveReplicates": NA,
                "LiveReplicatesMeetingRule": NA,
                "LivePooledSuccess": NA,
                "LiveReplicatesRecBeatsRule": NA,
                "LiveObjectsExcluded": NA,
                **{k: NA for k in LIVE_TEXT_MACROS + LIVE_FORECAST_MACROS + LIVE_ERROR_MACROS},
            }
        )
    write_macros(macros, out)
    print(f"Wrote {len(list(out.iterdir()))} files to {out}")


if __name__ == "__main__":
    main()
