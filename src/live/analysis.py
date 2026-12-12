"""
Analysis of the live evaluation run (rules fixed before the run started).

Input: a local copy of the results bucket (python -m src.live.control download).
Output: results/live/analysis/ - summary.json, per_object.csv, data_quality.json.

What each number is (senior-lessons check 4):
- observed: GETs executed (Lambda records, cross-checked against S3 server access logs);
            storage class and Intelligent-Tiering access tier per object per day (S3 Inventory);
            classifier decisions and copy results (decision record).
- derived:  cost of each arm = observed usage x published prices (configs/pricing.json),
            priced by the same CostEngine as the simulation; regret against the hindsight
            oracle computed from the observed GETs; all statistics.
- modelled: the trivial baselines (always Standard, always Standard-IA), the pricing rule and
            the oracle are not separate live arms; they are priced from the observed GETs.
            The pricing rule's day-7 decision is computed from the observed GETs of days
            0-6 only (the same information the classifier had); its moves are not executed
            in AWS. It is the comparison arm of hypothesis D (added 17 October 2026, before
            any live result).
            The cost forecasts (count model and naive persistence, made on day 7) are
            modelled; they are scored against the cost derived from the observed GETs.
            The simulation's prediction for the same schedule is reported next to the live
            value as a check of the cost model, and is labelled as simulated.

Rules:
- Only keys under objects/ that are in the plan are analysed (smoke-check objects excluded).
- Day t is the UTC date start_date + t. The class or tier of an object on day t is the one
  reported by the first S3 Inventory snapshot taken on date start_date + t + 1 (the state
  at the end of day t). If that snapshot is missing, the last earlier snapshot is used and
  the day is counted as "carried forward"; before the first snapshot the class requested
  at upload is used and counted as "from setup record". Both counts are reported.
- GETs are the successful reads recorded by the Lambda. A day without a record has no
  reads executed (the Lambda did not run) and is listed in data_quality.json.
- Any value that cannot be computed is reported as null (N/A), never as 0.

Rules added 23 October 2026 (day 13), before any result of days 7-44 was computed:
- The pooled result over all replicates is the primary live result; each replicate is reported
  next to it, with the number of replicates that point the same way.
- An object with a failed read in any arm, or with executed GETs that differ between the arms,
  is excluded from the tests; the result with all objects is reported as a check.
- A missed day is not re-run and not imputed: it has no reads in any arm and is reported.
"""

import csv
import gzip
import hashlib
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from analysis.statistics import (bootstrap_ci, friedman, head_to_head, mcnemar_exact,
                                 pairwise_wilcoxon_holm)
from src.pricing.s3_pricing import S3Pricing
from src.recommendation.pricing_rule import PricingRuleRecommender
from src.simulator.arrival_processes import Cohort
from src.simulator.cost_engine import STANDARD, STANDARD_IA, CostEngine, hindsight_oracle

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("lifecycle", "intelligent_tiering", "recommender")
UPLOAD_CLASS = {"lifecycle": "STANDARD", "intelligent_tiering": "INTELLIGENT_TIERING",
                "recommender": "STANDARD"}
OBJECT_PREFIX = "objects/"
# Values each arm may report in S3 Inventory within the 45-day window. Anything else
# (for example an archive tier, or a renamed value) is listed in data_quality.json and fails
# the independent checks, instead of being treated silently as "not infrequent".
EXPECTED_CLASSES = {"lifecycle": {"STANDARD", "STANDARD_IA"},
                    "intelligent_tiering": {"INTELLIGENT_TIERING"},
                    "recommender": {"STANDARD", "STANDARD_IA"}}
EXPECTED_TIERS = {"lifecycle": {""}, "intelligent_tiering": {"", "FREQUENT", "INFREQUENT"},
                  "recommender": {""}}


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


# --- observed reads ------------------------------------------------------------------------------

def observed_gets(raw: Path, object_ids: list, window: int) -> dict:
    """Per arm: (objects x days) successful GETs from the Lambda records; and missing days."""
    pos = {oid: i for i, oid in enumerate(object_ids)}
    gets = {arm: np.zeros((len(object_ids), window), dtype=np.int64) for arm in ARMS}
    errors = {arm: 0 for arm in ARMS}
    failed = np.zeros(len(object_ids), dtype=bool)  # object with a failed read in any arm
    missing_days = []
    for day in range(window):
        folder = raw / "run" / "days" / f"day-{day:02d}"
        if not (folder / "done.json").exists():
            missing_days.append(day)
            continue
        for chunk in sorted(folder.glob("chunk-*.json")):
            for rec in load_json(chunk)["objects"]:
                if rec["object_id"] in pos:
                    for arm in ARMS:
                        gets[arm][pos[rec["object_id"]], day] = rec["arms"][arm]["ok"]
                        errors[arm] += len(rec["arms"][arm]["errors"])
                        if rec["arms"][arm]["errors"]:
                            failed[pos[rec["object_id"]]] = True
    return {"gets": gets, "missing_days": missing_days, "failed_reads": errors,
            "failed_objects": failed}


def excluded_objects(reads: dict) -> np.ndarray:
    """Objects excluded from the tests (rule fixed 23 October 2026): any object with a failed
    read in any arm, or whose executed GETs differ between the arms on any day, because its
    three buckets no longer received the same reads. A day without a read record has no reads
    in any arm, so it excludes no object; it is reported, not re-run and not imputed."""
    base = reads["gets"][ARMS[0]]
    unequal = np.zeros(base.shape[0], dtype=bool)
    for arm in ARMS[1:]:
        unequal |= (reads["gets"][arm] != base).any(axis=1)
    return reads["failed_objects"] | unequal


ACCESS_LOG = re.compile(r'^\S+ \S+ \[(?P<time>[^\]]+)\] \S+ \S+ \S+ (?P<op>\S+) (?P<key>\S+) '
                        r'"[^"]*" (?P<status>\S+)')


def access_log_gets(raw: Path, start: date, window: int) -> dict:
    """Per arm: successful REST.GET.OBJECT requests per day under objects/ (server access logs)."""
    counts = {arm: [0] * window for arm in ARMS}
    for arm in ARMS:
        for path in (raw / "access-logs" / arm).glob("*"):
            for line in path.read_text(errors="replace").splitlines():
                m = ACCESS_LOG.match(line)
                if not m or m["op"] != "REST.GET.OBJECT" or m["status"] != "200":
                    continue
                if not m["key"].startswith(OBJECT_PREFIX):
                    continue
                when = datetime.strptime(m["time"], "%d/%b/%Y:%H:%M:%S %z").date()
                day = (when - start).days
                if 0 <= day < window:
                    counts[arm][day] += 1
    return counts


# --- observed placement --------------------------------------------------------------------------

def inventory_snapshots(raw: Path, arm: str) -> list:
    """[(snapshot UTC datetime, {key: (storage_class, tier)}, missing data files)] for one arm,
    oldest first. S3 Inventory writes object keys URL-encoded, so keys are decoded here."""
    snaps = []
    for manifest_path in raw.glob(f"inventory/*/daily-{arm}/*/manifest.json"):
        manifest = load_json(manifest_path)
        fields = [f.strip() for f in manifest["fileSchema"].split(",")]
        taken = datetime.fromtimestamp(int(manifest["creationTimestamp"]) / 1000, tz=timezone.utc)
        rows, missing_files = {}, 0
        for f in manifest["files"]:
            data_path = raw / f["key"]
            if not data_path.exists():
                missing_files += 1
                continue
            with gzip.open(data_path, "rt", newline="") as fh:
                for values in csv.reader(fh):
                    rec = dict(zip(fields, values))
                    rows[unquote(rec["Key"])] = (rec.get("StorageClass", ""),
                                                 rec.get("IntelligentTieringAccessTier", ""))
        snaps.append((taken, rows, missing_files))
    return sorted(snaps, key=lambda s: s[0])


def observed_placement(raw: Path, arm: str, keys: list, start: date, window: int) -> dict:
    """(objects x days) class and tier per object per day, with the counts of filled-in days."""
    snaps = inventory_snapshots(raw, arm)
    by_date = {}
    for taken, rows, _ in snaps:
        by_date.setdefault(taken.date(), rows)  # first snapshot of each date
    classes = np.empty((len(keys), window), dtype=object)
    tiers = np.empty((len(keys), window), dtype=object)
    source = {"inventory": 0, "carried_forward": 0, "setup_record": 0}
    missing_objects = {}  # day -> plan objects absent from the snapshot used for that day
    last = None
    for day in range(window):
        rows = by_date.get(start + timedelta(days=day + 1))
        if rows is not None:
            last, kind = rows, "inventory"
        elif last is not None:
            rows, kind = last, "carried_forward"
        else:
            rows, kind = None, "setup_record"
        source[kind] += 1
        missing = 0
        for i, key in enumerate(keys):
            if rows is not None and key in rows:
                classes[i, day], tiers[i, day] = rows[key]
            else:
                if rows is not None:
                    missing += 1
                classes[i, day], tiers[i, day] = UPLOAD_CLASS[arm], ""
        if missing:
            missing_objects[day] = missing
    seen_classes = sorted({str(c) for c in classes.ravel()})
    seen_tiers = sorted({str(t) for t in tiers.ravel()})
    return {"classes": classes, "tiers": tiers, "day_source": source,
            "n_snapshots": len(snaps),
            "missing_inventory_files": int(sum(m for _, _, m in snaps)),
            "objects_missing_from_inventory_per_day": missing_objects,
            "unexpected_values": {
                "storage_class": [c for c in seen_classes if c not in EXPECTED_CLASSES[arm]],
                "tier": [t for t in seen_tiers if t not in EXPECTED_TIERS[arm]]}}


def first_ia_day(classes: np.ndarray) -> np.ndarray:
    """First day each object is reported in STANDARD_IA (window length if never)."""
    in_ia = classes == STANDARD_IA
    return np.where(in_ia.any(axis=1), in_ia.argmax(axis=1), classes.shape[1])


# --- costs and statistics --------------------------------------------------------------------

def arm_costs(engine: CostEngine, cohorts: dict, placement: dict) -> dict:
    """Derived cost of each arm from its observed reads and observed placement."""
    w = cohorts["recommender"].window_days
    return {
        "lifecycle": engine.standard_ia_schedule(
            cohorts["lifecycle"], first_ia_day(placement["lifecycle"]["classes"]),
            transition="lifecycle"),
        "intelligent_tiering": engine.intelligent_tiering(
            cohorts["intelligent_tiering"],
            observed_infrequent=placement["intelligent_tiering"]["tiers"] == "INFREQUENT"),
        "recommender": engine.standard_ia_schedule(
            cohorts["recommender"], first_ia_day(placement["recommender"]["classes"]),
            transition="copy"),
        "_window": w,
    }


def pricing_rule_arm(engine: CostEngine, cohort: Cohort, decision_day: int) -> dict:
    """Modelled pricing-rule arm: the break-even decision from the observed GETs of days
    0 .. decision_day-1, priced on the observed GETs as a copy to Standard-IA on decision_day."""
    rule = PricingRuleRecommender(engine.pricing, engine.end_of_window).recommend(cohort, decision_day)
    return {"recommended_class": rule["recommended_class"],
            "cost": engine.move_at(cohort, rule["move"], decision_day)["total"]}


def evaluate(members: np.ndarray, costs: dict, oracle: dict, rec_class: np.ndarray,
             engine: CostEngine, cohort: Cohort, alpha: float, n_boot: int, seed: int,
             rule: dict) -> dict:
    """Paired statistics on one set of objects (one replicate, or all replicates pooled)."""
    regret = {arm: costs[arm]["total"][members] - oracle["oracle_cost"][members] for arm in ARMS}
    sub = Cohort("s", "s", list(np.array(cohort.object_ids)[members]),
                 cohort.size_bytes[members], cohort.gets[members])
    always_std = engine.always(sub, STANDARD)["total"]
    always_ia = engine.always(sub, STANDARD_IA)["total"]
    oracle_class = oracle["oracle_class"][members]
    correct = {"recommender": rec_class[members] == oracle_class,
               "always_standard": oracle_class == STANDARD,
               "always_standard_ia": oracle_class == STANDARD_IA,
               "pricing_rule": rule["recommended_class"][members] == oracle_class}
    rule_cost = rule["cost"][members]
    pairwise = pairwise_wilcoxon_holm(regret, alpha)
    beats = {}
    for base in ("lifecycle", "intelligent_tiering"):
        t = next(t for t in pairwise if {t["arm_a"], t["arm_b"]} == {base, "recommender"})
        beats[base] = bool(t["significant"] and regret["recommender"].sum() < regret[base].sum())
    return {
        "n_objects": int(members.sum()),
        "arms_derived_cost_usd": {arm: float(costs[arm]["total"][members].sum()) for arm in ARMS},
        "arms_total_regret_usd": {arm: float(regret[arm].sum()) for arm in ARMS},
        "modelled_trivial_baselines_cost_usd": {"always_standard": float(always_std.sum()),
                                               "always_standard_ia": float(always_ia.sum())},
        "modelled_pricing_rule_cost_usd": float(rule_cost.sum()),
        "oracle_cost_usd": float(oracle["oracle_cost"][members].sum()),
        "oracle_share_standard_ia": float((oracle_class == STANDARD_IA).mean()),
        "accuracy_vs_oracle": {k: float(v.mean()) for k, v in correct.items()},
        "friedman_regret": friedman(regret, alpha),
        "pairwise_wilcoxon_regret": pairwise,
        "mcnemar": {f"recommender_vs_{b}": mcnemar_exact(correct["recommender"], correct[b], alpha)
                    for b in ("always_standard", "always_standard_ia")},
        "bootstrap_savings": {
            f"recommender_vs_{b}": bootstrap_ci(costs[b]["total"][members]
                                                - costs["recommender"]["total"][members],
                                                n_boot, seed=seed)
            for b in ("lifecycle", "intelligent_tiering")},
        "success": {"beats": beats, "success": all(beats.values())},
        # Hypothesis D: separate test family; the pricing rule is modelled (not executed).
        "hypothesis_d": head_to_head(
            "recommender", "pricing_rule", regret["recommender"],
            rule_cost - oracle["oracle_cost"][members], correct["recommender"],
            correct["pricing_rule"], costs["recommender"]["total"][members], rule_cost,
            alpha, n_boot, seed),
    }


def replicate_agreement(per_replicate: dict, pooled: dict) -> dict:
    """Per hypothesis: the pooled result (primary) and how many replicates point the same way
    (rule fixed 23 October 2026, made precise 30 October 2026). Consistent means that every
    replicate points the same way as the pooled result (the same sign); the number of
    replicates that are individually significant is reported but not required. A pooled
    result that is not consistent is reported as not robust across replicates."""
    def outcome(res: dict, hyp: str):
        if hyp in ("A_vs_lifecycle", "B_vs_intelligent_tiering"):
            base = "lifecycle" if hyp.startswith("A") else "intelligent_tiering"
            reg = res["arms_total_regret_usd"]
            return reg["recommender"] < reg[base], res["success"]["beats"][base]
        if hyp.startswith("C_vs_"):
            m = res["mcnemar"][f"recommender_vs_{hyp[5:]}"]
            better = m["accuracy_a"] > m["accuracy_b"]
            return better, bool(m["significant"] and better)
        d = res["hypothesis_d"]
        return d["arm_lower_regret"], d["arm_significantly_lower_regret"]

    hyps = ["A_vs_lifecycle", "B_vs_intelligent_tiering", "C_vs_always_standard",
            "C_vs_always_standard_ia", "D_vs_pricing_rule"]
    result = {}
    for hyp in hyps:
        pooled_dir, pooled_sig = outcome(pooled, hyp)
        reps = [outcome(r, hyp) for r in per_replicate.values()]
        same = sum(d == pooled_dir for d, _ in reps)
        result[hyp] = {"pooled_recommender_better": bool(pooled_dir),
                       "pooled_recommender_significantly_better": bool(pooled_sig),
                       "replicates": len(reps),
                       "replicates_same_direction_as_pooled": int(same),
                       "replicates_recommender_significantly_better": int(sum(s for _, s in reps)),
                       "consistent_across_replicates": bool(len(reps) > 0 and same == len(reps))}
    return result


def plan_config(plan: dict):
    """The study config whose SHA-256 equals the one frozen in plan.json (None if none does)."""
    want = plan["sha256"].get("configs/study.yaml")
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        if hashlib.sha256(path.read_bytes()).hexdigest() == want:
            return path
    return None


def live_forecasting(raw: Path, plan: dict, replicate: np.ndarray, cohort: Cohort,
                     rec_class: np.ndarray, engine: CostEngine, alpha: float) -> dict:
    """Cost forecast (count model vs naive persistence) scored against the observed GETs.

    The count model is not part of the live plan, so it is retrained here from the frozen
    config and seed of each replicate, exactly as in the simulation. As a check that this
    retraining reproduces the plan, the classifier is retrained too: its scores on the
    replicate's objects must equal those of the plan's classifier (the model file itself may
    differ in metadata, because the plan's file was written through the scikit-learn wrapper).
    """
    from src.forecasting.cost_forecast import CostForecaster
    from src.recommendation.ml_recommender import MLRecommender
    from src.runner.experiment import TRAIN_COHORT, ExperimentRunner

    config = plan_config(plan)
    if config is None:
        return {"status": "N/A: no file in configs/ matches the study.yaml hash in plan.json"}
    result = {"status": "computed", "config": f"configs/{config.name}", "per_replicate": {}}
    for rep in plan["replicates"]:
        r = rep["replicate"]
        runner = ExperimentRunner(str(config))
        runner.seed = rep["seed"]
        train = runner.generate_cohorts()[TRAIN_COHORT]
        classifier = runner.fit_recommender(train)
        count = runner.fit_recommender(train, ablation=True)
        members = replicate == r
        sub = Cohort(f"r{r}", "live", list(np.array(cohort.object_ids)[members]),
                     cohort.size_bytes[members], cohort.gets[members])
        move = rec_class[members] == STANDARD_IA
        planned = MLRecommender.load(str(raw / "plan" / rep["model"]))
        score_diff = float(np.max(np.abs(classifier.score(sub, plan["decision_day"])
                                         - planned.score(sub, plan["decision_day"]))))
        entry = {"seed": rep["seed"],
                 "classifier_retrain_max_score_difference": score_diff,
                 "classifier_retrain_matches_plan": score_diff == 0.0}
        if count.model_type != "count":
            entry["forecast"] = None
        else:
            entry["forecast"] = CostForecaster(engine, count, alpha).evaluate(
                sub, move, plan["decision_day"])
        result["per_replicate"][f"r{r}"] = entry
    return result


def analyse(raw: Path, out: Path, alpha: float = 0.05, n_boot: int = 10000) -> dict:
    plan = load_json(raw / "plan" / "plan.json")
    schedule = load_json(raw / "plan" / "schedule.json")
    start_rec = load_json(raw / "run" / "start.json")
    if plan is None or schedule is None or start_rec is None:
        raise FileNotFoundError("plan/ and run/start.json are needed; download the results bucket")
    start = date.fromisoformat(start_rec["start_date"])
    window = plan["window_days"]
    objs = schedule["objects"]
    ids = [o["object_id"] for o in objs]
    keys = [OBJECT_PREFIX + oid for oid in ids]
    sizes = np.array([o["size_bytes"] for o in objs], dtype=np.int64)
    replicate = np.array([o["replicate"] for o in objs])
    scheduled = np.array([o["daily_gets"] for o in objs], dtype=np.int64)

    reads = observed_gets(raw, ids, window)
    cohorts = {arm: Cohort(arm, "live", ids, sizes, reads["gets"][arm]) for arm in ARMS}
    placement = {arm: observed_placement(raw, arm, keys, start, window) for arm in ARMS}
    engine = CostEngine(S3Pricing(), "retain")
    costs = arm_costs(engine, cohorts, placement)
    oracle = hindsight_oracle(engine, cohorts["recommender"])
    rule = pricing_rule_arm(engine, cohorts["recommender"], plan["decision_day"])

    decisions = load_json(raw / "run" / "decision" / "decisions.json")
    if decisions is None:
        rec_class = np.full(len(ids), None, dtype=object)
    else:
        by_id = {d["object_id"]: d for d in decisions["decisions"]}
        rec_class = np.array([STANDARD_IA if by_id[oid]["move"] else STANDARD for oid in ids],
                             dtype=object)

    excluded = excluded_objects(reads)
    included = ~excluded
    days_complete = window - len(reads["missing_days"])
    # Run time of the daily Lambda (observed; None for a day without a done record).
    durations = []
    for d in range(window):
        done = load_json(raw / "run" / "days" / f"day-{d:02d}" / "done.json")
        durations.append(None if done is None else done.get("duration_s"))
    access = access_log_gets(raw, start, window)
    executed_per_day = {arm: reads["gets"][arm].sum(axis=0).tolist() for arm in ARMS}
    quality = {
        "start_date": start.isoformat(),
        "days_with_read_record": days_complete,
        "days_without_read_record": reads["missing_days"],
        "scheduled_gets_per_arm": int(scheduled.sum()),
        "executed_gets": {arm: int(reads["gets"][arm].sum()) for arm in ARMS},
        "failed_reads": reads["failed_reads"],
        "executed_differs_from_scheduled_object_days": {
            arm: int((reads["gets"][arm] != scheduled)[:, [d for d in range(window)
                                                         if d not in reads["missing_days"]]].sum())
            for arm in ARMS},
        "access_log_gets_per_day": access,
        "lambda_vs_access_log_mismatch_days": {
            arm: [d for d in range(window) if access[arm][d] != executed_per_day[arm][d]]
            for arm in ARMS},
        "lambda_duration_s_per_day": durations,
        "inventory_snapshots": {arm: placement[arm]["n_snapshots"] for arm in ARMS},
        "missing_inventory_files": {arm: placement[arm]["missing_inventory_files"] for arm in ARMS},
        "objects_missing_from_inventory_per_day": {
            arm: {str(d): n for d, n in placement[arm]["objects_missing_from_inventory_per_day"].items()}
            for arm in ARMS},
        "unexpected_inventory_values": {arm: placement[arm]["unexpected_values"] for arm in ARMS},
        "placement_day_source": {arm: placement[arm]["day_source"] for arm in ARMS},
        "objects_moved_by_lifecycle": int((first_ia_day(placement["lifecycle"]["classes"]) < window).sum()),
        "objects_in_it_infrequent_at_least_one_day": int(
            (placement["intelligent_tiering"]["tiers"] == "INFREQUENT").any(axis=1).sum()),
        "objects_excluded_from_tests": [ids[i] for i in np.flatnonzero(excluded)],
        "objects_excluded_per_replicate": {f"r{r}": int((excluded & (replicate == r)).sum())
                                           for r in sorted(set(replicate.tolist()))},
        "decision_made": decisions is not None,
        "copy_failures": (None if decisions is None else
                          [d["object_id"] for d in decisions["decisions"]
                           if d["move"] and not d["copy"]["ok"]]),
    }

    complete = days_complete == window and decisions is not None
    summary = {"status": "final" if complete else "interim (window not finished)",
               "plan_sha256": plan["sha256"], "start_date": start.isoformat(),
               "analysis_settings": {"alpha": alpha, "bootstrap_resamples": n_boot},
               # Rules fixed 23 October 2026 (day 13), before any result of days 7-44 was computed.
               "analysis_rules": {
                   "fixed_on": "2026-10-23",
                   "primary_result": "pooled",
                   "replicates": "reported next to the pooled result with mean, SD and the "
                                 "number pointing the same way; a pooled result is consistent "
                                 "only if every replicate has the same sign as the pooled result "
                                 "(made precise 2026-10-30); individual significance is reported "
                                 "but not required",
                   "hypothesis_d_replicates": "D is judged on the pooled result with the same "
                                              "consistency rule; the SD of the pricing rule's "
                                              "total regret across replicates is reported next "
                                              "to the recommender's (added 2026-10-30)",
                   "excluded_objects": "any failed read, or executed GETs that differ between "
                                       "the arms; the result with all objects is also reported",
                   "missing_day": "not re-run and not imputed; no reads in any arm; reported",
               },
               "n_objects_excluded": int(excluded.sum()),
               "per_replicate": {}, "pooled": None, "pooled_all_objects": None,
               "replicate_variability": None, "replicate_agreement": None,
               "hypothesis_d_replicates": None}
    if decisions is not None:
        seed = plan["base_seed"]
        for r in sorted(set(replicate.tolist())):
            summary["per_replicate"][f"r{r}"] = evaluate((replicate == r) & included, costs, oracle,
                                                         rec_class, engine, cohorts["recommender"],
                                                         alpha, n_boot, seed + r, rule)
        summary["pooled"] = evaluate(included, costs, oracle, rec_class,
                                     engine, cohorts["recommender"], alpha, n_boot, seed, rule)
        summary["pooled_all_objects"] = (
            evaluate(np.ones(len(ids), dtype=bool), costs, oracle, rec_class,
                     engine, cohorts["recommender"], alpha, n_boot, seed, rule)
            if excluded.any() else "identical to pooled: no object excluded")
        summary["replicate_agreement"] = replicate_agreement(summary["per_replicate"],
                                                             summary["pooled"])
        reps = summary["per_replicate"].values()
        summary["replicate_variability"] = {
            arm: {"mean_total_regret_usd": float(np.mean([r["arms_total_regret_usd"][arm] for r in reps])),
                  "sd_total_regret_usd": float(np.std([r["arms_total_regret_usd"][arm] for r in reps],
                                                      ddof=1)) if len(reps) > 1 else None}
            for arm in ARMS}
        # Modelled pricing rule (hypothesis D): no training, so only the objects differ
        # between replicates, while each replicate has its own trained classifier.
        rule_reg = [r["hypothesis_d"]["total_regret_usd"]["pricing_rule"] for r in reps]
        summary["replicate_variability"]["pricing_rule"] = {
            "mean_total_regret_usd": float(np.mean(rule_reg)),
            "sd_total_regret_usd": float(np.std(rule_reg, ddof=1)) if len(reps) > 1 else None}
        rec_sd = summary["replicate_variability"]["recommender"]["sd_total_regret_usd"]
        rule_sd = summary["replicate_variability"]["pricing_rule"]["sd_total_regret_usd"]
        summary["hypothesis_d_replicates"] = {
            "recommender_sd_total_regret_usd": rec_sd,
            "pricing_rule_sd_total_regret_usd": rule_sd,
            "pricing_rule_spread_smaller": None if rec_sd is None else bool(rule_sd < rec_sd)}
        summary["replicates_meeting_success_rule"] = int(sum(r["success"]["success"] for r in reps))
        summary["replicates_recommender_beats_pricing_rule"] = int(
            sum(r["hypothesis_d"]["arm_significantly_lower_regret"] for r in reps))
        if complete:
            summary["forecasting"] = live_forecasting(raw, plan, replicate, cohorts["recommender"],
                                                      rec_class, engine, alpha)

    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "data_quality.json").write_text(json.dumps(quality, indent=2))
    with open(out / "per_object.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["object_id", "replicate", "size_bytes", "scheduled_gets", "observed_gets",
                    "oracle_class", "recommended_class",
                    *[f"cost_{a}_usd" for a in ARMS],
                    "lifecycle_first_ia_day", "recommender_first_ia_day", "it_infrequent_days",
                    "pricing_rule_class_modelled", "cost_pricing_rule_modelled_usd",
                    "excluded_from_tests"])
        lc_ia = first_ia_day(placement["lifecycle"]["classes"])
        rec_ia = first_ia_day(placement["recommender"]["classes"])
        it_days = (placement["intelligent_tiering"]["tiers"] == "INFREQUENT").sum(axis=1)
        for i, oid in enumerate(ids):
            w.writerow([oid, int(replicate[i]), int(sizes[i]), int(scheduled[i].sum()),
                        int(reads["gets"]["recommender"][i].sum()), oracle["oracle_class"][i],
                        rec_class[i] if rec_class[i] is not None else "N/A",
                        *[f"{costs[a]['total'][i]:.10f}" for a in ARMS],
                        int(lc_ia[i]), int(rec_ia[i]), int(it_days[i]),
                        rule["recommended_class"][i], f"{rule['cost'][i]:.10f}",
                        int(excluded[i])])
    return {"summary": summary, "quality": quality}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Analyse the live evaluation run")
    parser.add_argument("--raw", default=str(ROOT / "results" / "live" / "raw"))
    parser.add_argument("--out", default=str(ROOT / "results" / "live" / "analysis"))
    args = parser.parse_args()
    result = analyse(Path(args.raw), Path(args.out))
    print(json.dumps({"status": result["summary"]["status"],
                      "days_with_read_record": result["quality"]["days_with_read_record"]}, indent=2))


if __name__ == "__main__":
    main()
