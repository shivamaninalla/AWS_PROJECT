"""Live analysis on a synthetic raw download (no AWS): rules, N/A handling, consistency."""

import csv
import gzip
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest

from src.live.analysis import analyse, pricing_rule_arm
from src.live.plan import build_plan
from src.recommendation.ml_recommender import MLRecommender
from src.simulator.arrival_processes import Cohort
from src.simulator.cost_engine import CostEngine

PILOT = str(Path(__file__).parent.parent / "configs" / "pilot.yaml")
START = date(2026, 10, 10)
FIELDS = "Bucket, Key, Size, LastModifiedDate, StorageClass, ETag, IntelligentTieringAccessTier"


def write_inventory(raw: Path, arm: str, day: int, rows: list, encode_keys: bool = False) -> None:
    taken = datetime.combine(START + timedelta(days=day + 1), datetime.min.time(),
                             tzinfo=timezone.utc) + timedelta(hours=2)
    folder = raw / "inventory" / "bucket" / f"daily-{arm}" / taken.strftime("%Y-%m-%dT%H-%MZ")
    data_key = f"inventory/bucket/daily-{arm}/data/{arm}-{day}.csv.gz"
    (raw / data_key).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw / data_key, "wt", newline="") as fh:
        w = csv.writer(fh)
        for key, cls, tier in rows:
            w.writerow(["bucket", quote(key, safe="") if encode_keys else key, "1", "x", cls, "e",
                        tier])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps({
        "fileSchema": FIELDS, "creationTimestamp": str(int(taken.timestamp() * 1000)),
        "files": [{"key": data_key}]}))


def fake_run(tmp: Path, skip_inventory_days=(), skip_read_days=(), encode_keys=False,
             drop_object_on_day=None, it_tier_name="INFREQUENT", fail_read=None) -> Path:
    raw = tmp / "raw"
    plan_dir = raw / "plan"
    build_plan(PILOT, str(plan_dir))
    plan = json.loads((plan_dir / "plan.json").read_text())
    sched = json.loads((plan_dir / "schedule.json").read_text())
    objs, w, d = sched["objects"], plan["window_days"], plan["decision_day"]
    (raw / "run").mkdir(parents=True)
    (raw / "run" / "start.json").write_text(json.dumps({"start_date": START.isoformat()}))

    gets = np.array([o["daily_gets"] for o in objs])
    for day in range(w):
        if day in skip_read_days:
            continue
        folder = raw / "run" / "days" / f"day-{day:02d}"
        folder.mkdir(parents=True)
        recs = [{"object_id": o["object_id"], "scheduled": o["daily_gets"][day],
                 "arms": {a: {"ok": o["daily_gets"][day], "bytes": 0, "errors": []}
                          for a in ("lifecycle", "intelligent_tiering", "recommender")}}
                for o in objs if o["daily_gets"][day] > 0]
        if fail_read is not None and fail_read[1] == day:  # (object index, day, arm)
            rec = next(r for r in recs if r["object_id"] == objs[fail_read[0]]["object_id"])
            rec["arms"][fail_read[2]]["ok"] -= 1
            rec["arms"][fail_read[2]]["errors"] = ["SlowDown"]
        (folder / "chunk-0000.json").write_text(json.dumps({"objects": recs}))
        (folder / "done.json").write_text("{}")

    cohort = Cohort("x", "x", [o["object_id"] for o in objs],
                    np.array([o["size_bytes"] for o in objs]), gets)
    move = np.zeros(len(objs), dtype=bool)
    for rep in sched["replicates"]:
        members = np.array([o["replicate"] == rep["replicate"] for o in objs])
        sub = Cohort("s", "s", list(np.array(cohort.object_ids)[members]),
                     cohort.size_bytes[members], gets[members])
        move[members] = MLRecommender.load(str(plan_dir / rep["model"])).recommend(sub, d)["move"]
    (raw / "run" / "decision").mkdir(parents=True)
    (raw / "run" / "decision" / "decisions.json").write_text(json.dumps({"decisions": [
        {"object_id": o["object_id"], "move": bool(m), "copy": {"ok": True}}
        for o, m in zip(objs, move)]}))

    it_tiers = CostEngine().intelligent_tiering_tiers(cohort)
    for day in range(w):
        if day in skip_inventory_days:
            continue
        keys = [f"objects/{o['object_id']}" for o in objs]
        lc_rows = [(k, "STANDARD_IA" if day >= 30 else "STANDARD", "") for k in keys]
        if drop_object_on_day == day:
            lc_rows = lc_rows[1:]
        write_inventory(raw, "lifecycle", day, lc_rows, encode_keys)
        write_inventory(raw, "recommender", day, [(k, "STANDARD_IA" if (m and day >= d) else "STANDARD", "")
                                                  for k, m in zip(keys, move)], encode_keys)
        write_inventory(raw, "intelligent_tiering", day,
                        [(k, "INTELLIGENT_TIERING", it_tier_name if t else "FREQUENT")
                         for k, t in zip(keys, it_tiers[:, day])], encode_keys)
    return raw, cohort, move


@pytest.fixture(scope="module")
def perfect(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("live")
    raw, cohort, move = fake_run(tmp)
    return analyse(raw, tmp / "out", n_boot=200), cohort, move


def test_derived_costs_equal_simulation_when_run_matches_plan(perfect):
    result, cohort, move = perfect
    engine = CostEngine()
    pooled = result["summary"]["pooled"]["arms_derived_cost_usd"]
    assert pooled["lifecycle"] == pytest.approx(engine.lifecycle(cohort)["total"].sum())
    assert pooled["intelligent_tiering"] == pytest.approx(engine.intelligent_tiering(cohort)["total"].sum())
    assert pooled["recommender"] == pytest.approx(engine.move_at(cohort, move, 7)["total"].sum())


def test_quality_report_clean_run(perfect):
    q = perfect[0]["quality"]
    assert q["days_without_read_record"] == []
    assert q["executed_gets"]["recommender"] == q["scheduled_gets_per_arm"]
    assert q["placement_day_source"]["lifecycle"] == {"inventory": 45, "carried_forward": 0,
                                                      "setup_record": 0}
    assert perfect[0]["summary"]["status"] == "final"
    assert set(perfect[0]["summary"]["per_replicate"]) == {"r0", "r1"}
    assert perfect[0]["summary"]["replicate_variability"]["recommender"]["sd_total_regret_usd"] is not None


def test_missing_data_is_reported_not_filled(tmp_path):
    raw, _, _ = fake_run(tmp_path, skip_inventory_days=(0, 1, 20), skip_read_days=(12,))
    result = analyse(raw, tmp_path / "out", n_boot=100)
    q = result["quality"]
    assert q["days_without_read_record"] == [12]
    assert q["placement_day_source"]["lifecycle"] == {"inventory": 42, "carried_forward": 1,
                                                      "setup_record": 2}
    assert result["summary"]["status"].startswith("interim")


def test_no_decision_means_na(tmp_path):
    raw, _, _ = fake_run(tmp_path)
    (raw / "run" / "decision" / "decisions.json").unlink()
    result = analyse(raw, tmp_path / "out", n_boot=100)
    assert result["summary"]["pooled"] is None
    assert result["quality"]["copy_failures"] is None
    rows = list(csv.DictReader(open(tmp_path / "out" / "per_object.csv")))
    assert {r["recommended_class"] for r in rows} == {"N/A"}


def test_independent_validation_passes_on_clean_run(tmp_path):
    from src.live.validate import validate
    raw, _, _ = fake_run(tmp_path)
    out = tmp_path / "analysis"
    analyse(raw, out, n_boot=100)
    result = validate(raw, out)
    assert result["all_hard_checks_passed"]
    assert result["checks"]["reproducible"]["passed"]


def test_independent_validation_catches_tampered_output(tmp_path):
    from src.live.validate import validate
    raw, _, _ = fake_run(tmp_path)
    out = tmp_path / "analysis"
    analyse(raw, out, n_boot=100)
    rows = (out / "per_object.csv").read_text().splitlines()
    first = rows[1].split(",")
    first[4] = str(int(first[4]) + 1)  # observed_gets of one object
    rows[1] = ",".join(first)
    (out / "per_object.csv").write_text("\n".join(rows) + "\n")
    result = validate(raw, out)
    assert not result["all_hard_checks_passed"]
    assert result["checks"]["reads_recount"]["mismatches"]


def test_live_forecasting_scored_and_training_reproduced(perfect):
    fc = perfect[0]["summary"]["forecasting"]
    assert fc["status"] == "computed"
    for entry in fc["per_replicate"].values():
        assert entry["classifier_retrain_matches_plan"]
        f = entry["forecast"]
        assert f["daily_abs_error_test"]["n_pairs"] == 45 - 7
        assert f["model_significantly_better_than_naive"] in (True, False)


def test_forecasting_only_for_a_finished_run(tmp_path):
    raw, _, _ = fake_run(tmp_path, skip_read_days=(12,))
    result = analyse(raw, tmp_path / "out", n_boot=50)
    assert "forecasting" not in result["summary"]


def test_url_encoded_inventory_keys_give_the_same_result(tmp_path, perfect):
    raw, _, _ = fake_run(tmp_path, encode_keys=True)
    result = analyse(raw, tmp_path / "out", n_boot=200)
    assert result["summary"]["pooled"]["arms_derived_cost_usd"] == \
        perfect[0]["summary"]["pooled"]["arms_derived_cost_usd"]
    assert result["quality"]["objects_missing_from_inventory_per_day"]["lifecycle"] == {}


def test_object_missing_from_inventory_fails_the_checks(tmp_path):
    from src.live.validate import validate
    raw, _, _ = fake_run(tmp_path, drop_object_on_day=31)
    analyse(raw, tmp_path / "out", n_boot=50)
    result = validate(raw, tmp_path / "out")
    assert result["checks"]["inventory_integrity"]["passed"] is False
    assert result["checks"]["inventory_integrity"]["per_arm"]["lifecycle"]["days_with_missing_objects"] == {"31": 1}
    assert not result["all_hard_checks_passed"]


def test_unexpected_tier_value_fails_the_checks(tmp_path):
    from src.live.validate import validate
    raw, _, _ = fake_run(tmp_path, it_tier_name="INFREQUENT_ACCESS")
    analyse(raw, tmp_path / "out", n_boot=50)
    result = validate(raw, tmp_path / "out")
    per_arm = result["checks"]["inventory_integrity"]["per_arm"]
    assert per_arm["intelligent_tiering"]["unexpected_values"]["tier"] == ["INFREQUENT_ACCESS"]
    assert not result["all_hard_checks_passed"]


def test_pricing_rule_uses_only_days_before_the_decision(perfect):
    _, cohort, _ = perfect
    engine = CostEngine()
    base = pricing_rule_arm(engine, cohort, 7)
    later = cohort.gets.copy()
    later[:, 7:] = 50  # change every read after the decision day
    changed = pricing_rule_arm(engine, Cohort("x", "x", cohort.object_ids, cohort.size_bytes, later), 7)
    assert (base["recommended_class"] == changed["recommended_class"]).all()


def test_hypothesis_d_in_live_summary(perfect):
    result, cohort, _ = perfect
    pooled = result["summary"]["pooled"]
    rule = pricing_rule_arm(CostEngine(), cohort, 7)
    assert pooled["modelled_pricing_rule_cost_usd"] == pytest.approx(rule["cost"].sum())
    hd = pooled["hypothesis_d"]
    assert (hd["arm"], hd["against"]) == ("recommender", "pricing_rule")
    assert hd["bootstrap_saving"]["total"] == pytest.approx(
        rule["cost"].sum() - pooled["arms_derived_cost_usd"]["recommender"])
    for rep in result["summary"]["per_replicate"].values():
        assert "hypothesis_d" in rep
    assert "pricing_rule" in pooled["accuracy_vs_oracle"]
    assert set(pooled["arms_derived_cost_usd"]) == {"lifecycle", "intelligent_tiering", "recommender"}


def test_clean_run_excludes_nothing_and_pooled_is_primary(perfect):
    summary = perfect[0]["summary"]
    assert summary["analysis_rules"]["primary_result"] == "pooled"
    assert summary["n_objects_excluded"] == 0
    assert summary["pooled_all_objects"] == "identical to pooled: no object excluded"
    assert perfect[0]["quality"]["objects_excluded_from_tests"] == []


def test_replicate_agreement_reported_for_each_hypothesis(perfect):
    summary = perfect[0]["summary"]
    agree = summary["replicate_agreement"]
    assert set(agree) == {"A_vs_lifecycle", "B_vs_intelligent_tiering", "C_vs_always_standard",
                          "C_vs_always_standard_ia", "D_vs_pricing_rule"}
    n = len(summary["per_replicate"])
    for a in agree.values():
        assert a["replicates"] == n
        assert 0 <= a["replicates_same_direction_as_pooled"] <= n
        # Consistent (rule made precise 30 October 2026): every replicate has the pooled sign.
        assert a["consistent_across_replicates"] == (a["replicates_same_direction_as_pooled"] == n)


def test_consistency_needs_every_replicate_to_share_the_pooled_sign():
    from src.live.analysis import replicate_agreement

    def res(rec, lc):
        return {"arms_total_regret_usd": {"recommender": rec, "lifecycle": lc,
                                          "intelligent_tiering": lc},
                "success": {"beats": {"lifecycle": False, "intelligent_tiering": False}},
                "mcnemar": {f"recommender_vs_{b}": {"accuracy_a": 0.5, "accuracy_b": 0.4,
                                                     "significant": False}
                            for b in ("always_standard", "always_standard_ia")},
                "hypothesis_d": {"arm_lower_regret": True, "arm_significantly_lower_regret": False}}

    two_of_three = {"r0": res(1, 2), "r1": res(1, 2), "r2": res(3, 2)}
    a = replicate_agreement(two_of_three, res(5, 6))["A_vs_lifecycle"]
    assert a["replicates_same_direction_as_pooled"] == 2 and not a["consistent_across_replicates"]
    all_three = {"r0": res(1, 2), "r1": res(1, 2), "r2": res(1, 2)}
    assert replicate_agreement(all_three, res(3, 6))["A_vs_lifecycle"]["consistent_across_replicates"]


def test_pricing_rule_spread_reported_next_to_recommender(perfect):
    summary = perfect[0]["summary"]
    rule = summary["replicate_variability"]["pricing_rule"]
    assert rule["sd_total_regret_usd"] is not None and rule["sd_total_regret_usd"] >= 0
    d = summary["hypothesis_d_replicates"]
    assert d["recommender_sd_total_regret_usd"] == \
        summary["replicate_variability"]["recommender"]["sd_total_regret_usd"]
    assert isinstance(d["pricing_rule_spread_smaller"], bool)


def test_failed_read_excludes_the_object_from_the_tests(tmp_path):
    from src.live.validate import validate
    raw, _, _ = fake_run(tmp_path)
    objs = json.loads((raw / "plan" / "schedule.json").read_text())["objects"]
    i, day = next((i, d) for i, o in enumerate(objs) for d in range(7, 45) if o["daily_gets"][d] > 0)
    raw2, _, _ = fake_run(tmp_path / "f", fail_read=(i, day, "lifecycle"))
    out = tmp_path / "out"
    result = analyse(raw2, out, n_boot=100)
    summary = result["summary"]
    assert result["quality"]["objects_excluded_from_tests"] == [objs[i]["object_id"]]
    assert summary["n_objects_excluded"] == 1
    assert summary["pooled"]["n_objects"] == len(objs) - 1
    assert summary["pooled_all_objects"]["n_objects"] == len(objs)
    assert sum(r["n_objects"] for r in summary["per_replicate"].values()) == len(objs) - 1
    assert validate(raw2, out)["checks"]["totals"]["passed"]


def test_missed_day_excludes_no_object(tmp_path):
    raw, _, _ = fake_run(tmp_path, skip_read_days=(20,))
    result = analyse(raw, tmp_path / "out", n_boot=100)
    assert result["quality"]["days_without_read_record"] == [20]
    assert result["summary"]["n_objects_excluded"] == 0
