"""
Independent validation of the live analysis (run after src.live.analysis).

Each check recomputes a reported number by a different route than the analysis:
1. reads:        GETs per object re-counted directly from the raw Lambda chunk records
                 must equal observed_gets in per_object.csv;
2. totals:       per-arm cost totals (and the modelled pricing-rule total) re-summed from
                 per_object.csv must equal summary.json;
3. reproducible: the analysis is run again into a temporary folder; summary.json,
                 data_quality.json and per_object.csv must be byte-identical;
4. access logs:  per-day GETs counted by S3 server access logs vs the Lambda records
                 (S3 delivers access logs on a best-effort basis, so differences are
                 reported, not corrected);
5. coverage:     days whose storage class came from an inventory snapshot, versus days
                 carried forward or taken from the setup record;
6. inventory:    no missing inventory data file, no plan object missing from a snapshot that
                 was used, and no storage class or tier value outside the expected set.
Writes results/live/analysis/validation.json; exits 1 if check 1, 2, 3 or 6 fails.

Usage:
  python -m src.live.validate
"""

import csv
import json
import tempfile
from collections import defaultdict
from pathlib import Path

from src.live.analysis import ARMS, analyse

ROOT = Path(__file__).resolve().parents[2]


def recount_reads(raw: Path) -> dict:
    counts = defaultdict(int)
    for chunk in (raw / "run" / "days").glob("day-*/chunk-*.json"):
        for rec in json.loads(chunk.read_text())["objects"]:
            counts[rec["object_id"]] += rec["arms"]["recommender"]["ok"]
    return counts


def validate(raw: Path, analysis_dir: Path) -> dict:
    summary = json.loads((analysis_dir / "summary.json").read_text())
    quality = json.loads((analysis_dir / "data_quality.json").read_text())
    rows = list(csv.DictReader(open(analysis_dir / "per_object.csv", newline="")))
    checks = {}

    recount = recount_reads(raw)
    bad = [r["object_id"] for r in rows if int(r["observed_gets"]) != recount.get(r["object_id"], 0)]
    checks["reads_recount"] = {"passed": not bad, "objects_compared": len(rows), "mismatches": bad}

    if summary["pooled"] is None:
        checks["totals"] = {"passed": None, "note": "N/A: no decision record, so no pooled summary"}
    else:
        diffs = {}
        # The pooled result covers the objects not excluded from the tests.
        kept = [r for r in rows if r["excluded_from_tests"] == "0"]
        for arm in ARMS:
            resum = sum(float(r[f"cost_{arm}_usd"]) for r in kept)
            reported = summary["pooled"]["arms_derived_cost_usd"][arm]
            diffs[arm] = {"resummed": resum, "reported": reported,
                          "abs_diff": abs(resum - reported)}
        # Modelled pricing-rule arm of hypothesis D.
        resum = sum(float(r["cost_pricing_rule_modelled_usd"]) for r in kept)
        reported = summary["pooled"]["modelled_pricing_rule_cost_usd"]
        diffs["pricing_rule_modelled"] = {"resummed": resum, "reported": reported,
                                          "abs_diff": abs(resum - reported)}
        # per_object.csv stores 10 decimals; allow that rounding over all objects.
        tolerance = 1e-10 * len(kept)
        checks["totals"] = {"passed": all(d["abs_diff"] <= tolerance for d in diffs.values()),
                            "tolerance_usd": tolerance, "arms": diffs}

    with tempfile.TemporaryDirectory() as tmp:
        settings = summary["analysis_settings"]
        analyse(raw, Path(tmp), alpha=settings["alpha"], n_boot=settings["bootstrap_resamples"])
        same = {name: (Path(tmp) / name).read_bytes() == (analysis_dir / name).read_bytes()
                for name in ("summary.json", "data_quality.json", "per_object.csv")}
    checks["reproducible"] = {"passed": all(same.values()), "files": same}

    access = quality["access_log_gets_per_day"]
    checks["access_logs_vs_lambda"] = {
        "passed": None,
        "note": "reported only; S3 server access logs are best-effort",
        "mismatch_days": quality["lambda_vs_access_log_mismatch_days"],
        "access_log_total": {arm: sum(access[arm]) for arm in ARMS},
        "lambda_total": quality["executed_gets"]}
    checks["placement_coverage"] = {"passed": None, "day_source": quality["placement_day_source"],
                                    "inventory_snapshots": quality["inventory_snapshots"]}

    problems = {arm: {"missing_files": quality["missing_inventory_files"][arm],
                      "days_with_missing_objects": quality["objects_missing_from_inventory_per_day"][arm],
                      "unexpected_values": quality["unexpected_inventory_values"][arm]}
                for arm in ARMS}
    clean = all(not p["missing_files"] and not p["days_with_missing_objects"]
                and not p["unexpected_values"]["storage_class"] and not p["unexpected_values"]["tier"]
                for p in problems.values())
    checks["inventory_integrity"] = {"passed": clean, "per_arm": problems}

    hard = [checks[k]["passed"] for k in ("reads_recount", "totals", "reproducible",
                                          "inventory_integrity")]
    result = {"all_hard_checks_passed": all(p is not False for p in hard) and any(p for p in hard),
              "checks": checks}
    (analysis_dir / "validation.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    import argparse
    import sys
    parser = argparse.ArgumentParser(description="Independent validation of the live analysis")
    parser.add_argument("--raw", default=str(ROOT / "results" / "live" / "raw"))
    parser.add_argument("--analysis", default=str(ROOT / "results" / "live" / "analysis"))
    args = parser.parse_args()
    result = validate(Path(args.raw), Path(args.analysis))
    print(json.dumps({k: v["passed"] for k, v in result["checks"].items()}, indent=2))
    sys.exit(0 if result["all_hard_checks_passed"] else 1)


if __name__ == "__main__":
    main()
