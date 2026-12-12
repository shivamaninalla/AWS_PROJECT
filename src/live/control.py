"""
Control the live evaluation run from the laptop (after `terraform apply`).

  python -m src.live.control smoke      pre-run check of the whole chain under a smoke namespace
  python -m src.live.control start      upload all objects (day 0), record the start date, run day-0 reads
  python -m src.live.control status     days completed, reads executed vs scheduled, decision summary
  python -m src.live.control check      daily health check -> results/live/monitoring_log.jsonl
  python -m src.live.control verify-decision   independent re-computation of the day-7 decision
  python -m src.live.control download   copy every record from the results bucket to results/live/

Bucket and function names are read from `terraform output`.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore.config import Config

ROOT = Path(__file__).resolve().parents[2]
TF_DIR = ROOT / "terraform"
SETUP_SLICE = 100


def tf_outputs() -> dict:
    out = subprocess.run(["terraform", f"-chdir={TF_DIR}", "output", "-json"], check=True,
                         capture_output=True, text=True).stdout
    return {k: v["value"] for k, v in json.loads(out).items()}


class Live:
    def __init__(self):
        self.out = tf_outputs()
        cfg = Config(read_timeout=910, connect_timeout=10, retries={"max_attempts": 0})
        self.lam = boto3.client("lambda", region_name=self.out["region"], config=cfg)
        self.s3 = boto3.client("s3", region_name=self.out["region"])
        self.results = self.out["results_bucket"]

    def invoke(self, function: str, event: dict) -> dict:
        resp = self.lam.invoke(FunctionName=self.out[function], Payload=json.dumps(event).encode())
        payload = json.loads(resp["Payload"].read() or b"null")
        if resp.get("FunctionError"):
            raise RuntimeError(f"{function} failed for {event}: {payload}")
        return payload

    def get_json(self, key: str):
        try:
            return json.loads(self.s3.get_object(Bucket=self.results, Key=key)["Body"].read())
        except self.s3.exceptions.NoSuchKey:
            return None

    def put_json(self, key: str, payload) -> None:
        self.s3.put_object(Bucket=self.results, Key=key, Body=json.dumps(payload).encode())

    def schedule(self) -> dict:
        return self.get_json("plan/schedule.json")


def today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def local_predictions(live: Live, sched: dict, decision_day: int) -> dict:
    """Independent check: the frozen models from S3 applied on the laptop to the scheduled reads."""
    import tempfile

    import numpy as np

    from src.recommendation.ml_recommender import MLRecommender
    from src.simulator.arrival_processes import Cohort

    preds = {}
    with tempfile.TemporaryDirectory() as tmp:
        for rep in sched["replicates"]:
            folder = Path(tmp) / rep["model"]
            folder.mkdir(parents=True)
            for name in ("model.json", "settings.json"):
                live.s3.download_file(live.results, f"plan/{rep['model']}/{name}", str(folder / name))
            objs = [o for o in sched["objects"] if o["replicate"] == rep["replicate"]]
            gets = np.array([o["daily_gets"] for o in objs])
            gets[:, decision_day:] = 0  # the model may only see days 0 .. d-1
            cohort = Cohort("l", "l", [o["object_id"] for o in objs],
                            np.array([o["size_bytes"] for o in objs]), gets)
            rec = MLRecommender.load(str(folder)).recommend(cohort, decision_day)
            for o, move, score in zip(objs, rec["move"], rec["score"]):
                preds[o["object_id"]] = (bool(move), float(score))
    return preds


def cmd_smoke(live: Live, ns: str) -> int:
    """
    End-to-end check in AWS under a smoke namespace (its own key prefix, so it is excluded
    from the run): per replicate one object the model moves and one it keeps. The start
    date is set 7 days back, days 0-6 are executed late, then day 7 runs the decision.
    Checks: identical ETags across arms; reads executed == scheduled; the Lambda's
    decisions and scores equal an independent prediction on the laptop; moved objects are
    STANDARD_IA and kept ones STANDARD; Intelligent-Tiering objects are in that class.
    """
    sched = live.schedule()
    decision_day = live.get_json("plan/plan.json")["decision_day"]
    preds = local_predictions(live, sched, decision_day)
    ids = []
    for rep in sched["replicates"]:
        members = [o["object_id"] for o in sched["objects"] if o["replicate"] == rep["replicate"]]
        for wanted in (True, False):
            pick = next((oid for oid in members if preds[oid][0] == wanted), None)
            if pick:
                ids.append(pick)
    start = (datetime.now(timezone.utc).date() - timedelta(days=decision_day)).isoformat()
    live.put_json(f"{ns}start.json", {"start_date": start, "object_ids": ids,
                                      "note": "pre-run check; not part of the evaluation run"})
    print("setup:", live.invoke("setup_function", {"namespace": ns, "object_ids": ids}))
    for day in range(decision_day + 1):
        result = live.invoke("daily_function", {"namespace": ns, "day": day, "allow_late": True})
        print(f"day {day}:", {k: result.get(k) for k in ("status", "scheduled_per_arm", "executed",
                                                            "errors")})

    problems = []
    for item in live.s3.list_objects_v2(Bucket=live.results, Prefix=f"{ns}setup/").get("Contents", []):
        problems += [f"ETag differs: {m}" for m in live.get_json(item["Key"])["etag_mismatch"]]
    for day in range(decision_day + 1):
        done = live.get_json(f"{ns}days/day-{day:02d}/done.json")
        if done is None:
            problems.append(f"day {day} has no record")
            continue
        for arm, n in done["executed"].items():
            if n != done["scheduled_per_arm"]:
                problems.append(f"day {day} {arm}: executed {n} != scheduled {done['scheduled_per_arm']}")
    decisions = live.get_json(f"{ns}decision/decisions.json")
    if decisions is None:
        problems.append("no decision record")
    else:
        for d in decisions["decisions"]:
            head = live.s3.head_object(Bucket=live.out["buckets"]["recommender"],
                                       Key=f"{ns}{d['object_id']}")
            actual = head.get("StorageClass", "STANDARD")
            expected = "STANDARD_IA" if d["move"] else "STANDARD"
            local_move, local_score = preds[d["object_id"]]
            print(f"  {d['object_id']}: lambda score {d['score']:.6f} move {d['move']} | "
                  f"laptop score {local_score:.6f} move {local_move} | class in S3 {actual}")
            if actual != expected:
                problems.append(f"{d['object_id']}: class {actual}, expected {expected}")
            if d["move"] != local_move or abs(d["score"] - local_score) > 1e-6:
                problems.append(f"{d['object_id']}: Lambda decision differs from laptop prediction")
        if not any(d["move"] for d in decisions["decisions"]):
            problems.append("no object was moved, so the copy to STANDARD_IA was not exercised")
    for object_id in ids:
        head = live.s3.head_object(Bucket=live.out["buckets"]["intelligent_tiering"],
                                   Key=f"{ns}{object_id}")
        if head.get("StorageClass") != "INTELLIGENT_TIERING":
            problems.append(f"{object_id}: IT arm class {head.get('StorageClass')}")
    print("SMOKE CHECK:", "PASSED" if not problems else "FAILED")
    for p in problems:
        print("  -", p)
    return 1 if problems else 0


def cmd_start(live: Live) -> int:
    if live.get_json("run/start.json") is not None:
        print("The evaluation run has already started:", live.get_json("run/start.json"))
        return 1
    n = len(live.schedule()["objects"])
    day0 = today()
    for start in range(0, n, SETUP_SLICE):
        result = live.invoke("setup_function", {"namespace": "run/", "start": start,
                                                "end": min(start + SETUP_SLICE, n)})
        print(f"setup {start}-{min(start + SETUP_SLICE, n)}:", result)
    if today() != day0:
        print("Upload crossed midnight UTC; stop and review before starting.")
        return 1
    live.put_json("run/start.json", {"start_date": day0,
                                     "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                     "plan_sha256": live.get_json("plan/plan.json")["sha256"]})
    print("day 0:", live.invoke("daily_function", {"namespace": "run/"}))
    return 0


def cmd_status(live: Live) -> int:
    start = live.get_json("run/start.json")
    if start is None:
        print("Not started.")
        return 0
    plan = live.get_json("plan/plan.json")
    print(f"Start date (day 0): {start['start_date']}; window {plan['window_days']} days")
    for day in range(plan["window_days"]):
        done = live.get_json(f"run/days/day-{day:02d}/done.json")
        if done is None:
            continue
        print(f"  day {day:2d} {done['date_utc']}{' LATE' if done['late'] else ''}: "
              f"scheduled {done['scheduled_per_arm']}, executed {done['executed']}, "
              f"errors {done['errors']}, {done['duration_s']} s")
    decision = live.get_json("run/decision/done.json")
    print("Decision:", decision if decision else "not yet made")
    return 0


def cmd_download(live: Live, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    # deploy/ holds the Lambda layer and code package (build outputs, not evidence; the
    # deployed code is kept as results/live/deployed_lambda_code.zip), so it is not copied.
    return subprocess.run(["aws", "s3", "sync", f"s3://{live.results}", str(dest),
                           "--exclude", "deploy/*", "--region", live.out["region"]]).returncode


def recorded_reads(live: Live, ns: str, days: range) -> dict:
    """Successful GETs per object and arm for the given days, from the Lambda records."""
    out = {}
    for day in days:
        prefix = f"{ns}days/day-{day:02d}/chunk-"
        for item in live.s3.list_objects_v2(Bucket=live.results, Prefix=prefix).get("Contents", []):
            for rec in live.get_json(item["Key"])["objects"]:
                per = out.setdefault(rec["object_id"], {})
                for arm, a in rec["arms"].items():
                    per.setdefault(arm, [0] * len(days))[day - days.start] = a["ok"]
    return out


def bucket_classes(live: Live, arm: str, prefix: str = "objects/") -> dict:
    """Storage class of every object in an arm bucket, from an S3 listing."""
    classes = {}
    for page in live.s3.get_paginator("list_objects_v2").paginate(
            Bucket=live.out["buckets"][arm], Prefix=prefix):
        for item in page.get("Contents", []):
            classes[item["Key"]] = item.get("StorageClass", "STANDARD")
    return classes


def cmd_check(live: Live) -> int:
    """
    Daily health check of the evaluation run (read-only). Appends one line to
    results/live/monitoring_log.jsonl and exits 1 if any problem is found.
    """
    now = datetime.now(timezone.utc)
    start = live.get_json("run/start.json")
    plan = live.get_json("plan/plan.json")
    sched = live.schedule()
    problems, notes = [], []
    day_today = (now.date() - datetime.fromisoformat(start["start_date"]).date()).days
    # The daily job runs at 06:00 UTC; before 07:00 UTC today's day is not expected yet.
    last_expected = min(day_today if now.hour >= 7 else day_today - 1, plan["window_days"] - 1)
    days = []
    for day in range(last_expected + 1):
        done = live.get_json(f"run/days/day-{day:02d}/done.json")
        if done is None:
            problems.append(f"day {day}: no completed read record")
            continue
        days.append({"day": day, "late": done["late"], "scheduled": done["scheduled_per_arm"],
                     "executed": done["executed"], "errors": done["errors"]})
        if done["errors"]:
            problems.append(f"day {day}: {done['errors']} failed reads")
        for arm, n in done["executed"].items():
            if n != done["scheduled_per_arm"]:
                problems.append(f"day {day} {arm}: executed {n} != scheduled {done['scheduled_per_arm']}")
        if done["late"]:
            notes.append(f"day {day} was run late")

    decision = live.get_json("run/decision/done.json")
    listing = {}
    if decision is not None or last_expected >= 30:
        listing = {arm: bucket_classes(live, arm) for arm in live.out["buckets"]}
    if last_expected >= plan["decision_day"]:
        if decision is None:
            problems.append("decision day passed but no decision record")
        else:
            if decision["copy_failures"]:
                problems.append(f"{len(decision['copy_failures'])} copies to STANDARD_IA failed")
            ia = sum(1 for c in listing["recommender"].values() if c == "STANDARD_IA")
            if ia != decision["moved"]:
                problems.append(f"recommender bucket has {ia} STANDARD_IA objects, decision moved {decision['moved']}")
    n_objects = len(sched["objects"])
    for arm, classes in listing.items():
        if len(classes) != n_objects:
            problems.append(f"{arm}: {len(classes)} objects listed, expected {n_objects}")

    inventory_keys = [item["Key"] for page in live.s3.get_paginator("list_objects_v2").paginate(
        Bucket=live.results, Prefix="inventory/") for item in page.get("Contents", [])]
    inventory = {}
    for arm in live.out["buckets"]:
        inventory[arm] = sum(1 for k in inventory_keys if f"/daily-{arm}/" in k
                             and k.endswith("manifest.json"))
        if day_today >= 3 and inventory[arm] == 0:
            problems.append(f"{arm}: no S3 Inventory report yet (expected within 48 hours)")
    access = {arm: live.s3.list_objects_v2(Bucket=live.results, Prefix=f"access-logs/{arm}/",
                                           MaxKeys=5).get("KeyCount", 0) for arm in live.out["buckets"]}
    for arm, n in access.items():
        if day_today >= 1 and n == 0:
            problems.append(f"{arm}: no server access logs delivered")

    cw = boto3.client("cloudwatch", region_name=live.out["region"])
    alarms = {a["AlarmName"]: a["StateValue"] for a in cw.describe_alarms(
        AlarmNamePrefix="s3-pred-opt")["MetricAlarms"]}
    for name, state in alarms.items():
        if state == "ALARM":
            problems.append(f"alarm {name} is in ALARM")
    sns = boto3.client("sns", region_name=live.out["region"])
    subs = [s["SubscriptionArn"] for s in sns.list_subscriptions_by_topic(
        TopicArn=live.out["alert_topic"])["Subscriptions"]]
    if "PendingConfirmation" in subs:
        notes.append("alert email subscription not yet confirmed by the user")

    cost = None
    try:
        ce = boto3.client("ce", region_name="us-east-1")
        month_start = now.date().replace(day=1).isoformat()
        end = (now.date() + timedelta(days=1)).isoformat()
        resp = ce.get_cost_and_usage(TimePeriod={"Start": month_start, "End": end},
                                     Granularity="MONTHLY", Metrics=["UnblendedCost"])
        cost = float(resp["ResultsByTime"][0]["Total"]["UnblendedCost"]["Amount"])
    except Exception as exc:  # cost is informational; recorded as N/A when unavailable
        notes.append(f"cost to date unavailable: {type(exc).__name__}")

    entry = {"checked_utc": now.isoformat(timespec="seconds"), "day_today": day_today,
             "last_expected_day": last_expected, "days": days,
             "decision": decision, "storage_classes": {
                 arm: {c: sum(1 for x in v.values() if x == c) for c in set(v.values())}
                 for arm, v in listing.items()} or None,
             "inventory_manifests": inventory, "access_log_files_seen": access,
             "alarms": alarms, "account_cost_month_to_date_usd": cost,
             "problems": problems, "notes": notes}
    log = ROOT / "results" / "live" / "monitoring_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as fh:
        fh.write(json.dumps(entry) + "\n")
    print(json.dumps({k: entry[k] for k in ("checked_utc", "day_today", "problems", "notes",
                                            "inventory_manifests", "account_cost_month_to_date_usd")},
                     indent=2))
    return 1 if problems else 0


def cmd_verify_decision(live: Live) -> int:
    """
    Independent check of the day-7 decision: the frozen models from S3, applied on the
    laptop to the reads recorded for days 0-6, must give the same decision and score as
    the Lambda for every object. Writes results/live/decision_verification.json.
    """
    import tempfile

    import numpy as np

    from src.recommendation.ml_recommender import MLRecommender
    from src.simulator.arrival_processes import Cohort

    sched = live.schedule()
    d = live.get_json("plan/plan.json")["decision_day"]
    lambda_dec = live.get_json("run/decision/decisions.json")
    if lambda_dec is None:
        print("No decision record yet.")
        return 1
    by_id = {x["object_id"]: x for x in lambda_dec["decisions"]}
    reads = recorded_reads(live, "run/", range(d))
    mismatches, compared = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for rep in sched["replicates"]:
            folder = Path(tmp) / rep["model"]
            folder.mkdir(parents=True)
            for name in ("model.json", "settings.json"):
                live.s3.download_file(live.results, f"plan/{rep['model']}/{name}", str(folder / name))
            objs = [o for o in sched["objects"] if o["replicate"] == rep["replicate"]]
            gets = np.zeros((len(objs), sched["window_days"]), dtype=np.int64)
            for i, o in enumerate(objs):
                gets[i, :d] = reads.get(o["object_id"], {}).get("recommender", [0] * d)
            cohort = Cohort("v", "v", [o["object_id"] for o in objs],
                            np.array([o["size_bytes"] for o in objs]), gets)
            rec = MLRecommender.load(str(folder)).recommend(cohort, d)
            for o, move, score in zip(objs, rec["move"], rec["score"]):
                compared += 1
                lam = by_id[o["object_id"]]
                if lam["move"] != bool(move) or abs(lam["score"] - float(score)) > 1e-6:
                    mismatches.append(o["object_id"])
    moved = {f"r{r['replicate']}": sum(1 for x in lambda_dec["decisions"]
                                       if x["replicate"] == r["replicate"] and x["move"])
             for r in sched["replicates"]}
    result = {"checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "objects_compared": compared, "mismatches": mismatches,
              "moved_per_replicate": moved,
              "copy_failures": [x["object_id"] for x in lambda_dec["decisions"]
                                if x["move"] and not x["copy"]["ok"]]}
    path = ROOT / "results" / "live" / "decision_verification.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "mismatches"}, indent=2),
          "mismatches:", len(mismatches))
    return 1 if mismatches or result["copy_failures"] else 0


def main():
    parser = argparse.ArgumentParser(description="Control the live evaluation run")
    parser.add_argument("command", choices=["smoke", "start", "status", "check",
                                            "verify-decision", "download"])
    parser.add_argument("--dest", default=str(ROOT / "results" / "live" / "raw"))
    parser.add_argument("--namespace", default="smoke2/", help="smoke check namespace")
    args = parser.parse_args()
    live = Live()
    if args.command == "smoke":
        sys.exit(cmd_smoke(live, args.namespace))
    if args.command == "start":
        sys.exit(cmd_start(live))
    if args.command == "status":
        sys.exit(cmd_status(live))
    if args.command == "check":
        sys.exit(cmd_check(live))
    if args.command == "verify-decision":
        sys.exit(cmd_verify_decision(live))
    sys.exit(cmd_download(live, Path(args.dest)))


if __name__ == "__main__":
    main()
