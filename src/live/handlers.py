"""
AWS Lambda handlers for the live evaluation run.

Three arms receive identical objects (same keys, sizes and bytes) and identical
daily reads; only the placement policy differs:
- lifecycle:            uploaded to STANDARD; a Lifecycle rule moves it to STANDARD_IA at 30 days;
- intelligent_tiering:  uploaded to INTELLIGENT_TIERING (archive tiers off);
- recommender:          uploaded to STANDARD; on the decision day the trained classifier
                        (src.recommendation.ml_recommender, loaded unchanged from the plan;
                        one model per replicate) decides which objects are copied in place
                        to STANDARD_IA.

Everything the handlers do is recorded in the results bucket under a namespace
("run/" for the evaluation run, "smoke/" for the pre-run check):
  <ns>start.json                      start date (day 0) of the run
  <ns>setup/part-XXXXX.json           per-object upload records (ETag per arm, time)
  <ns>days/day-XX/chunk-XXXX.json     per-object reads executed per arm (count, bytes, errors)
  <ns>days/day-XX/done.json           day summary
  <ns>decision/decisions.json         per-object classifier score, decision, copy result

Rules fixed before the run:
- Days are UTC calendar days counted from the start date (day 0 = upload day).
- A day's reads run once. A finished day is never re-run; an interrupted day resumes
  at the first chunk without a record.
- The decision uses only reads recorded for days 0 .. decision_day - 1. If any of those
  days has no record, no decision is made and the Lambda fails (alert), rather than
  guessing the missing reads.
- Failures are recorded, not hidden: errors are written to the logs and make the
  invocation fail so that the CloudWatch alarm sends an email.
"""

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone

import boto3
from botocore.config import Config

ARMS = {
    "lifecycle": ("BUCKET_LIFECYCLE", "STANDARD"),
    "intelligent_tiering": ("BUCKET_INTELLIGENT_TIERING", "INTELLIGENT_TIERING"),
    "recommender": ("BUCKET_RECOMMENDER", "STANDARD"),
}
OBJECT_PREFIX = {"run/": "objects/"}  # any other namespace (smoke checks) uses its own name
CHUNK_SIZE = 50
THREADS = int(os.environ.get("READ_THREADS", "32"))
SAFETY_MS = 90_000

_s3 = None
_plan_cache = {}


def s3():
    global _s3
    if _s3 is None:
        _s3 = boto3.client("s3", config=Config(max_pool_connections=THREADS * 2,
                                                retries={"max_attempts": 5, "mode": "standard"}))
    return _s3


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def results_bucket() -> str:
    return os.environ["RESULTS_BUCKET"]


def arm_bucket(arm: str) -> str:
    return os.environ[ARMS[arm][0]]


def read_json(key: str):
    try:
        body = s3().get_object(Bucket=results_bucket(), Key=key)["Body"].read()
    except s3().exceptions.NoSuchKey:
        return None
    return json.loads(body)


def write_json(key: str, payload) -> None:
    s3().put_object(Bucket=results_bucket(), Key=key, Body=json.dumps(payload).encode(),
                    ContentType="application/json")


def exists(key: str) -> bool:
    try:
        s3().head_object(Bucket=results_bucket(), Key=key)
        return True
    except Exception:
        return False


def load_plan() -> dict:
    """Plan, schedule and model files from the results bucket, checked against plan.json hashes."""
    if _plan_cache:
        return _plan_cache
    plan = read_json("plan/plan.json")
    local = {}
    for name in [n for n in plan["sha256"] if not n.startswith("configs/")]:
        data = s3().get_object(Bucket=results_bucket(), Key=f"plan/{name}")["Body"].read()
        if hashlib.sha256(data).hexdigest() != plan["sha256"][name]:
            raise RuntimeError(f"plan/{name} does not match its hash in plan.json")
        path = f"/tmp/plan/{name}"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        local[name] = path
    with open(local["schedule.json"]) as f:
        schedule = json.load(f)
    _plan_cache.update(plan=plan, schedule=schedule, plan_dir="/tmp/plan")
    return _plan_cache


def select_objects(schedule: dict, ns: str, object_ids=None) -> list:
    """Schedule rows of the namespace: all objects for the run, a named subset for smoke."""
    rows = list(enumerate(schedule["objects"]))  # (position, object record)
    if object_ids is not None:
        wanted = set(object_ids)
        rows = [(i, o) for i, o in rows if o["object_id"] in wanted]
    return rows


def object_key(ns: str, object_id: str) -> str:
    return f"{OBJECT_PREFIX.get(ns, ns)}{object_id}"


def object_body(seed: int, index: int, size: int) -> bytes:
    """Deterministic random content: the same bytes for every arm, reproducible from the plan."""
    import numpy as np
    return np.random.default_rng([seed, index]).bytes(size)


# --- setup -------------------------------------------------------------------------------------

def setup_handler(event, context):
    """Upload objects [start, end) of the schedule to all three arms."""
    ns = event.get("namespace", "run/")
    p = load_plan()
    rows = select_objects(p["schedule"], ns, event.get("object_ids"))
    start, end = int(event.get("start", 0)), int(event.get("end", len(rows)))
    log_key = f"{ns}setup/part-{start:05d}-{end:05d}.json"
    if exists(log_key) and not event.get("force"):
        return {"status": "already_done", "log": log_key}

    def upload(row):
        _, obj = row
        body = object_body(obj["seed"], obj["index"], obj["size_bytes"])
        record = {"object_id": obj["object_id"], "replicate": obj["replicate"],
                  "size_bytes": obj["size_bytes"], "arms": {}}
        for arm, (_, storage_class) in ARMS.items():
            resp = s3().put_object(Bucket=arm_bucket(arm), Key=object_key(ns, obj["object_id"]),
                                   Body=body, StorageClass=storage_class)
            record["arms"][arm] = {"etag": resp["ETag"].strip('"'),
                                   "storage_class": storage_class, "put_utc": now_utc()}
        return record

    with ThreadPoolExecutor(max_workers=min(THREADS, 16)) as pool:
        records = list(pool.map(upload, rows[start:end]))
    mismatched = [r["object_id"] for r in records
                  if len({a["etag"] for a in r["arms"].values()}) != 1]
    write_json(log_key, {"namespace": ns, "written_utc": now_utc(), "objects": records,
                         "etag_mismatch": mismatched})
    if mismatched:
        raise RuntimeError(f"Different content across arms for {mismatched}")
    return {"status": "ok", "uploaded": len(records), "log": log_key}


# --- daily reads and decision ------------------------------------------------------------------

def day_index(start_date: str, today: date) -> int:
    return (today - date.fromisoformat(start_date)).days


def chunks(rows: list) -> list:
    return [rows[i:i + CHUNK_SIZE] for i in range(0, len(rows), CHUNK_SIZE)]


def read_object(arm: str, key: str) -> dict:
    """One GET that reads the whole body (so retrieval is charged as for a real read)."""
    try:
        resp = s3().get_object(Bucket=arm_bucket(arm), Key=key)
        n = sum(len(part) for part in resp["Body"].iter_chunks(1 << 20))
        return {"ok": 1, "bytes": n, "error": None}
    except Exception as exc:  # recorded, never hidden
        return {"ok": 0, "bytes": 0, "error": f"{type(exc).__name__}: {exc}"}


def run_reads(ns: str, day: int, rows: list, context) -> dict:
    todo = [(i, o) for i, o in rows if o["daily_gets"][day] > 0]
    totals = {"objects": len(todo), "scheduled_per_arm": sum(o["daily_gets"][day] for _, o in todo),
              "executed": {arm: 0 for arm in ARMS}, "errors": 0, "chunks": 0}
    for c, chunk in enumerate(chunks(todo)):
        key = f"{ns}days/day-{day:02d}/chunk-{c:04d}.json"
        if exists(key):
            log = read_json(key)
        else:
            if context is not None and context.get_remaining_time_in_millis() < SAFETY_MS:
                raise RuntimeError(f"Day {day} stopped before chunk {c}: time limit; re-invoke")
            started = now_utc()
            tasks = [(o["object_id"], arm) for _, o in chunk for arm in ARMS
                     for _ in range(o["daily_gets"][day])]
            with ThreadPoolExecutor(max_workers=THREADS) as pool:
                outcomes = list(pool.map(lambda t: (t, read_object(t[1], object_key(ns, t[0]))),
                                         tasks))
            per_object = {o["object_id"]: {"object_id": o["object_id"],
                                           "scheduled": o["daily_gets"][day],
                                           "arms": {arm: {"ok": 0, "bytes": 0, "errors": []}
                                                    for arm in ARMS}}
                          for _, o in chunk}
            for (object_id, arm), out in outcomes:
                rec = per_object[object_id]["arms"][arm]
                rec["ok"] += out["ok"]
                rec["bytes"] += out["bytes"]
                if out["error"]:
                    rec["errors"].append(out["error"])
            log = {"day": day, "chunk": c, "started_utc": started, "finished_utc": now_utc(),
                   "objects": list(per_object.values())}
            write_json(key, log)
        totals["chunks"] += 1
        for rec in log["objects"]:
            for arm, a in rec["arms"].items():
                totals["executed"][arm] += a["ok"]
                totals["errors"] += len(a["errors"])
    return totals


def observed_reads(ns: str, rows: list, days: range, arm: str) -> dict:
    """Recorded successful GETs per object for the given days (missing day -> error)."""
    counts = {o["object_id"]: [0] * len(days) for _, o in rows}
    for k, day in enumerate(days):
        if not exists(f"{ns}days/day-{day:02d}/done.json"):
            raise RuntimeError(f"No completed read record for day {day}; decision not made")
        listing = s3().list_objects_v2(Bucket=results_bucket(), Prefix=f"{ns}days/day-{day:02d}/chunk-")
        for item in listing.get("Contents", []):
            for rec in read_json(item["Key"])["objects"]:
                if rec["object_id"] in counts:
                    counts[rec["object_id"]][k] = rec["arms"][arm]["ok"]
    return counts


def run_decision(ns: str, rows: list, decision_day: int) -> dict:
    """Day-7 step: classifier on recorded reads of days 0..d-1, then copy chosen objects to IA."""
    import numpy as np
    from src.recommendation.ml_recommender import MLRecommender
    from src.simulator.arrival_processes import Cohort

    done_key = f"{ns}decision/done.json"
    if exists(done_key):
        return read_json(done_key)
    p = load_plan()
    window = p["plan"]["window_days"]
    seen = observed_reads(ns, rows, range(decision_day), "recommender")
    gets = np.zeros((len(rows), window), dtype=np.int64)
    for r, (_, o) in enumerate(rows):
        gets[r, :decision_day] = seen[o["object_id"]]
    cohort = Cohort("live", "live", [o["object_id"] for _, o in rows],
                    np.array([o["size_bytes"] for _, o in rows], dtype=np.int64), gets)

    move = np.zeros(len(rows), dtype=bool)
    score = np.zeros(len(rows))
    replicate = np.array([o["replicate"] for _, o in rows])
    for rep_info in p["schedule"]["replicates"]:
        members = replicate == rep_info["replicate"]
        if not members.any():
            continue
        sub = Cohort("live", "live", list(np.array(cohort.object_ids)[members]),
                     cohort.size_bytes[members], cohort.gets[members])
        model = MLRecommender.load(f"{p['plan_dir']}/{rep_info['model']}")
        rec = model.recommend(sub, decision_day)
        move[members], score[members] = rec["move"], rec["score"]

    decisions = []
    for r, (_, o) in enumerate(rows):
        entry = {"object_id": o["object_id"], "replicate": o["replicate"], "score": float(score[r]),
                 "move": bool(move[r]), "observed_gets_days_0_to_d_minus_1": seen[o["object_id"]]}
        if entry["move"]:
            key = object_key(ns, o["object_id"])
            try:
                resp = s3().copy_object(Bucket=arm_bucket("recommender"), Key=key,
                                        CopySource={"Bucket": arm_bucket("recommender"), "Key": key},
                                        StorageClass="STANDARD_IA", MetadataDirective="COPY")
                entry["copy"] = {"ok": True, "etag": resp["CopyObjectResult"]["ETag"].strip('"'),
                                 "utc": now_utc()}
            except Exception as exc:
                entry["copy"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                                 "utc": now_utc()}
        decisions.append(entry)
    write_json(f"{ns}decision/decisions.json", {"decision_day": decision_day,
                                               "model_sha256": {k: v for k, v in p["plan"]["sha256"].items()
                                                                if k.startswith("model/")},
                                               "decisions": decisions})
    failed = [d["object_id"] for d in decisions if d["move"] and not d["copy"]["ok"]]
    summary = {"finished_utc": now_utc(), "n_objects": len(decisions),
               "moved": sum(d["move"] for d in decisions), "copy_failures": failed}
    write_json(done_key, summary)
    if failed:
        raise RuntimeError(f"Copy to STANDARD_IA failed for {len(failed)} objects")
    return summary


def daily_handler(event, context):
    """Run today's scheduled reads (and the decision on the decision day)."""
    event = event or {}
    ns = event.get("namespace", "run/")
    start = read_json(f"{ns}start.json")
    if start is None:
        return {"status": "not_started"}
    p = load_plan()
    window, decision_day = p["plan"]["window_days"], p["plan"]["decision_day"]
    today_index = day_index(start["start_date"], datetime.now(timezone.utc).date())
    day = int(event.get("day", today_index))
    if day != today_index and not event.get("allow_late"):
        raise RuntimeError(f"Day {day} is not today's day {today_index}; set allow_late to run it")
    if not 0 <= day < window:
        return {"status": "outside_window", "day": day}
    done_key = f"{ns}days/day-{day:02d}/done.json"
    if exists(done_key):
        return {"status": "already_done", "day": day}

    rows = select_objects(p["schedule"], ns, start.get("object_ids"))
    t0 = time.time()
    decision = run_decision(ns, rows, decision_day) if day == decision_day else None
    totals = run_reads(ns, day, rows, context)
    summary = {"day": day, "date_utc": datetime.now(timezone.utc).date().isoformat(),
               "late": day != today_index, "finished_utc": now_utc(),
               "duration_s": round(time.time() - t0, 1), **totals}
    if decision is not None:
        summary["decision"] = decision
    write_json(done_key, summary)
    if totals["errors"]:
        raise RuntimeError(f"Day {day}: {totals['errors']} failed reads (recorded in the logs)")
    return {"status": "ok", **summary}
