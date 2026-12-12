"""Live-run handlers tested against an in-memory S3 stand-in (no AWS calls)."""

import hashlib
import io
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from src.live import handlers
from src.live.plan import build_plan
from src.recommendation.ml_recommender import MLRecommender
from src.simulator.arrival_processes import Cohort

PILOT = str(Path(__file__).parent.parent / "configs" / "pilot.yaml")


class NoSuchKey(Exception):
    pass


class FakeS3:
    """Just enough of the boto3 S3 client for the handlers."""

    class exceptions:
        NoSuchKey = NoSuchKey

    def __init__(self):
        self.objects = {}
        self.gets = 0

    def put_object(self, Bucket, Key, Body, StorageClass="STANDARD", **_):
        data = Body if isinstance(Body, bytes) else Body.encode()
        self.objects[(Bucket, Key)] = {"data": data, "class": StorageClass}
        return {"ETag": '"%s"' % hashlib.md5(data).hexdigest()}

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise NoSuchKey(Key)
        self.gets += 1
        data = self.objects[(Bucket, Key)]["data"]

        class Body(io.BytesIO):
            def iter_chunks(self, size):
                while True:
                    part = self.read(size)
                    if not part:
                        return
                    yield part
        return {"Body": Body(data)}

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise NoSuchKey(Key)
        return {"StorageClass": self.objects[(Bucket, Key)]["class"]}

    def list_objects_v2(self, Bucket, Prefix):
        keys = sorted(k for b, k in self.objects if b == Bucket and k.startswith(Prefix))
        return {"Contents": [{"Key": k} for k in keys]}

    def copy_object(self, Bucket, Key, CopySource, StorageClass, **_):
        src = self.objects[(CopySource["Bucket"], CopySource["Key"])]
        self.objects[(Bucket, Key)] = {"data": src["data"], "class": StorageClass}
        return {"CopyObjectResult": {"ETag": '"%s"' % hashlib.md5(src["data"]).hexdigest()}}


@pytest.fixture(scope="module")
def plan_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("plan")
    build_plan(PILOT, str(out))
    return out


@pytest.fixture
def fake(plan_dir, monkeypatch):
    s3 = FakeS3()
    for path in plan_dir.rglob("*"):
        if path.is_file():
            s3.put_object("results", f"plan/{path.relative_to(plan_dir).as_posix()}", path.read_bytes())
    monkeypatch.setattr(handlers, "_s3", s3)
    handlers._plan_cache.clear()
    monkeypatch.setattr(handlers, "load_plan", _local_plan(plan_dir))
    for env, bucket in [("RESULTS_BUCKET", "results"), ("BUCKET_LIFECYCLE", "lc"),
                        ("BUCKET_INTELLIGENT_TIERING", "it"), ("BUCKET_RECOMMENDER", "rec")]:
        monkeypatch.setenv(env, bucket)
    return s3


def _local_plan(plan_dir):
    def load():
        return {"plan": json.loads((plan_dir / "plan.json").read_text()),
                "schedule": json.loads((plan_dir / "schedule.json").read_text()),
                "plan_dir": str(plan_dir)}
    return load


def start(fake, days_ago, ids):
    start_date = (date.today() - timedelta(days=days_ago)).isoformat()
    fake.put_object("results", "smoke/start.json",
                    json.dumps({"start_date": start_date, "object_ids": ids}).encode())


def test_plan_has_independent_replicates(plan_dir):
    plan = json.loads((plan_dir / "plan.json").read_text())
    schedule = json.loads((plan_dir / "schedule.json").read_text())
    assert plan["n_replicates"] == 2
    assert [r["seed"] for r in plan["replicates"]] == [7, 8]
    ids = [o["object_id"] for o in schedule["objects"]]
    assert len(ids) == len(set(ids)) == 200
    assert {o["replicate"] for o in schedule["objects"]} == {0, 1}


def test_saved_model_gives_identical_decisions(plan_dir):
    from src.runner.experiment import ExperimentRunner
    schedule = json.loads((plan_dir / "schedule.json").read_text())
    runner = ExperimentRunner(PILOT)
    for rep in schedule["replicates"]:
        objs = [o for o in schedule["objects"] if o["replicate"] == rep["replicate"]]
        cohort = Cohort("x", "x", [o["object_id"] for o in objs],
                        np.array([o["size_bytes"] for o in objs]),
                        np.array([o["daily_gets"] for o in objs]))
        runner.seed = rep["seed"]
        fitted = runner.fit_recommender(runner.generate_cohorts()["train"])
        loaded = MLRecommender.load(str(plan_dir / rep["model"]))
        assert np.array_equal(fitted.recommend(cohort, 7)["move"],
                              loaded.recommend(cohort, 7)["move"])
        assert np.allclose(fitted.score(cohort, 7), loaded.score(cohort, 7))


def test_schedule_matches_simulation_cohort(plan_dir):
    """The live schedule is exactly the H1 cohort the simulation evaluates for that seed."""
    from src.runner.experiment import ExperimentRunner
    schedule = json.loads((plan_dir / "schedule.json").read_text())
    runner = ExperimentRunner(PILOT)
    for rep in schedule["replicates"]:
        runner.seed = rep["seed"]
        sim = runner.generate_cohorts()["holdout_h1"]
        objs = [o for o in schedule["objects"] if o["replicate"] == rep["replicate"]]
        assert np.array_equal(sim.gets, np.array([o["daily_gets"] for o in objs]))
        assert np.array_equal(sim.size_bytes, np.array([o["size_bytes"] for o in objs]))


def test_setup_uploads_identical_objects(fake):
    ids = [o["object_id"] for o in handlers.load_plan()["schedule"]["objects"][:3]]
    result = handlers.setup_handler({"namespace": "smoke/", "object_ids": ids}, None)
    assert result["uploaded"] == 3
    for object_id in ids:
        data = {b: fake.objects[(b, f"smoke/{object_id}")] for b in ("lc", "it", "rec")}
        assert len({d["data"] for d in data.values()}) == 1  # same bytes in every arm
        assert data["it"]["class"] == "INTELLIGENT_TIERING"
        assert data["lc"]["class"] == data["rec"]["class"] == "STANDARD"
    # A second call does not upload again.
    assert handlers.setup_handler({"namespace": "smoke/", "object_ids": ids}, None)["status"] == "already_done"


def test_days_and_decision_end_to_end(fake):
    sched = handlers.load_plan()["schedule"]
    chosen = sched["objects"][:3] + [o for o in sched["objects"] if o["replicate"] == 1][:3]
    ids = [o["object_id"] for o in chosen]
    handlers.setup_handler({"namespace": "smoke/", "object_ids": ids}, None)
    start(fake, 7, ids)
    for day in range(7):
        r = handlers.daily_handler({"namespace": "smoke/", "day": day, "allow_late": True}, None)
        expected = sum(o["daily_gets"][day] for o in chosen)
        assert r["executed"] == {arm: expected for arm in handlers.ARMS}
    r = handlers.daily_handler({"namespace": "smoke/"}, None)  # today = day 7: decision + reads
    assert r["day"] == 7 and "decision" in r and r["decision"]["n_objects"] == 6
    decisions = json.loads(fake.objects[("results", "smoke/decision/decisions.json")]["data"])
    for d in decisions["decisions"]:
        cls = fake.objects[("rec", f"smoke/{d['object_id']}")]["class"]
        assert cls == ("STANDARD_IA" if d["move"] else "STANDARD")
        assert d["observed_gets_days_0_to_d_minus_1"] == \
            next(o["daily_gets"][:7] for o in sched["objects"] if o["object_id"] == d["object_id"])
    # Finished days never run again.
    assert handlers.daily_handler({"namespace": "smoke/"}, None)["status"] == "already_done"


def test_decision_refuses_missing_days(fake):
    ids = [o["object_id"] for o in handlers.load_plan()["schedule"]["objects"][:2]]
    handlers.setup_handler({"namespace": "smoke/", "object_ids": ids}, None)
    start(fake, 7, ids)
    with pytest.raises(RuntimeError, match="No completed read record for day 0"):
        handlers.daily_handler({"namespace": "smoke/"}, None)


def test_late_day_needs_explicit_flag(fake):
    start(fake, 3, [])
    with pytest.raises(RuntimeError, match="allow_late"):
        handlers.daily_handler({"namespace": "smoke/", "day": 1}, None)


def test_not_started_and_outside_window(fake):
    assert handlers.daily_handler({"namespace": "smoke/"}, None)["status"] == "not_started"
    start(fake, 50, [])
    assert handlers.daily_handler({"namespace": "smoke/"}, None)["status"] == "outside_window"


def test_failed_reads_are_recorded_and_raise(fake, monkeypatch):
    sched = handlers.load_plan()["schedule"]
    ids = [o["object_id"] for o in sched["objects"] if o["daily_gets"][0] > 0][:2]
    start(fake, 0, ids)  # no setup: every GET fails
    with pytest.raises(RuntimeError, match="failed reads"):
        handlers.daily_handler({"namespace": "smoke/"}, None)
    done = json.loads(fake.objects[("results", "smoke/days/day-00/done.json")]["data"])
    assert done["errors"] > 0 and done["executed"]["recommender"] == 0
