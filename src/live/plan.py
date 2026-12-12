"""
Live evaluation plan: the frozen inputs of the live evaluation run.

The live run has `live_replicates` independent replicates (configs/study.yaml).
Replicate k uses seed base_seed + k, exactly as simulation evaluation run k does:
- its own H1 (age-decay) cohort, whose object ids are prefixed "r<k>-";
- its own classifier, trained on that seed's training cohort.
All replicates run at the same time through the same three arms, so run-to-run
variation of the live result can be measured within one 45-day window.

The plan is produced on the laptop before anything is uploaded and is not
changed afterwards:
- schedule.json: every object (replicate, seed, index, size, GETs per day);
- model/r<k>/:  the classifier of replicate k (MLRecommender.save);
- plan.json:    seeds, window, decision day, SHA-256 hashes of every input file.

Usage:
  python -m src.live.plan --config configs/study.yaml --out terraform/.build/plan
"""

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE_COHORT = "holdout_h1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_plan(config_path: str, out_dir: str) -> dict:
    from src.runner.experiment import TRAIN_COHORT, ExperimentRunner

    runner = ExperimentRunner(config_path)
    n_replicates = int(runner.config["experiment"].get("live_replicates", 1))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    objects, replicates = [], []
    for k in range(n_replicates):
        runner.seed = runner.base_seed + k
        cohorts = runner.generate_cohorts()
        live = cohorts[LIVE_COHORT]
        recommender = runner.fit_recommender(cohorts[TRAIN_COHORT])
        recommender.save(str(out / "model" / f"r{k}"))
        replicates.append({"replicate": k, "seed": runner.seed, "model": f"model/r{k}",
                           "n_objects": live.n_objects,
                           "total_bytes_per_arm": int(live.size_bytes.sum()),
                           "scheduled_gets_per_arm": int(live.gets.sum()),
                           "training": runner.results["training"]})
        for index, rec in enumerate(live.to_records()):
            objects.append({"object_id": f"r{k}-{rec['object_id']}", "replicate": k,
                            "seed": runner.seed, "index": index, **{key: rec[key] for key in
                                                                    ("size_bytes", "daily_gets")}})

    schedule = {"cohort": LIVE_COHORT, "window_days": runner.window_days,
                "decision_day": runner.decision_day, "replicates": replicates, "objects": objects}
    (out / "schedule.json").write_text(json.dumps(schedule))

    import numpy
    import pandas
    import sklearn
    import xgboost

    hashes = {"configs/study.yaml": sha256(Path(config_path)),
              "configs/pricing.json": sha256(ROOT / "configs" / "pricing.json"),
              "schedule.json": sha256(out / "schedule.json")}
    for k in range(n_replicates):
        for name in ("model.json", "settings.json"):
            hashes[f"model/r{k}/{name}"] = sha256(out / "model" / f"r{k}" / name)

    plan = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_seed": runner.base_seed,
        "live_cohort": LIVE_COHORT,
        "n_replicates": n_replicates,
        "n_objects": len(objects),
        "total_bytes_per_arm": sum(r["total_bytes_per_arm"] for r in replicates),
        "scheduled_gets_per_arm": sum(r["scheduled_gets_per_arm"] for r in replicates),
        "window_days": runner.window_days,
        "decision_day": runner.decision_day,
        "lifecycle_transition_days": runner.lifecycle_days,
        "replicates": replicates,
        "versions": {"python": platform.python_version(), "numpy": numpy.__version__,
                     "pandas": pandas.__version__, "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__},
        "sha256": hashes,
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=2))
    return plan


def main():
    parser = argparse.ArgumentParser(description="Build the frozen live evaluation plan")
    parser.add_argument("--config", default=str(ROOT / "configs" / "study.yaml"))
    parser.add_argument("--out", default=str(ROOT / "terraform" / ".build" / "plan"))
    args = parser.parse_args()
    plan = build_plan(args.config, args.out)
    print(json.dumps({k: plan[k] for k in ("n_replicates", "n_objects", "total_bytes_per_arm",
                                           "scheduled_gets_per_arm")}, indent=2))


if __name__ == "__main__":
    main()
