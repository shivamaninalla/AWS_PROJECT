"""
Build the deployment inputs for the live evaluation run (into terraform/.build/):
- layer.zip: numpy, pandas, scipy and xgboost-cpu for the AWS Lambda Python 3.12 runtime,
  downloaded as Linux wheels with the versions pinned below;
- code.zip:  the project's src/ package and configs/pricing.json (the same code the
  simulation uses, so the Lambda runs the tested implementation);
- plan/:     the frozen live plan (src.live.plan).

Usage:
  python -m src.live.build
"""

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from src.live.plan import build_plan

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "terraform" / ".build"
LAYER_PACKAGES = ["numpy==2.2.6", "pandas==2.3.3", "scipy==1.15.3", "xgboost-cpu==3.2.0",
                  "python-dateutil==2.9.0.post0", "pytz==2026.5", "tzdata==2026.5", "six==1.17.0"]
LAMBDA_PYTHON = "3.12"


def zip_dir(src: Path, dest: Path, arc_root: str = "") -> None:
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(src.rglob("*")):
            if path.is_file():
                zf.write(path, str(Path(arc_root) / path.relative_to(src)))


def build_layer() -> Path:
    target = BUILD / "layer" / "python"
    shutil.rmtree(BUILD / "layer", ignore_errors=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps",
                    "--target", str(target), "--implementation", "cp",
                    "--python-version", LAMBDA_PYTHON, "--only-binary=:all:",
                    "--platform", "manylinux2014_x86_64", "--platform", "manylinux_2_17_x86_64",
                    "--platform", "manylinux_2_28_x86_64", *LAYER_PACKAGES], check=True)
    # Test folders are removed to stay under Lambda's 250 MB limit, except numpy's:
    # numpy imports numpy._core.tests at import time.
    for junk in list(target.rglob("tests")) + list(target.rglob("__pycache__")):
        if junk.relative_to(target).parts[0] != "numpy":
            shutil.rmtree(junk, ignore_errors=True)
    out = BUILD / "layer.zip"
    zip_dir(BUILD / "layer", out)
    shutil.rmtree(BUILD / "layer", ignore_errors=True)
    return out


def build_code() -> Path:
    out = BUILD / "code.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted((ROOT / "src").rglob("*.py")):
            zf.write(path, str(path.relative_to(ROOT)))
        zf.write(ROOT / "configs" / "pricing.json", "configs/pricing.json")
    return out


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    plan = build_plan(str(ROOT / "configs" / "study.yaml"), str(BUILD / "plan"))
    print(f"plan: {plan['n_objects']} objects, {plan['total_bytes_per_arm'] / 1024 ** 3:.2f} GiB per arm, "
          f"{plan['scheduled_gets_per_arm']} scheduled GETs per arm")
    print(f"code: {build_code()}")
    layer = build_layer()
    print(f"layer: {layer} ({layer.stat().st_size / 1024 ** 2:.1f} MiB zipped)")


if __name__ == "__main__":
    main()
