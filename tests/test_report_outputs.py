"""Report tables and macros are built from stored results only; missing live data is N/A."""

import json
import sys

import pytest

from tests.test_live_analysis import fake_run
from src.live.analysis import analyse

ROOT_SIM = "results/simulation"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from analysis import report_outputs

    tmp = tmp_path_factory.mktemp("report")
    raw, _, _ = fake_run(tmp)
    analyse(raw, tmp / "analysis", n_boot=100)
    out = tmp / "out"
    argv = sys.argv
    sys.argv = [
        "report_outputs",
        "--live-raw",
        str(raw),
        "--live-analysis",
        str(tmp / "analysis"),
        "--out",
        str(out),
        "--no-figures",
    ]
    try:
        report_outputs.main()
    finally:
        sys.argv = argv
    return out, tmp


def test_all_tables_written(built):
    out, _ = built
    for name in (
        "sim_regret",
        "sim_tests",
        "sim_accuracy",
        "sim_forecast",
        "sim_sensitivity",
        "sim_hypothesis_d",
        "sim_threshold",
        "live_cost",
        "live_regret",
        "live_tests",
        "live_accuracy",
        "live_quality",
        "live_vs_sim",
        "live_forecast",
        "live_hypothesis_d",
        "live_replicate_agreement",
        "values",
    ):
        assert (out / f"{name}.tex").exists(), name


def test_live_matches_simulation_when_run_matches_plan(built):
    out, _ = built
    text = (out / "live_vs_sim.tex").read_text()
    assert text.count("0.00\\%") == 3
    # A run that matches the plan meets every predicted direction.
    assert text.count("& Yes \\\\") == 3


def test_replicate_agreement_note_shows_both_spreads(built):
    out, _ = built
    text = (out / "live_replicate_agreement.tex").read_text()
    assert "same sign" in text and "pricing rule" in text


def test_macros_come_from_the_study_file(built):
    out, _ = built
    study = json.loads(open(f"{ROOT_SIM}/study_results.json").read())
    values = (out / "values.tex").read_text()
    assert f"\\newcommand{{\\SimSeeds}}{{{len(study['seeds'])}}}" in values


def test_no_live_analysis_gives_na(tmp_path):
    from analysis import report_outputs

    argv = sys.argv
    sys.argv = [
        "report_outputs",
        "--live-analysis",
        str(tmp_path / "missing"),
        "--out",
        str(tmp_path / "out"),
        "--no-figures",
    ]
    try:
        report_outputs.main()
    finally:
        sys.argv = argv
    # Before the live analysis, each live table is a comment placeholder (no empty table).
    assert "not yet available" in (tmp_path / "out" / "live_cost.tex").read_text()
    assert "\\newcommand{\\LivePooledSuccess}{N/A}" in (tmp_path / "out" / "values.tex").read_text()
