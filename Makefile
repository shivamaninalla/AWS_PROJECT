# Makefile for the S3 Standard vs Standard-IA storage-class study
# Student: Varun Gampa (23398639)
#
# PY can be overridden, e.g. on Windows: make study PY=.venv/Scripts/python.exe

PY ?= .venv/bin/python
export PYTHONDONTWRITEBYTECODE = 1

.PHONY: help setup test lint pilot study sensitivity schedule live-build live-smoke live-start \
        live-status live-check live-verify-decision live-download live-analyse live-validate report clean

help:
	@echo "Simulation (no AWS needed):"
	@echo "  setup          - Create .venv and install requirements-dev.txt"
	@echo "  test           - Run the test suite"
	@echo "  lint           - Run ruff"
	@echo "  pilot          - Small simulated study (configs/pilot.yaml)"
	@echo "  study          - Full simulated study, run twice to check reproducibility"
	@echo "  sensitivity    - Sensitivity analysis of the study assumptions"
	@echo "  schedule       - Export the H1 daily access schedule"
	@echo "Live evaluation run (AWS credentials needed; see the configuration manual):"
	@echo "  live-build     - Build the Lambda layer, code package and frozen plan"
	@echo "  live-smoke     - Smoke check of the deployed Lambdas"
	@echo "  live-start     - Upload the objects and start the run"
	@echo "  live-status    - Print the progress of the run"
	@echo "  live-check     - Daily health check (appends to results/live/monitoring_log.jsonl)"
	@echo "  live-verify-decision - Recompute the day-7 decision on the laptop and compare"
	@echo "  live-download  - Copy the results bucket to results/live/raw"
	@echo "  live-analyse   - Analyse the downloaded run into results/live/analysis"
	@echo "  live-validate  - Independent validation of the analysis"
	@echo "  report         - Rebuild report tables, figures and numbers in results/report"

setup:
	python -m venv .venv
	$(PY) -m pip install -r requirements-dev.txt

test:
	$(PY) -m pytest -p no:cacheprovider tests/

lint:
	$(PY) -m ruff check src tests analysis

pilot:
	$(PY) src/runner/experiment.py --config configs/pilot.yaml --output results/simulation/pilot_results.json

study:
	$(PY) src/runner/experiment.py --config configs/study.yaml --output results/simulation/study_results.json --check-reproducible

sensitivity:
	$(PY) -m src.runner.sensitivity --config configs/study.yaml --output results/simulation/sensitivity.json

schedule:
	$(PY) src/runner/experiment.py --config configs/study.yaml --export-schedule holdout_h1 --output results/simulation/h1_schedule.json

live-build:
	$(PY) -m src.live.build

live-smoke:
	$(PY) -m src.live.control smoke

live-start:
	$(PY) -m src.live.control start

live-status:
	$(PY) -m src.live.control status

live-check:
	$(PY) -m src.live.control check

live-verify-decision:
	$(PY) -m src.live.control verify-decision

live-download:
	$(PY) -m src.live.control download

live-analyse:
	$(PY) -m src.live.analysis

live-validate:
	$(PY) -m src.live.validate

report:
	$(PY) -m analysis.report_outputs

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
