"""Hand-checked tests for the cost engine and hindsight oracle (simulated clock)."""

import numpy as np
import pytest

from src.simulator.arrival_processes import Cohort
from src.simulator.cost_engine import STANDARD, STANDARD_IA, CostEngine, hindsight_oracle

GIB = 1024 ** 3


def make(gets_rows, size_bytes=GIB):
    gets = np.array(gets_rows, dtype=np.int64)
    sizes = np.full(gets.shape[0], size_bytes, dtype=np.int64)
    return Cohort("t", "manual", [f"o{i}" for i in range(gets.shape[0])], sizes, gets)


def idle(window=45):
    return [0] * window


def test_standard_one_gib_thirty_days():
    c = make([idle(30)])
    cost = CostEngine().always(c, STANDARD)
    assert cost["storage"][0] == pytest.approx(0.023)
    assert cost["requests"][0] == pytest.approx(0.005 / 1000)  # upload PUT
    assert cost["total"][0] == pytest.approx(0.023005)


def test_standard_ia_one_gib_thirty_days():
    cost = CostEngine().always(make([idle(30)]), STANDARD_IA)
    assert cost["total"][0] == pytest.approx(0.0125 + 0.01 / 1000)


def test_ia_retrieval_charged_per_gb():
    row = idle(30)
    row[3] = 5
    cost = CostEngine().always(make([row]), STANDARD_IA)
    assert cost["retrieval"][0] == pytest.approx(5 * 0.01)
    assert cost["requests"][0] == pytest.approx(0.01 / 1000 + 5 * 0.001 / 1000)


def test_ia_minimum_billable_size_is_128kb():
    small = CostEngine().always(make([idle(30)], size_bytes=50 * 1024), STANDARD_IA)
    assert small["storage"][0] == pytest.approx(0.0125 * 128 * 1024 / GIB)


def test_lifecycle_moves_on_day_30_not_29():
    cost = CostEngine().lifecycle(make([idle(45)]), transition_days=30)
    assert cost["storage"][0] == pytest.approx(30 * 0.023 / 30 + 15 * 0.0125 / 30)
    assert cost["requests"][0] == pytest.approx(0.005 / 1000 + 0.01 / 1000)


def test_move_at_decision_day():
    cost = CostEngine().move_at(make([idle(45), idle(45)]), np.array([True, False]), 7)
    assert cost["storage"][0] == pytest.approx(7 * 0.023 / 30 + 38 * 0.0125 / 30)
    assert cost["storage"][1] == pytest.approx(45 * 0.023 / 30)


def test_early_deletion_only_in_delete_mode():
    c = make([idle(45)])
    assert CostEngine(end_of_window="retain").lifecycle(c)["early_deletion"][0] == 0
    charged = CostEngine(end_of_window="delete").lifecycle(c)["early_deletion"][0]
    assert charged == pytest.approx(15 * 0.0125 / 30)  # 15 IA days, 30-day minimum


def test_intelligent_tiering_30_idle_days():
    accessed_day_10 = idle(45)
    accessed_day_10[10] = 1
    tiers = CostEngine().intelligent_tiering_tiers(make([idle(45), accessed_day_10]))
    assert not tiers[0, 29] and tiers[0, 30]      # upload on day 0 -> infrequent on day 30
    assert not tiers[1, 39] and tiers[1, 40]      # last access day 10 -> infrequent on day 40


def test_intelligent_tiering_cost_and_monitoring():
    cost = CostEngine().intelligent_tiering(make([idle(45)]))
    assert cost["storage"][0] == pytest.approx(30 * 0.023 / 30 + 15 * 0.0125 / 30)
    assert cost["monitoring"][0] == pytest.approx(45 * 0.0025 / 1000 / 30)
    assert cost["retrieval"][0] == 0


def test_intelligent_tiering_small_objects_not_monitored():
    cost = CostEngine().intelligent_tiering(make([idle(45)], size_bytes=100 * 1024))
    assert cost["monitoring"][0] == 0
    assert cost["storage"][0] == pytest.approx(45 * 0.023 / 30 * 100 * 1024 / GIB)


def test_oracle_labels():
    daily = [1] * 45
    tie_free = make([daily, idle(45)])
    oracle = hindsight_oracle(CostEngine(), tie_free)
    assert list(oracle["oracle_class"]) == [STANDARD, STANDARD_IA]
    assert np.allclose(oracle["oracle_cost"],
                       np.minimum(oracle["cost_standard"], oracle["cost_standard_ia"]))


def test_oracle_has_zero_regret_against_itself():
    rng = np.random.default_rng(0)
    c = make(rng.poisson(0.05, size=(200, 45)))
    engine = CostEngine()
    oracle = hindsight_oracle(engine, c)
    best_single = np.minimum(engine.always(c, STANDARD)["total"],
                             engine.always(c, STANDARD_IA)["total"])
    assert np.allclose(best_single - oracle["oracle_cost"], 0)


def test_invalid_end_of_window():
    with pytest.raises(ValueError):
        CostEngine(end_of_window="keep")
