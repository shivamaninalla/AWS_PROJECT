"""Tests for the cost forecaster and savings estimate."""

import numpy as np
import pytest

from src.forecasting.cost_forecast import CostForecaster
from src.recommendation.ml_recommender import MLRecommender
from src.simulator.arrival_processes import Cohort, generate_cohort
from src.simulator.cost_engine import CostEngine, hindsight_oracle

GIB = 1024 ** 3


@pytest.fixture(scope="module")
def count_model():
    train = generate_cohort("train", {"process": "development", "n_objects": 600}, 45, seed=1)
    model = MLRecommender({"model": "count", "cv_folds": 3,
                           "hyperparameters": {"n_estimators": 30}})
    model.fit(train, hindsight_oracle(CostEngine(), train)["oracle_class"], 7)
    return model


def test_requires_count_model():
    with pytest.raises(ValueError):
        CostForecaster(CostEngine(), MLRecommender({"model": "classifier"}))


def test_naive_repeats_last_observed_day(count_model):
    gets = np.zeros((1, 45), dtype=np.int64)
    gets[0, 6] = 3
    c = Cohort("m", "manual", ["o"], np.array([GIB]), gets)
    future = CostForecaster(CostEngine(), count_model).predicted_future_gets(c, 7, "naive")
    assert future.shape == (1, 38) and (future == 3).all()


def test_perfect_foresight_matches_actual(count_model):
    # If the predicted GETs equal the real ones, the forecast equals the actual cost.
    c = generate_cohort("t", {"process": "age_decay", "n_objects": 50}, 45, seed=3)
    f = CostForecaster(CostEngine(), count_model)
    move = np.arange(50) % 2 == 0
    exact = f._remaining_daily(f._with_future(c, 7, c.gets[:, 7:]), move, 7)
    actual = f._remaining_daily(c, move, 7)
    assert np.allclose(exact["recommended"], actual["recommended"])


def test_evaluate_reports_both_methods(count_model):
    c = generate_cohort("t", {"process": "age_decay", "n_objects": 200}, 45, seed=4)
    move = count_model.recommend(c, 7)["move"]
    result = CostForecaster(CostEngine(), count_model).evaluate(c, move, 7)
    assert result["horizon_days"] == 38
    for method in ("model", "naive"):
        assert result[method]["daily_cost_mape"] >= 0
    assert isinstance(result["model_beats_naive_mape"], bool)


def test_daily_matrix_sums_to_total():
    c = generate_cohort("t", {"process": "bursty", "n_objects": 30}, 45, seed=5)
    e = CostEngine(end_of_window="delete")
    for cost in (e.lifecycle(c), e.intelligent_tiering(c), e.always(c, "STANDARD_IA")):
        assert cost["daily"].shape == (30, 45)
        assert np.allclose(cost["daily"].sum(axis=1), cost["total"])


def test_mase_scales_by_the_in_sample_naive_error():
    from src.evaluation.metrics import MetricsCalculator
    # In-sample one-step naive error: mean(|2-1|, |4-2|) = 1.5; forecast MAE = 3.
    assert MetricsCalculator.forecast_mase([10, 10], [7, 13], [1, 2, 4]) == pytest.approx(2.0)
    assert MetricsCalculator.forecast_mase([10], [7], [5, 5, 5]) is None


def test_mape_skips_days_below_the_floor():
    from src.evaluation.metrics import MetricsCalculator
    # The 0.00001 day is below the US$0.0001 floor and is left out of the MAPE.
    assert MetricsCalculator.forecast_mape([0.01, 0.00001], [0.011, 0.0]) == pytest.approx(10.0)
    assert MetricsCalculator.days_below_floor([0.01, 0.00001]) == 1
    assert MetricsCalculator.forecast_mape([0.0], [1.0]) is None


def test_evaluate_reports_mase_and_floor(count_model):
    c = generate_cohort("t", {"process": "age_decay", "n_objects": 200}, 45, seed=4)
    move = count_model.recommend(c, 7)["move"]
    result = CostForecaster(CostEngine(), count_model).evaluate(c, move, 7)
    assert result["mape_days_below_floor"] == 0
    assert result["actual_min_daily_cost_usd"] >= result["mape_floor_usd"]
    for method in ("model", "naive"):
        assert result[method]["daily_cost_mase"] >= 0
    assert isinstance(result["model_beats_naive_mase"], bool)
