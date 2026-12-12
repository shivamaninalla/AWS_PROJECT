"""
Cost forecasting and savings estimation for a recommendation (supporting role).

On the decision day d the forecaster predicts the daily cost of the rest of the
window (days d .. W-1) under two configurations:
- "current": every object stays in Standard;
- "recommended": the objects selected by the recommender move to Standard-IA.

The savings estimate of the recommendation is forecast(current) minus
forecast(recommended). Storage charges follow directly from the placement and
the price list; the uncertain part is the number of future GETs, which each
method predicts differently:
- "model": the Poisson count model's expected GETs for days d .. W-1, spread
  evenly over the remaining days;
- "naive": naive persistence (Beck et al., 2025), i.e. each object's GETs on day
  d-1 repeat on every remaining day.

Both forecasts are scored against the costs that actually occurred, so the
model forecast is credited only if it beats naive persistence.
"""

from dataclasses import replace
from typing import Dict

import numpy as np

from analysis.statistics import paired_error_test
from src.evaluation.metrics import MAPE_FLOOR_USD, MetricsCalculator
from src.simulator.arrival_processes import Cohort
from src.simulator.cost_engine import CostEngine

METHODS = ("model", "naive")


class CostForecaster:
    """Forecasts remaining-window daily costs from a fitted count model or naive persistence."""

    def __init__(self, engine: CostEngine, count_model, alpha: float = 0.05):
        if getattr(count_model, "model_type", None) != "count":
            raise ValueError("CostForecaster needs a fitted MLRecommender with model='count'")
        self.engine = engine
        self.count_model = count_model
        self.alpha = alpha

    def predicted_future_gets(self, cohort: Cohort, decision_day: int, method: str) -> np.ndarray:
        """(objects x remaining days) matrix of predicted GETs per day."""
        remaining = cohort.window_days - decision_day
        if method == "model":
            expected = self.count_model.score(cohort, decision_day)
            per_day = expected / remaining
        elif method == "naive":
            per_day = cohort.gets[:, decision_day - 1].astype(float)
        else:
            raise ValueError(f"method must be one of {METHODS}")
        return np.repeat(per_day[:, None], remaining, axis=1)

    def _with_future(self, cohort: Cohort, decision_day: int, future: np.ndarray) -> Cohort:
        """Copy of the cohort: observed GETs up to the decision day, predicted GETs after it."""
        gets = cohort.gets.astype(float)
        gets[:, decision_day:] = future
        return replace(cohort, gets=gets)

    def _remaining_daily(self, cohort: Cohort, move: np.ndarray, decision_day: int) -> Dict:
        """Per-object daily costs for days d .. W-1 under both configurations."""
        nothing = np.zeros(cohort.n_objects, dtype=bool)
        return {
            "recommended": self.engine.move_at(cohort, move, decision_day)["daily"][:, decision_day:],
            "current": self.engine.move_at(cohort, nothing, decision_day)["daily"][:, decision_day:],
        }

    def forecast(self, cohort: Cohort, move: np.ndarray, decision_day: int, method: str) -> Dict:
        future = self.predicted_future_gets(cohort, decision_day, method)
        return self._remaining_daily(self._with_future(cohort, decision_day, future),
                                     move, decision_day)

    def evaluate(self, cohort: Cohort, move: np.ndarray, decision_day: int) -> Dict:
        """Forecast accuracy and savings-estimate accuracy of each method against actual costs."""
        actual = self._remaining_daily(cohort, move, decision_day)
        actual_series = actual["recommended"].sum(axis=0)
        actual_saving = actual["current"].sum(axis=1) - actual["recommended"].sum(axis=1)
        moved = np.asarray(move, dtype=bool)

        # MASE scale: one-step naive error on the observed daily cost of days 1 .. d-1
        # (day 0 is left out because it carries the upload charges).
        in_sample = self.engine.move_at(cohort, np.zeros(cohort.n_objects, dtype=bool),
                                        decision_day)["daily"][:, 1:decision_day].sum(axis=0)
        result = {"horizon_days": int(cohort.window_days - decision_day),
                  "actual_total_cost_usd": float(actual_series.sum()),
                  "realised_saving_usd": float(actual_saving.sum()),
                  "actual_min_daily_cost_usd": float(actual_series.min()),
                  "mape_floor_usd": MAPE_FLOOR_USD,
                  "mape_days_below_floor": MetricsCalculator.days_below_floor(actual_series)}
        daily_error = {}
        for method in METHODS:
            fc = self.forecast(cohort, move, decision_day, method)
            series = fc["recommended"].sum(axis=0)
            saving = fc["current"].sum(axis=1) - fc["recommended"].sum(axis=1)
            daily_error[method] = series - actual_series
            result[method] = {
                "daily_cost_mape": MetricsCalculator.forecast_mape(actual_series, series),
                "daily_cost_mase": MetricsCalculator.forecast_mase(actual_series, series, in_sample),
                "daily_cost_rmse": MetricsCalculator.forecast_rmse(actual_series, series),
                "forecast_total_cost_usd": float(series.sum()),
                "estimated_saving_usd": float(saving.sum()),
                "saving_mae_per_moved_object_usd": (
                    float(np.abs(saving - actual_saving)[moved].mean()) if moved.any() else None),
            }
        model_mape = result["model"]["daily_cost_mape"]
        result["model_beats_naive_mape"] = (
            None if model_mape is None else bool(model_mape < result["naive"]["daily_cost_mape"]))
        model_mase = result["model"]["daily_cost_mase"]
        result["model_beats_naive_mase"] = (
            None if model_mase is None else bool(model_mase < result["naive"]["daily_cost_mase"]))
        model_mae = result["model"]["saving_mae_per_moved_object_usd"]
        naive_mae = result["naive"]["saving_mae_per_moved_object_usd"]
        result["model_beats_naive_saving_mae"] = (
            None if model_mae is None else bool(model_mae < naive_mae))
        # Paired test over the forecast days (CA2: the forecast must be significantly
        # better than naive persistence, Beck et al., 2025).
        test = paired_error_test(daily_error["model"], daily_error["naive"], self.alpha)
        test["lower_error"] = {"a": "model", "b": "naive", None: None}[test["lower_error"]]
        result["daily_abs_error_test"] = test
        result["model_significantly_better_than_naive"] = test["lower_error"] == "model"
        return result
