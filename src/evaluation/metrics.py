"""
Forecast error metrics used by the cost forecasts (src/forecasting/cost_forecast.py).

MAPE divides by the actual value, so it is computed only on days whose actual value is at
least MAPE_FLOOR_USD; the number of days below the floor is reported with it. MASE (Hyndman
and Koehler, 2006) does not divide by the actual value and is reported alongside it
(supervisor feedback, 23 October 2026).
"""

from typing import List, Optional

import numpy as np

MAPE_FLOOR_USD = 0.0001


class MetricsCalculator:
    """Error metrics for a forecast series against the series that occurred."""

    @staticmethod
    def days_below_floor(actual: List[float], floor: float = MAPE_FLOOR_USD) -> int:
        """Number of days excluded from the MAPE because the actual value is below the floor."""
        return int((np.asarray(actual, dtype=float) < floor).sum())

    @staticmethod
    def forecast_mape(actual: List[float], predicted: List[float],
                      floor: float = MAPE_FLOOR_USD) -> Optional[float]:
        """Mean Absolute Percentage Error over the days with actual >= floor (None if no such day)."""
        actual = np.asarray(actual, dtype=float)
        predicted = np.asarray(predicted, dtype=float)
        keep = actual >= floor
        if not keep.any():
            return None
        return float(np.mean(np.abs((actual[keep] - predicted[keep]) / actual[keep])) * 100)

    @staticmethod
    def forecast_mase(actual: List[float], predicted: List[float],
                      in_sample: List[float]) -> Optional[float]:
        """Mean Absolute Scaled Error: the forecast MAE divided by the MAE of the one-step
        naive forecast on the in-sample series (None if that MAE is zero)."""
        actual = np.asarray(actual, dtype=float)
        predicted = np.asarray(predicted, dtype=float)
        in_sample = np.asarray(in_sample, dtype=float)
        if len(in_sample) < 2:
            return None
        scale = float(np.mean(np.abs(np.diff(in_sample))))
        if scale == 0:
            return None
        return float(np.mean(np.abs(actual - predicted)) / scale)

    @staticmethod
    def forecast_rmse(actual: List[float], predicted: List[float]) -> float:
        """Calculate Root Mean Squared Error."""
        actual = np.array(actual)
        predicted = np.array(predicted)
        return float(np.sqrt(np.mean((actual - predicted) ** 2)))
