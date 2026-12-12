"""
Features available to a recommender on the decision day.

Only GETs from days 0 .. decision_day - 1 are used, so the recommender never
sees the part of the window that defines its ground truth.
"""

import numpy as np
import pandas as pd

from src.simulator.arrival_processes import Cohort

FEATURE_NAMES = [
    "log_size_mb",
    "gets_total",
    "gets_day0",
    "gets_last_1d",
    "gets_last_3d",
    "active_days",
    "days_since_last_get",
    "trend",
]


def observation_features(cohort: Cohort, decision_day: int) -> pd.DataFrame:
    """One row of features per object, from the first decision_day days only."""
    if not 1 <= decision_day < cohort.window_days:
        raise ValueError("decision_day must be inside the window")
    seen = cohort.gets[:, :decision_day]
    d = decision_day
    half = max(d // 2, 1)

    accessed = seen > 0
    any_access = accessed.any(axis=1)
    last_day = np.where(any_access, d - 1 - np.argmax(accessed[:, ::-1], axis=1), -1)
    total = seen.sum(axis=1)

    return pd.DataFrame({
        "log_size_mb": np.log(cohort.size_bytes / 1024 ** 2),
        "gets_total": total,
        "gets_day0": seen[:, 0],
        "gets_last_1d": seen[:, -1],
        "gets_last_3d": seen[:, -3:].sum(axis=1),
        "active_days": accessed.sum(axis=1),
        # Days since the last GET; the upload on day 0 counts when there was none.
        "days_since_last_get": np.where(any_access, d - last_day, d),
        "trend": (seen[:, half:].sum(axis=1) - seen[:, :half].sum(axis=1)) / (total + 1.0),
    }, columns=FEATURE_NAMES)
