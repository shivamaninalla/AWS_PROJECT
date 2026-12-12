"""
Day-by-day cost engine (the simulated clock) and the hindsight oracle.

Costs are charged per object per day over the observation window [0, W):
storage, PUT/COPY/transition requests, GET requests, Standard-IA retrieval and
Intelligent-Tiering monitoring. Days run on a simulated clock, so a 45-day
window is evaluated in milliseconds and tests can check any single day.

Every policy returns, per cost item, the per-object total over the window, and
"daily", an (objects x days) matrix of the total cost charged on each day. The
daily matrix feeds the cost forecasts.

Window definition (fixed before results):
- Costs are those accrued inside the window. With end_of_window = "retain",
  objects are assumed to stay stored after the window, so Standard-IA minimum
  duration charges arise only from deletions inside the window (there are none
  in this design). With "delete", every object is deleted at the end of the
  window and Standard-IA objects with fewer than 30 days of residency are
  charged for the remaining days on the last day, as AWS does on early deletion.
- Storage is charged per day as price_per_GB_month / days_per_month.
"""

from typing import Dict

import numpy as np

from src.pricing.s3_pricing import S3Pricing
from src.simulator.arrival_processes import Cohort

STANDARD = "STANDARD"
STANDARD_IA = "STANDARD_IA"
INTELLIGENT_TIERING = "INTELLIGENT_TIERING"

COST_ITEMS = ["storage", "requests", "retrieval", "monitoring", "early_deletion"]


class CostEngine:
    """Itemised per-object, per-day cost of a placement policy over the window."""

    def __init__(self, pricing: S3Pricing = None, end_of_window: str = "retain"):
        if end_of_window not in ("retain", "delete"):
            raise ValueError("end_of_window must be 'retain' or 'delete'")
        self.pricing = pricing or S3Pricing()
        self.end_of_window = end_of_window

    def _per_day(self, storage_class: str, item: str = "storage_gb_month") -> float:
        return self.pricing.price(storage_class, item) / self.pricing.days_per_month

    @staticmethod
    def _finish(daily: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Per-item (objects x days) matrices -> per-object totals plus the daily total matrix."""
        costs = {item: daily[item].sum(axis=1) for item in COST_ITEMS}
        costs["daily"] = sum(daily[item] for item in COST_ITEMS)
        costs["total"] = costs["daily"].sum(axis=1)
        return costs

    def standard_ia_schedule(self, cohort: Cohort, ia_from_day: np.ndarray,
                             upload_class: str = STANDARD,
                             transition: str = "copy") -> Dict[str, np.ndarray]:
        """
        Cost of a Standard -> Standard-IA schedule.

        ia_from_day[i] is the first day object i is billed as Standard-IA
        (0 = uploaded straight to IA, >= W = never moved). transition is
        "copy" (CopyObject, billed as a PUT to the destination class) or
        "lifecycle" (lifecycle transition request).
        """
        n, w = cohort.gets.shape
        ia_from_day = np.asarray(ia_from_day)
        days = np.arange(w)[None, :]
        in_ia = days >= ia_from_day[:, None]
        if upload_class == STANDARD_IA:
            in_ia[:] = True

        gb_std = self.pricing.billable_gb(STANDARD, cohort.size_bytes)[:, None]
        gb_ia = self.pricing.billable_gb(STANDARD_IA, cohort.size_bytes)[:, None]
        daily = {item: np.zeros((n, w)) for item in COST_ITEMS}
        daily["storage"] = np.where(in_ia, gb_ia * self._per_day(STANDARD_IA),
                                    gb_std * self._per_day(STANDARD))

        get_price = np.where(in_ia, self.pricing.price(STANDARD_IA, "get_per_1000"),
                             self.pricing.price(STANDARD, "get_per_1000")) / 1000
        daily["requests"] = cohort.gets * get_price
        daily["requests"][:, 0] += self.pricing.price(upload_class, "put_per_1000") / 1000
        moved = (ia_from_day > 0) & (ia_from_day < w) & (upload_class == STANDARD)
        move_item = "put_per_1000" if transition == "copy" else "transition_in_per_1000"
        rows = np.flatnonzero(moved)
        daily["requests"][rows, ia_from_day[rows]] += self.pricing.price(STANDARD_IA, move_item) / 1000
        daily["retrieval"] = cohort.gets * in_ia * gb_ia * self.pricing.price(
            STANDARD_IA, "retrieval_per_gb")

        if self.end_of_window == "delete":
            ia_days = in_ia.sum(axis=1)
            min_days = self.pricing.get_min_storage_days(STANDARD_IA)
            short = np.where(ia_days > 0, np.maximum(min_days - ia_days, 0), 0)
            daily["early_deletion"][:, -1] = short * gb_ia[:, 0] * self._per_day(STANDARD_IA)
        return self._finish(daily)

    def always(self, cohort: Cohort, storage_class: str) -> Dict[str, np.ndarray]:
        """Object stays in one class (STANDARD or STANDARD_IA) for the whole window."""
        never = np.full(cohort.n_objects, cohort.window_days)
        if storage_class == STANDARD:
            return self.standard_ia_schedule(cohort, never)
        if storage_class == STANDARD_IA:
            return self.standard_ia_schedule(cohort, np.zeros(cohort.n_objects, dtype=int),
                                             upload_class=STANDARD_IA)
        raise ValueError(f"Unsupported class for 'always': {storage_class}")

    def lifecycle(self, cohort: Cohort, transition_days: int = 30) -> Dict[str, np.ndarray]:
        """Lifecycle rule: Standard until transition_days, then Standard-IA."""
        days = np.full(cohort.n_objects, transition_days)
        return self.standard_ia_schedule(cohort, days, transition="lifecycle")

    def move_at(self, cohort: Cohort, move: np.ndarray, decision_day: int) -> Dict[str, np.ndarray]:
        """Recommender arm: objects with move[i] True are copied to IA on decision_day."""
        days = np.where(np.asarray(move, dtype=bool), decision_day, cohort.window_days)
        return self.standard_ia_schedule(cohort, days, transition="copy")

    def intelligent_tiering_tiers(self, cohort: Cohort) -> np.ndarray:
        """
        Daily tier of each object: True = Infrequent Access tier.

        The upload counts as an access on day 0. On day t the object is in the
        Infrequent tier if it was not accessed on any of the previous
        idle_days_to_infrequent days. An access on day t moves it back to the
        Frequent tier from day t + 1.
        """
        n, w = cohort.gets.shape
        idle_needed = int(self.pricing.price(INTELLIGENT_TIERING, "idle_days_to_infrequent", 30))
        last_access = np.zeros(n, dtype=int)
        infrequent = np.zeros((n, w), dtype=bool)
        for t in range(w):
            infrequent[:, t] = (t - last_access) >= idle_needed
            last_access = np.where(cohort.gets[:, t] > 0, t, last_access)
        return infrequent

    def intelligent_tiering(self, cohort: Cohort,
                            observed_infrequent: np.ndarray = None) -> Dict[str, np.ndarray]:
        """
        Objects uploaded straight to Intelligent-Tiering (archive tiers off).

        By default the daily tier is modelled from the 30-day rule. In the live
        analysis the tier observed in S3 Inventory is passed as observed_infrequent
        (objects x days, True = Infrequent Access tier) and priced instead.
        """
        n, w = cohort.gets.shape
        it = INTELLIGENT_TIERING
        gb = (cohort.size_bytes / 1024 ** 3)[:, None]
        monitored = cohort.size_bytes >= self.pricing.price(it, "min_monitored_size_kb", 128) * 1024
        tiers = (self.intelligent_tiering_tiers(cohort) if observed_infrequent is None
                 else np.asarray(observed_infrequent, dtype=bool))
        infrequent = tiers & monitored[:, None]

        daily = {item: np.zeros((n, w)) for item in COST_ITEMS}
        daily["storage"] = gb * np.where(infrequent,
                                         self._per_day(it, "infrequent_storage_gb_month"),
                                         self._per_day(it))
        daily["requests"] = cohort.gets * self.pricing.price(it, "get_per_1000") / 1000
        daily["requests"][:, 0] += self.pricing.price(it, "put_per_1000") / 1000
        daily["monitoring"] = np.repeat(monitored[:, None], w, axis=1) * (
            self.pricing.price(it, "monitoring_per_1000_objects_month") / 1000
            / self.pricing.days_per_month)
        return self._finish(daily)


def hindsight_oracle(engine: CostEngine, cohort: Cohort) -> Dict[str, np.ndarray]:
    """
    Ground truth: the class (Standard or Standard-IA, held for the whole window)
    with the lower total cost in hindsight. Ties go to Standard.
    """
    std = engine.always(cohort, STANDARD)["total"]
    ia = engine.always(cohort, STANDARD_IA)["total"]
    is_ia = ia < std
    return {
        "oracle_class": np.where(is_ia, STANDARD_IA, STANDARD),
        "oracle_cost": np.minimum(std, ia),
        "cost_standard": std,
        "cost_standard_ia": ia,
    }
