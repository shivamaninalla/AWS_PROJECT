"""
Pricing-rule layer: decision economics from the AWS price list, and a
non-learning break-even recommender used as an ablation of the classifier.

For an object moved from Standard to Standard-IA on the decision day d, the
cost difference over the rest of the window is linear in the number of future
GETs N:

    cost(move) - cost(stay) = -saving_if_cold + N * cost_per_get

saving_if_cold is the storage saved by IA minus the CopyObject charge, and
cost_per_get is the extra IA request and retrieval charge per GET. Moving pays
off only if N < breakeven_gets = saving_if_cold / cost_per_get.
"""

from typing import Dict

import numpy as np

from src.pricing.s3_pricing import S3Pricing
from src.recommendation.features import observation_features
from src.simulator.arrival_processes import Cohort
from src.simulator.cost_engine import STANDARD, STANDARD_IA


def decision_economics(pricing: S3Pricing, cohort: Cohort, decision_day: int,
                       end_of_window: str = "retain") -> Dict[str, np.ndarray]:
    """Per-object saving_if_cold, cost_per_get and breakeven_gets for a move on decision_day."""
    remaining = cohort.window_days - decision_day
    billed_ia_days = remaining
    if end_of_window == "delete":
        billed_ia_days = max(remaining, pricing.get_min_storage_days(STANDARD_IA))
    dpm = pricing.days_per_month
    gb_std = pricing.billable_gb(STANDARD, cohort.size_bytes)
    gb_ia = pricing.billable_gb(STANDARD_IA, cohort.size_bytes)

    storage_saving = (remaining * gb_std * pricing.price(STANDARD, "storage_gb_month") / dpm
                      - billed_ia_days * gb_ia * pricing.price(STANDARD_IA, "storage_gb_month") / dpm)
    copy_cost = pricing.price(STANDARD_IA, "put_per_1000") / 1000
    saving_if_cold = storage_saving - copy_cost
    cost_per_get = ((pricing.price(STANDARD_IA, "get_per_1000")
                     - pricing.price(STANDARD, "get_per_1000")) / 1000
                    + gb_ia * pricing.price(STANDARD_IA, "retrieval_per_gb"))
    return {
        "saving_if_cold": saving_if_cold,
        "cost_per_get": cost_per_get,
        "breakeven_gets": np.where(saving_if_cold > 0, saving_if_cold / cost_per_get, 0.0),
        "gb_ia": gb_ia,
    }


class PricingRuleRecommender:
    """
    Break-even rule: assume the observed GET rate continues, and move to
    Standard-IA if the projected GETs for the rest of the window are below the
    break-even count. No learning; every threshold comes from the price list.
    """

    name = "pricing_rule"

    def __init__(self, pricing: S3Pricing = None, end_of_window: str = "retain"):
        self.pricing = pricing or S3Pricing()
        self.end_of_window = end_of_window

    def recommend(self, cohort: Cohort, decision_day: int) -> Dict[str, np.ndarray]:
        feats = observation_features(cohort, decision_day)
        econ = decision_economics(self.pricing, cohort, decision_day, self.end_of_window)
        rate = feats["gets_total"].to_numpy() / decision_day
        projected = rate * (cohort.window_days - decision_day)
        move = (econ["saving_if_cold"] > 0) & (projected < econ["breakeven_gets"])
        return {
            "move": move,
            "recommended_class": np.where(move, STANDARD_IA, STANDARD),
            "projected_gets": projected,
            "breakeven_gets": econ["breakeven_gets"],
        }
