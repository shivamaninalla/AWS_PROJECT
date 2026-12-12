"""Tests for the Standard vs Standard-IA recommenders."""

import numpy as np
import pytest

from src.pricing.s3_pricing import S3Pricing
from src.recommendation.features import observation_features
from src.recommendation.ml_recommender import MLRecommender
from src.recommendation.pricing_rule import PricingRuleRecommender, decision_economics
from src.simulator.arrival_processes import Cohort, generate_cohort
from src.simulator.cost_engine import STANDARD, STANDARD_IA, CostEngine, hindsight_oracle

GIB = 1024 ** 3


def manual_cohort(rows, size_bytes=GIB):
    gets = np.array(rows, dtype=np.int64)
    sizes = np.full(gets.shape[0], size_bytes, dtype=np.int64)
    return Cohort("m", "manual", [f"o{i}" for i in range(len(rows))], sizes, gets)


def test_features_ignore_days_after_decision():
    c = generate_cohort("c", {"process": "development", "n_objects": 50}, 45, seed=1)
    before = observation_features(c, 7)
    c.gets[:, 7:] += 100
    assert before.equals(observation_features(c, 7))


def test_breakeven_for_one_gib_object():
    econ = decision_economics(S3Pricing(), manual_cohort([[0] * 45]), 7)
    # 38 IA days save ~$0.0133; each IA GET of 1 GiB costs ~$0.01 extra.
    assert 1.2 < econ["breakeven_gets"][0] < 1.4


def test_tiny_objects_are_never_worth_moving():
    c = manual_cohort([[0] * 45], size_bytes=129 * 1024)
    assert decision_economics(S3Pricing(), c, 7)["saving_if_cold"][0] < 0
    assert not PricingRuleRecommender().recommend(c, 7)["move"][0]


def test_pricing_rule_moves_idle_and_keeps_hot():
    rec = PricingRuleRecommender().recommend(manual_cohort([[0] * 45, [3] * 45]), 7)
    assert list(rec["recommended_class"]) == [STANDARD_IA, STANDARD]


def train_and_test():
    train = generate_cohort("train", {"process": "development", "n_objects": 600}, 45, seed=1)
    test = generate_cohort("test", {"process": "development", "n_objects": 200}, 45, seed=2)
    labels = hindsight_oracle(CostEngine(), train)["oracle_class"]
    return train, test, labels


@pytest.mark.parametrize("model_type", ["classifier", "count"])
def test_ml_recommender_fit_and_recommend(model_type):
    train, test, labels = train_and_test()
    model = MLRecommender({"model": model_type, "cv_folds": 3,
                           "hyperparameters": {"n_estimators": 30}})
    info = model.fit(train, labels, 7)
    assert info["model"] == model_type
    rec = model.recommend(test, 7)
    assert rec["move"].shape == (200,)
    oracle = hindsight_oracle(CostEngine(), test)["oracle_class"]
    assert (rec["recommended_class"] == oracle).mean() > 0.5
    # The model may only move objects whose move can pay off at all.
    econ = decision_economics(S3Pricing(), test, 7)
    assert (econ["saving_if_cold"][rec["move"]] > 0).all()


def test_count_model_moves_only_below_breakeven():
    train, test, labels = train_and_test()
    model = MLRecommender({"model": "count", "cv_folds": 3,
                           "hyperparameters": {"n_estimators": 30}})
    model.fit(train, labels, 7)
    rec = model.recommend(test, 7)
    econ = decision_economics(S3Pricing(), test, 7)
    assert (rec["score"][rec["move"]] < econ["breakeven_gets"][rec["move"]]).all()
    assert (rec["expected_saving_usd"][rec["move"]] > 0).all()


def test_ml_recommender_single_class_training():
    train, _, _ = train_and_test()
    model = MLRecommender({"cv_folds": 3})
    model.fit(train, np.full(train.n_objects, STANDARD), 7)
    assert not model.recommend(train, 7)["move"].any()


def test_ml_recommender_rejects_unknown_model():
    with pytest.raises(ValueError):
        MLRecommender({"model": "neural_net"})


def test_ml_recommender_requires_fit():
    train, _, _ = train_and_test()
    with pytest.raises(ValueError):
        MLRecommender().recommend(train, 7)
