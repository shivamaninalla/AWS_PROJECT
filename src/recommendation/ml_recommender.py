"""
Predictive storage-class recommender for Standard vs Standard-IA.

On the decision day d the recommender sees the features in features.py
(days 0 .. d-1 only) and decides whether to copy each object to Standard-IA.
Two model types are supported; both are trained on the training cohort only:

- "classifier": XGBoost classifier on the hindsight-oracle class. Because the
  label is itself cost-defined, the object is moved when P(Standard-IA) > 0.5.
- "count": XGBoost Poisson regression on the number of GETs in days d .. W-1.
  The cost difference of moving is linear in future GETs N
  (pricing_rule.decision_economics), so moving when E[N] < breakeven_gets is
  the exact expected-cost decision under the price list.

In both cases the pricing layer first rules out moves that cannot pay off
(saving_if_cold <= 0, e.g. objects too small to cover the CopyObject charge).

Builds on the lightweight per-workload model of Yang et al. (2025).
"""

import json
from pathlib import Path
from typing import Dict

import numpy as np

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
    XGBOOST_IMPORT_ERROR = None
except ImportError as exc:
    XGBOOST_AVAILABLE = False
    XGBOOST_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    xgb = None

from src.pricing.s3_pricing import S3Pricing
from src.recommendation.features import FEATURE_NAMES, observation_features
from src.recommendation.pricing_rule import decision_economics
from src.simulator.arrival_processes import Cohort
from src.simulator.cost_engine import STANDARD, STANDARD_IA

MODEL_TYPES = ("classifier", "count")

DEFAULT_HYPERPARAMETERS = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.1,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
}


class MLRecommender:
    """XGBoost model + pricing layer deciding Standard vs Standard-IA on the decision day."""

    name = "recommender"

    def __init__(self, config: Dict = None, pricing: S3Pricing = None,
                 end_of_window: str = "retain", seed: int = 42):
        if not XGBOOST_AVAILABLE:
            raise ImportError(f"XGBoost could not be imported ({XGBOOST_IMPORT_ERROR})")
        config = config or {}
        self.pricing = pricing or S3Pricing()
        self.end_of_window = end_of_window
        self.seed = seed
        self.model_type = config.get("model", "classifier")
        if self.model_type not in MODEL_TYPES:
            raise ValueError(f"model must be one of {MODEL_TYPES}")
        self.hyperparams = {**DEFAULT_HYPERPARAMETERS, **config.get("hyperparameters", {})}
        self.cv_folds = config.get("cv_folds", 5)
        self.model = None
        # Every prediction goes through the XGBoost Booster, both after fit() and after
        # load(), so the simulation and the day-7 Lambda share one prediction path and
        # the Lambda needs no scikit-learn.
        self.booster = None
        self.constant_prediction = None

    def _new_model(self):
        common = {"random_state": self.seed, "n_jobs": 1, **self.hyperparams}
        if self.model_type == "classifier":
            return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **common)
        return xgb.XGBRegressor(objective="count:poisson", **common)

    def _targets(self, cohort: Cohort, oracle_class: np.ndarray, decision_day: int) -> np.ndarray:
        if self.model_type == "classifier":
            return (np.asarray(oracle_class) == STANDARD_IA).astype(int)
        return cohort.gets[:, decision_day:].sum(axis=1)

    def _decide(self, cohort: Cohort, score: np.ndarray, decision_day: int) -> np.ndarray:
        econ = decision_economics(self.pricing, cohort, decision_day, self.end_of_window)
        if self.model_type == "classifier":
            return (econ["saving_if_cold"] > 0) & (score > 0.5)
        return (econ["saving_if_cold"] > 0) & (score < econ["breakeven_gets"])

    def fit(self, cohort: Cohort, oracle_class: np.ndarray, decision_day: int,
            shuffle_targets: bool = False) -> Dict:
        """
        Train on a cohort whose hindsight outcome is known. shuffle_targets
        permutes the targets across objects (leakage check only).
        """
        X = observation_features(cohort, decision_day)
        y = self._targets(cohort, oracle_class, decision_day)
        if shuffle_targets:
            y = np.random.default_rng(self.seed).permutation(y)

        if np.ptp(y) == 0:
            # Constant target: the model can only repeat it.
            self.constant_prediction = float(y[0])
            oof = np.full(len(y), self.constant_prediction)
        else:
            # Imported here so that the day-7 Lambda, which only predicts, needs no scikit-learn.
            from sklearn.model_selection import KFold, cross_val_predict
            cv = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)
            method = "predict_proba" if self.model_type == "classifier" else "predict"
            oof = cross_val_predict(self._new_model(), X, y, cv=cv, method=method)
            if self.model_type == "classifier":
                oof = oof[:, 1]
            self.model = self._new_model()
            self.model.fit(X, y)
            self.booster = self.model.get_booster()

        oracle_is_ia = np.asarray(oracle_class) == STANDARD_IA
        oof_move = self._decide(cohort, oof, decision_day)
        return {
            "model": self.model_type,
            "n_train": int(len(y)),
            "share_standard_ia": float(oracle_is_ia.mean()),
            "oof_decision_accuracy": float((oof_move == oracle_is_ia).mean()),
            "shuffled_targets": shuffle_targets,
            "features": FEATURE_NAMES,
            "hyperparameters": self.hyperparams,
        }

    def score(self, cohort: Cohort, decision_day: int) -> np.ndarray:
        """P(Standard-IA) for the classifier, expected future GETs for the count model."""
        if self.booster is None and self.constant_prediction is None:
            raise ValueError("Model not trained. Call fit() first.")
        if self.constant_prediction is not None:
            return np.full(cohort.n_objects, self.constant_prediction)
        X = observation_features(cohort, decision_day)
        # binary:logistic -> P(class 1); count:poisson -> expected count.
        return self.booster.predict(xgb.DMatrix(X))

    def recommend(self, cohort: Cohort, decision_day: int) -> Dict[str, np.ndarray]:
        """Decide, per object, whether to copy it to Standard-IA on decision_day."""
        score = self.score(cohort, decision_day)
        move = self._decide(cohort, score, decision_day)
        result = {
            "move": move,
            "recommended_class": np.where(move, STANDARD_IA, STANDARD),
            "score": score,
        }
        if self.model_type == "count":
            # Supporting savings estimate: expected saving of each move under the price list.
            econ = decision_economics(self.pricing, cohort, decision_day, self.end_of_window)
            result["expected_saving_usd"] = np.where(
                move, econ["saving_if_cold"] - score * econ["cost_per_get"], 0.0)
        return result

    def save(self, directory: str) -> None:
        """Write the fitted model and its settings, so the live run uses exactly this model."""
        if self.booster is None and self.constant_prediction is None:
            raise ValueError("Model not trained. Call fit() first.")
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        if self.booster is not None:
            self.booster.save_model(str(out / "model.json"))
        settings = {"model": self.model_type, "hyperparameters": self.hyperparams,
                    "end_of_window": self.end_of_window, "seed": self.seed,
                    "constant_prediction": self.constant_prediction, "features": FEATURE_NAMES}
        (out / "settings.json").write_text(json.dumps(settings, indent=2))

    @classmethod
    def load(cls, directory: str, pricing: S3Pricing = None) -> "MLRecommender":
        """Load a model written by save()."""
        src = Path(directory)
        settings = json.loads((src / "settings.json").read_text())
        rec = cls({"model": settings["model"], "hyperparameters": settings["hyperparameters"]},
                  pricing, settings["end_of_window"], settings["seed"])
        rec.constant_prediction = settings["constant_prediction"]
        if rec.constant_prediction is None:
            rec.booster = xgb.Booster()
            rec.booster.load_model(str(src / "model.json"))
        return rec

    def get_metadata(self) -> Dict:
        return {
            "method": f"xgboost_{self.model_type}",
            "reference": "Yang et al. (2025), MLSys 2025",
            "hyperparameters": self.hyperparams,
            "features": FEATURE_NAMES,
        }
