"""Model registry. Every entry returns a scikit-learn compatible estimator.

To trial a new model: add a factory here and a grid under ``models:`` in
config/pipeline.yaml.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


class RuleClassifier(ClassifierMixin, BaseEstimator):
    """Baseline: predict the direction of one feature column (e.g. last week's move)."""

    def __init__(self, column: str = "pretax_chg_1w", threshold: float = 0.2, direction_mode: str = "binary"):
        self.column = column
        self.threshold = threshold
        self.direction_mode = direction_mode

    def fit(self, X: pd.DataFrame, y, sample_weight=None):
        self.classes_ = np.unique(y)
        return self

    def _labels(self, X: pd.DataFrame) -> np.ndarray:
        v = X[self.column].fillna(0.0).to_numpy()
        if self.direction_mode == "ternary":
            return np.select([v < -self.threshold, v > self.threshold], [0, 2], default=1)
        return (v > self.threshold).astype(int)

    def predict(self, X):
        return self._labels(X)

    def predict_proba(self, X):
        labels = self._labels(X)
        proba = np.full((len(labels), len(self.classes_)), 0.25 / max(len(self.classes_) - 1, 1))
        for i, c in enumerate(self.classes_):
            proba[labels == c, i] = 0.75
        return proba / proba.sum(axis=1, keepdims=True)


class ErrorCorrectionOLS(RegressorMixin, BaseEstimator):
    """Classical benchmark: OLS of the future rate on wholesale moves and the margin gap.

    The margin term captures pump prices reverting towards wholesale cost
    (an error-correction model in spirit).
    """

    def __init__(self, columns: tuple[str, ...] = ("wholesale_chg_1w", "wholesale_chg_2w", "wholesale_chg_4w",
                                                   "margin_z_52w", "margin_ppl", "pretax_chg_1w")):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y, sample_weight=None):
        Xc = sm.add_constant(X[list(self.columns)].fillna(0.0), has_constant="add")
        w = np.ones(len(Xc)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.result_ = sm.WLS(np.asarray(y, dtype=float), Xc, weights=w).fit()
        return self

    def predict(self, X: pd.DataFrame):
        Xc = sm.add_constant(X[list(self.columns)].fillna(0.0), has_constant="add")
        return np.asarray(self.result_.predict(Xc))


# keep_empty_features: early folds can predate a series (e.g. Brent futures start 2007);
# keep the column (filled with 0) instead of dropping it with a warning.
def _scaled(model):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), model)


def _imputed(model):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), model)


SEED = 42

CLASSIFIERS: dict[str, Callable[..., BaseEstimator]] = {
    "majority": lambda ctx, **p: DummyClassifier(strategy="most_frequent"),
    # Big-move baseline: always says the historical frequency (e.g. "3% chance").
    "base_rate": lambda ctx, **p: DummyClassifier(strategy="prior"),
    "persistence": lambda ctx, **p: RuleClassifier("pretax_chg_1w", ctx["threshold"], ctx["direction_mode"]),
    "oil_rule": lambda ctx, **p: RuleClassifier("wholesale_chg_2w", ctx["threshold"], ctx["direction_mode"]),
    "logistic": lambda ctx, **p: _scaled(LogisticRegression(max_iter=2000, class_weight="balanced", **p)),
    "random_forest": lambda ctx, **p: _imputed(
        RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1, **p)),
    "hist_gb": lambda ctx, **p: HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED, **p),
    "lightgbm": lambda ctx, **p: LGBMClassifier(class_weight="balanced", random_state=SEED, verbose=-1, **p),
    "xgboost": lambda ctx, **p: XGBClassifier(random_state=SEED, n_jobs=-1, **p),
}

REGRESSORS: dict[str, Callable[..., BaseEstimator]] = {
    "zero_change": lambda ctx, **p: DummyRegressor(strategy="constant", constant=0.0),
    "ridge": lambda ctx, **p: _scaled(Ridge(**p)),
    "ecm_ols": lambda ctx, **p: ErrorCorrectionOLS(),
    "random_forest": lambda ctx, **p: _imputed(RandomForestRegressor(random_state=SEED, n_jobs=-1, **p)),
    "lightgbm": lambda ctx, **p: LGBMRegressor(random_state=SEED, verbose=-1, **p),
}

REGISTRY = {"classification": CLASSIFIERS, "regression": REGRESSORS}

# Models that only use their own rule; reported as baselines.
BASELINES = {"majority", "base_rate", "persistence", "oil_rule", "zero_change"}


def recency_weights(dates: pd.Series, halflife_years: float | None) -> np.ndarray | None:
    """Exponential decay by age relative to the newest row; mean weight 1."""
    if not halflife_years:
        return None
    age_years = (dates.max() - dates).dt.days.to_numpy() / 365.25
    w = 0.5 ** (age_years / float(halflife_years))
    return w / w.mean()


def fit_model(model: BaseEstimator, X, y, sample_weight=None) -> BaseEstimator:
    """Fit, routing sample weights to the final step of a Pipeline."""
    if sample_weight is None:
        return model.fit(X, y)
    if isinstance(model, Pipeline):
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": sample_weight})
    return model.fit(X, y, sample_weight=sample_weight)


HALFLIFE_KEY = "recency_halflife_years"  # training setting carried in params, not an estimator argument


def make_model(task: str, name: str, ctx: dict, params: dict) -> BaseEstimator:
    try:
        factory = REGISTRY[task][name]
    except KeyError as exc:
        raise KeyError(f"Unknown {task} model '{name}'. Known: {sorted(REGISTRY[task])}") from exc
    return factory(ctx, **{k: v for k, v in params.items() if k != HALFLIFE_KEY})
