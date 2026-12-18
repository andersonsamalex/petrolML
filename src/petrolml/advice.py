"""Fill-up advice: calibrated chances of a big pump-price move, a calibrated price
range, and a plain verdict.

* Big-move probabilities: the selected classifier's raw scores are Platt-scaled
  (logistic regression on the log-odds) using out-of-sample scores, so "30%" means
  roughly 3 weeks in 10. The calibration is recency-weighted (half-life
  ``calibration_halflife_weeks``), so when big moves become more or less common the
  probabilities follow. The production classifier is still fitted on every row.
* Price range: conformalized quantile regression from MAPIE. LightGBM quantile models
  are fitted on older weeks and the range is widened or narrowed on the most recent
  ``conformalize_weeks`` so it tracks current volatility.

Both adaptive steps are re-fitted every week in the holdout test, using only labels
known at that week, which is how they behave when the pipeline is re-run weekly.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from mapie.regression import ConformalizedQuantileRegressor
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

EPS = 1e-4


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def recency_weights_weeks(positions, newest: int, halflife_weeks: float | None) -> np.ndarray | None:
    if not halflife_weeks:
        return None
    return 0.5 ** ((newest - np.asarray(positions, float)) / float(halflife_weeks))


def fit_calibrator(p_raw, y, sample_weight=None) -> LogisticRegression | None:
    """Platt scaling on out-of-sample scores. None when there's nothing to calibrate."""
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2 or np.ptp(np.asarray(p_raw, float)) == 0:
        return None
    return LogisticRegression(alpha=1e-6, max_iter=1000).fit(  # ~unregularised Platt
        _logit(p_raw), y, sample_weight=sample_weight)


def calibrate(calibrator: LogisticRegression | None, p_raw) -> np.ndarray:
    p_raw = np.asarray(p_raw, float)
    return p_raw if calibrator is None else calibrator.predict_proba(_logit(p_raw))[:, 1]


def rolling_calibrate(hist_scores, hist_y, hist_pos, new_scores, new_y, new_pos, h: int,
                      halflife_weeks: float | None) -> np.ndarray:
    """Calibrate each new week with a calibrator fitted on every score whose label was
    known by then: the history plus earlier new weeks at least ``h`` weeks old."""
    hist_scores, hist_y, hist_pos = map(np.asarray, (hist_scores, hist_y, hist_pos))
    new_scores, new_y, new_pos = map(np.asarray, (new_scores, new_y, new_pos))
    out = np.empty(len(new_scores))
    for i, t in enumerate(new_pos):
        known = new_pos + h <= t
        s = np.r_[hist_scores, new_scores[known]]
        y = np.r_[hist_y, new_y[known]]
        pos = np.r_[hist_pos, new_pos[known]]
        cal = fit_calibrator(s, y, recency_weights_weeks(pos, t, halflife_weeks))
        out[i] = calibrate(cal, new_scores[[i]])[0]
    return out


class CalibratedMoveModel(ClassifierMixin, BaseEstimator):
    """A fitted classifier plus its Platt calibrator."""

    def __init__(self, model=None, calibrator=None):
        self.model = model
        self.calibrator = calibrator

    def predict_proba(self, X):
        raw = self.model.predict_proba(X)
        p1 = raw[:, list(self.model.classes_).index(1)] if 1 in self.model.classes_ else np.zeros(len(X))
        p1 = calibrate(self.calibrator, p1)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def classes_(self):
        return np.array([0, 1])


def alert_metrics(y, p, alert_probability: float) -> dict[str, float]:
    """How a "warn when the chance reaches X" rule would have done."""
    y = np.asarray(y).astype(int)
    alert = np.asarray(p) >= alert_probability
    n_alert, n_event = int(alert.sum()), int(y.sum())
    hits = int((alert & (y == 1)).sum())
    return {
        "events": float(n_event),
        "alerts": float(n_alert),
        "alert_precision": hits / n_alert if n_alert else float("nan"),
        "alert_recall": hits / n_event if n_event else float("nan"),
        "mean_probability": float(np.mean(p)),
        "event_rate": float(np.mean(y)),
    }


# ---------------------------------------------------------------- price range

def fit_quantile_models(X: pd.DataFrame, y: pd.Series, params: dict, confidence: float) -> list:
    """Lower, upper and median LightGBM quantile models, in the order MAPIE's prefit mode expects."""
    alphas = ((1 - confidence) / 2, (1 + confidence) / 2, 0.5)
    return [LGBMRegressor(objective="quantile", alpha=a, random_state=42, verbose=-1, **params).fit(X, y)
            for a in alphas]


# MAPIE passes plain arrays to models fitted on DataFrames; the feature-name warning is noise.
NAME_WARNING = "X does not have valid feature names"


def conformalize(estimators: list, X_cal: pd.DataFrame, y_cal: pd.Series,
                 confidence: float) -> ConformalizedQuantileRegressor:
    model = ConformalizedQuantileRegressor(estimators, confidence_level=confidence, prefit=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=NAME_WARNING)
        return model.conformalize(X_cal, y_cal)


def fit_range(X: pd.DataFrame, y: pd.Series, h: int, params: dict, confidence: float,
              conformalize_weeks: int) -> ConformalizedQuantileRegressor:
    """Quantile models on all but the newest weeks; conformalize on the newest weeks.

    ``h`` rows between the two blocks are dropped because their labels overlap.
    """
    n = len(X)
    c = min(conformalize_weeks, n // 4)
    train_end, conf_start = n - c - h, n - c
    ests = fit_quantile_models(X.iloc[:train_end], y.iloc[:train_end], params, confidence)
    return conformalize(ests, X.iloc[conf_start:], y.iloc[conf_start:], confidence)


def rolling_range(estimators: list, X: pd.DataFrame, y: pd.Series, positions, h: int,
                  conformalize_weeks: int, confidence: float) -> tuple[np.ndarray, np.ndarray]:
    """Range for each row in ``positions``, conformalized on the ``conformalize_weeks``
    latest rows whose labels were known at that row. The estimators must not have been
    trained on those rows."""
    lo, hi = np.empty(len(positions)), np.empty(len(positions))
    for i, t in enumerate(positions):
        cal = np.arange(t - h - conformalize_weeks + 1, t - h + 1)
        _, low, high = predict_range(conformalize(estimators, X.iloc[cal], y.iloc[cal], confidence), X.iloc[[t]])
        lo[i], hi[i] = low[0], high[0]
    return lo, hi


def predict_range(model: ConformalizedQuantileRegressor, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (median, lower, upper)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=NAME_WARNING)
        point, intervals = model.predict_interval(X)
    return np.asarray(point), intervals[:, 0, 0], intervals[:, 1, 0]


def range_metrics(y, lo, hi) -> dict[str, float]:
    y = np.asarray(y, float)
    return {"coverage": float(np.mean((y >= lo) & (y <= hi))),
            "median_width_ppl": float(np.median(hi - lo))}


# ---------------------------------------------------------------- verdict

def verdict(outlook: pd.DataFrame, cfg_advice: dict) -> tuple[str, str]:
    """Plain advice from per-horizon calibrated chances. Returns (headline, reason)."""
    t = cfg_advice["move_threshold_ppl"]
    alert = cfg_advice["alert_probability"]
    rows = outlook[outlook["horizon_w"].isin(cfg_advice["decision_horizons"])]
    if rows.empty or "p_big_rise" not in rows or "p_big_fall" not in rows:
        return "No verdict", "big-move models not trained yet (run `petrolml train`)"
    r = rows.loc[rows["p_big_rise"].idxmax()]
    f = rows.loc[rows["p_big_fall"].idxmax()]

    def _when(h):
        return "next week" if h == 1 else f"within {int(h)} weeks"

    if r["p_big_rise"] >= alert and r["p_big_rise"] >= f["p_big_fall"]:
        return ("Fill up now",
                f"{r['p_big_rise']:.0%} chance of a rise of {t:g}p or more {_when(r['horizon_w'])}")
    if f["p_big_fall"] >= alert:
        return ("Wait if you can",
                f"{f['p_big_fall']:.0%} chance of a fall of {t:g}p or more {_when(f['horizon_w'])}")
    return ("No real difference",
            f"no big move likely: at most {r['p_big_rise']:.0%} chance of a {t:g}p rise and "
            f"{f['p_big_fall']:.0%} chance of a {t:g}p fall over the next "
            f"{int(max(cfg_advice['decision_horizons']))} weeks")
