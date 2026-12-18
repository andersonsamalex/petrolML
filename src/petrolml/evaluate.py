"""Walk-forward validation and metrics."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit

from .models import fit_model


@dataclass
class Split:
    dev_idx: np.ndarray       # rows used for walk-forward CV and final fit
    holdout_idx: np.ndarray   # final untouched test period


def dev_holdout_split(n: int, holdout: int, horizon: int) -> Split:
    """Hold out the last ``holdout`` rows. The ``horizon`` rows before the holdout
    are dropped from dev because their labels look into the holdout period."""
    hold_start = n - holdout
    return Split(np.arange(0, hold_start - horizon), np.arange(hold_start, n))


def walk_forward_splits(n: int, n_splits: int, horizon: int, min_train: int):
    test_size = max((n - min_train - horizon) // n_splits, 1)
    tss = TimeSeriesSplit(n_splits=n_splits, gap=horizon, test_size=test_size)
    return list(tss.split(np.arange(n)))


def classification_metrics(y_true, y_pred, proba, classes) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    binary = len(classes) == 2
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="binary" if binary else "macro", zero_division=0),
    }
    try:
        if binary:
            m["roc_auc"] = roc_auc_score(y_true, proba[:, 1])
            m["average_precision"] = average_precision_score(y_true, proba[:, 1])
            m["brier"] = brier_score_loss(y_true, proba[:, 1])
        else:
            m["roc_auc"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=classes)
    except ValueError:
        m["roc_auc"] = float("nan")
    return m


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "directional_accuracy": float(np.mean((y_pred > 0) == (y_true > 0))),
    }


def _fit_predict(model, task, X_tr, y_tr, X_te, classes, w_tr=None):
    if task == "classification" and pd.Series(y_tr).nunique() < 2:
        # A rare event (e.g. a 2p weekly rise) can be absent from an early training window;
        # most classifiers refuse one class, so predict the (zero) base rate instead.
        model = DummyClassifier(strategy="prior")
    m = fit_model(clone(model), X_tr, y_tr, w_tr)
    pred = m.predict(X_te)
    proba = None
    if task == "classification":
        proba = np.zeros((len(X_te), len(classes)))
        p = m.predict_proba(X_te)
        for j, c in enumerate(m.classes_):
            proba[:, list(classes).index(c)] = p[:, j]
    return pred, proba


def score(task, y_true, pred, proba, classes):
    if task == "classification":
        # A fold with no big moves makes AUC/precision undefined (NaN); that's expected, not news.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", module="sklearn.metrics")
            return classification_metrics(y_true, pred, proba, classes)
    return regression_metrics(y_true, pred)


def cross_validate(model, task: str, X: pd.DataFrame, y: pd.Series, splits,
                   on_fold=None, weight_fn=None) -> tuple[dict, pd.DataFrame]:
    """Pooled out-of-fold metrics across walk-forward folds.

    ``on_fold(fold_number, fold_metrics)`` is called after each fold, for progress reporting.
    ``weight_fn(train_positions)`` returns sample weights for a training window, or None.
    """
    classes = np.unique(y) if task == "classification" else None
    preds, probas, idx = [], [], []
    for i, (tr, te) in enumerate(splits):
        w = weight_fn(tr) if weight_fn else None
        pred, proba = _fit_predict(model, task, X.iloc[tr], y.iloc[tr], X.iloc[te], classes, w)
        preds.append(pred)
        idx.append(te)
        if proba is not None:
            probas.append(proba)
        if on_fold is not None:
            on_fold(i, score(task, y.iloc[te], pred, proba, classes))
    idx = np.concatenate(idx)
    pred = np.concatenate(preds)
    proba = np.vstack(probas) if probas else None
    metrics = score(task, y.iloc[idx], pred, proba, classes)
    oof = pd.DataFrame({"row": idx, "y_true": y.iloc[idx].to_numpy(), "y_pred": pred})
    if proba is not None and proba.shape[1] == 2:
        oof["p1"] = proba[:, 1]
    return metrics, oof


def holdout_predictions(model, task, X, y, split: Split, weight_fn=None):
    """Fit on dev, predict the holdout. Returns (pred, proba, classes)."""
    classes = np.unique(y.iloc[split.dev_idx]) if task == "classification" else None
    w = weight_fn(split.dev_idx) if weight_fn else None
    pred, proba = _fit_predict(model, task, X.iloc[split.dev_idx], y.iloc[split.dev_idx],
                               X.iloc[split.holdout_idx], classes, w)
    return pred, proba, classes


def evaluate_holdout(model, task, X, y, split: Split, weight_fn=None):
    pred, proba, classes = holdout_predictions(model, task, X, y, split, weight_fn)
    return score(task, y.iloc[split.holdout_idx], pred, proba, classes)
