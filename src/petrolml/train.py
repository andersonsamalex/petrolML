"""Trial every configured model for every horizon and task, log to MLflow,
write a leaderboard, and save the best model per (task, horizon)."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import ParameterGrid

from . import advice, dataset
from .config import PROJECT_ROOT, Config
from .evaluate import (
    classification_metrics,
    cross_validate,
    dev_holdout_split,
    evaluate_holdout,
    holdout_predictions,
    walk_forward_splits,
)
from .features import feature_columns
from .models import BASELINES, HALFLIFE_KEY, fit_model, make_model, recency_weights
from .progress import console, make_progress

# Higher is better for these; lower is better for the rest.
MAXIMISE = {"balanced_accuracy", "accuracy", "f1", "roc_auc", "average_precision", "r2", "directional_accuracy"}

# Task name -> estimator type. "rise"/"fall": pump price moves by at least advice.move_threshold_ppl.
TASKS = {"classification": "classification", "regression": "regression",
         "rise": "classification", "fall": "classification"}
MOVE_TASKS = {"rise", "fall"}


def _target_col(task: str, h: int) -> str:
    return {"classification": f"y_dir_{h}w", "regression": f"y_rate_{h}w",
            "rise": f"y_rise_{h}w", "fall": f"y_fall_{h}w"}[task]


def _grid_key(task: str) -> str:
    return "moves" if task in MOVE_TASKS else task


def _primary(ecfg: dict, task: str) -> str:
    return ecfg[{"classification": "primary_metric_classification", "regression": "primary_metric_regression"}
                .get(task, "primary_metric_moves")]


def _setup_mlflow(cfg: Config) -> None:
    mlflow.set_tracking_uri(cfg.mlflow_uri)
    name = cfg["mlflow_experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(PROJECT_ROOT / "mlruns").as_uri())
    mlflow.set_experiment(name)


def _trials(cfg: Config, task: str, only_models: list[str] | None):
    halflives = cfg["evaluation"].get("recency_halflife_years") or [None]
    for name, grid in cfg["models"][_grid_key(task)].items():
        if only_models and name not in only_models and name not in BASELINES:
            continue
        grid = dict(grid or {})
        if name not in BASELINES:  # rule baselines ignore weights
            grid[HALFLIFE_KEY] = list(halflives)
        for params in ParameterGrid(grid):
            yield name, params


def _weight_fn(dates: pd.Series, params: dict):
    """Recency weights for a training window, measured from that window's newest row."""
    hl = params.get(HALFLIFE_KEY)
    if not hl:
        return None
    return lambda pos: recency_weights(dates.iloc[pos], hl)


def _finite(metrics: dict) -> dict:
    return {k: float(v) for k, v in metrics.items() if np.isfinite(v)}


def run(cfg: Config, only_models: list[str] | None = None, log_mlflow: bool = True) -> pd.DataFrame:
    with console.status("Loading dataset..."):
        df = dataset.load(cfg)
    feats = feature_columns(df)
    tcfg, ecfg = cfg["target"], cfg["evaluation"]
    ctx = {"threshold": tcfg["threshold_ppl"], "direction_mode": tcfg["direction_mode"]}
    models_dir, reports_dir = cfg.path("models_dir"), cfg.path("reports_dir")
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)
    if log_mlflow:
        with console.status("Connecting to MLflow tracking store..."):
            _setup_mlflow(cfg)

    acfg = cfg["advice"]
    groups = [(h, task) for h in tcfg["horizons"] for task in TASKS]
    n_trials = sum(len(list(_trials(cfg, task, only_models))) for _, task in groups)
    n_range_steps = 0 if only_models else len(tcfg["horizons"])
    parent = (mlflow.start_run(run_name=f"train {pd.Timestamp.now():%Y-%m-%d %H:%M}") if log_mlflow
              else contextlib.nullcontext())

    rows = []
    done = 0
    with parent, make_progress() as progress:
        if log_mlflow:
            mlflow.set_tags({"kind": "training session", "models": ",".join(only_models or ["all"])})
            mlflow.log_params({"n_trials": n_trials, "fuel": tcfg["fuel"], "basis": tcfg["basis"],
                               "horizons": ",".join(map(str, tcfg["horizons"])),
                               "move_threshold_ppl": acfg["move_threshold_ppl"]})
        overall = progress.add_task("[bold]All trials", total=n_trials + len(groups) + n_range_steps)
        fold_bar = progress.add_task("Folds", total=ecfg["n_splits"])

        for h, task in groups:
            kind = TASKS[task]
            ycol = _target_col(task, h)
            data = df[df[ycol].notna()].reset_index(drop=True)
            X = data[feats]
            y = data[ycol].astype(int) if kind == "classification" else data[ycol]
            dates = data["date"]
            split = dev_holdout_split(len(data), ecfg["holdout_weeks"], h)
            folds = walk_forward_splits(len(split.dev_idx), ecfg["n_splits"], h, ecfg["min_train_weeks"])
            X_dev, y_dev = X.iloc[split.dev_idx], y.iloc[split.dev_idx]
            dev_dates = dates.iloc[split.dev_idx]
            primary = _primary(ecfg, task)
            oofs: dict[tuple[str, str], pd.DataFrame] = {}  # out-of-fold scores, for calibration

            for name, params in _trials(cfg, task, only_models):
                label = f"{h}w {task[:5]} {name}"
                progress.update(overall, description=f"[bold]All trials[/] ({label})")
                progress.reset(fold_bar, total=len(folds), description=f"  {label} folds")
                child = (mlflow.start_run(run_name=f"{task}-{name}-{h}w", nested=True) if log_mlflow
                         else contextlib.nullcontext())
                with child:
                    if log_mlflow:
                        mlflow.set_tags({"task": task, "model": name, "horizon_w": h,
                                         "fuel": tcfg["fuel"], "basis": tcfg["basis"]})
                        mlflow.log_params({**params, "horizon_w": h, "n_features": len(feats)})

                    def on_fold(i, fm, _primary=primary):
                        progress.advance(fold_bar)
                        if log_mlflow and np.isfinite(fm[_primary]):
                            mlflow.log_metric(f"fold_{_primary}", float(fm[_primary]), step=i)

                    model = make_model(kind, name, ctx, params)
                    metrics, oof = cross_validate(model, kind, X_dev, y_dev, folds, on_fold=on_fold,
                                                  weight_fn=_weight_fn(dev_dates, params))
                    if task in MOVE_TASKS:
                        oofs[(name, json.dumps(params, sort_keys=True))] = oof
                    if log_mlflow:
                        mlflow.log_metrics({f"cv_{k}": v for k, v in _finite(metrics).items()})
                row = {"horizon_w": h, "task": task, "model": name,
                       "params": json.dumps(params, sort_keys=True), **{f"cv_{k}": v for k, v in metrics.items()}}
                rows.append(row)
                short = " ".join(f"{'halflife' if k == HALFLIFE_KEY else k}={v}" for k, v in params.items())
                progress.console.print(f"  {h}w {task[:5]} {name:<14} cv_{primary}=[cyan]{metrics[primary]:.4f}[/]"
                                       f"  [dim]{short}[/]", overflow="ellipsis", no_wrap=True)
                done += 1
                progress.advance(overall)
                if log_mlflow:
                    mlflow.log_metric("trials_done", done, step=done)

            progress.update(overall, description=f"[bold]All trials[/] ({h}w {task[:5]}: holdout + save)")
            # Select best on CV, then score it and the baselines on the untouched holdout.
            board = pd.DataFrame([r for r in rows if r["horizon_w"] == h and r["task"] == task])
            asc = primary not in MAXIMISE
            board = board.sort_values(f"cv_{primary}", ascending=asc)
            best = board.iloc[0]
            to_hold = pd.concat([board.iloc[[0]], board[board["model"].isin(BASELINES)]]).drop_duplicates(
                ["model", "params"])
            hold_raw: dict[tuple[str, str], np.ndarray] = {}
            for _, r in to_hold.iterrows():
                p = json.loads(r["params"])
                m = make_model(kind, r["model"], ctx, p)
                if task in MOVE_TASKS:
                    hm, hold_raw[(r["model"], r["params"])] = _move_holdout(
                        m, X, y, split, oofs[(r["model"], r["params"])], h, acfg, _weight_fn(dates, p))
                else:
                    hm = evaluate_holdout(m, kind, X, y, split, weight_fn=_weight_fn(dates, p))
                for row in rows:
                    if (row["horizon_w"], row["task"], row["model"], row["params"]) == (h, task, r["model"], r["params"]):
                        row.update({f"holdout_{k}": v for k, v in hm.items()})
                        row["selected"] = r["model"] == best["model"] and r["params"] == best["params"]
            if log_mlflow:
                sel = next(r for r in rows if r.get("selected") and (r["horizon_w"], r["task"]) == (h, task))
                mlflow.set_tag(f"selected_{task}_{h}w", f"{best['model']} {best['params']}")
                mlflow.log_metrics({f"{task}_{h}w_{k}": float(v) for k, v in sel.items()
                                    if k.startswith("holdout_") and isinstance(v, float) and np.isfinite(v)})

            # Only a full trial replaces the production models.
            if not only_models:
                cal = None
                if task in MOVE_TASKS:
                    key = (best["model"], best["params"])
                    oof = oofs[key]
                    # Production calibrator: every out-of-sample score we have (dev folds + holdout),
                    # weighted towards the newest weeks.
                    pos = np.concatenate([oof["row"].to_numpy(), split.holdout_idx])
                    cal = advice.fit_calibrator(
                        np.concatenate([oof["p1"].to_numpy(), hold_raw[key]]),
                        np.concatenate([oof["y_true"].to_numpy(), y.iloc[split.holdout_idx].to_numpy()]),
                        advice.recency_weights_weeks(pos, len(X) - 1, acfg["calibration_halflife_weeks"]))
                _save_best(cfg, task, h, best, ctx, X, y, dates, split, feats, models_dir, reports_dir,
                           calibrator=cal)
            progress.console.print(f"[green]✓[/] {h}w {task}: selected [bold]{best['model']}[/] {best['params']}")
            progress.advance(overall)

        # Calibrated price ranges (MAPIE conformalized quantile regression), in pump pence.
        if not only_models:
            for h in tcfg["horizons"]:
                progress.update(overall, description=f"[bold]All trials[/] ({h}w price range)")
                rm = _fit_save_range(cfg, df, feats, h, models_dir)
                rows.append({"horizon_w": h, "task": "range", "model": "lightgbm_cqr",
                             "params": json.dumps(acfg["quantile_model"], sort_keys=True), "selected": True,
                             **{f"holdout_{k}": v for k, v in rm.items()}})
                if log_mlflow:
                    mlflow.log_metrics({f"range_{h}w_holdout_{k}": float(v) for k, v in rm.items()})
                progress.console.print(f"[green]✓[/] {h}w range: holdout coverage [cyan]{rm['coverage']:.0%}[/]"
                                       f" (target {acfg['interval_confidence']:.0%}),"
                                       f" median width {rm['median_width_ppl']:.1f}p")
                progress.advance(overall)

        progress.update(overall, description="[bold]All trials[/] (done)")
        board = pd.DataFrame(rows)
        board["selected"] = board.get("selected", False)
        board["selected"] = board["selected"].fillna(False).astype(bool)
        name = "leaderboard.csv" if not only_models else f"leaderboard_{'_'.join(sorted(only_models))}.csv"
        board.to_csv(reports_dir / name, index=False)
        if log_mlflow:
            mlflow.log_artifact(str(reports_dir / name))
    return board


def _move_holdout(model, X, y, split, oof: pd.DataFrame, h: int, acfg: dict, weight_fn=None):
    """Holdout scores for a big-move model. The classifier is fitted on dev; its calibration
    is re-fitted each holdout week from the dev out-of-fold scores plus holdout weeks
    whose outcome was known by then.

    Returns (metrics, raw holdout scores)."""
    _, proba, classes = holdout_predictions(model, "classification", X, y, split, weight_fn)
    raw = proba[:, list(classes).index(1)] if 1 in classes else np.zeros(len(split.holdout_idx))
    y_hold = y.iloc[split.holdout_idx].to_numpy()
    # dev_idx starts at row 0, so out-of-fold "row" values are positions in X.
    p = advice.rolling_calibrate(oof["p1"], oof["y_true"], oof["row"], raw, y_hold, split.holdout_idx, h,
                                 acfg["calibration_halflife_weeks"])
    alert_probability = acfg["alert_probability"]
    m = classification_metrics(y_hold, (p >= 0.5).astype(int), np.column_stack([1 - p, p]), np.array([0, 1]))
    m.update(advice.alert_metrics(y_hold, p, alert_probability))
    return m, raw


def _fit_save_range(cfg, df: pd.DataFrame, feats: list[str], h: int, models_dir: Path) -> dict:
    """Score the price range on the holdout (fitted on dev only), then refit and save."""
    acfg, ecfg = cfg["advice"], cfg["evaluation"]
    ycol = f"y_pumpchg_{h}w"
    data = df[df[ycol].notna()].reset_index(drop=True)
    X, y = data[feats], data[ycol]
    split = dev_holdout_split(len(data), ecfg["holdout_weeks"], h)
    conf, n_cal = acfg["interval_confidence"], acfg["conformalize_weeks"]
    # Holdout test: quantile models fitted once, on rows whose labels end before the first
    # holdout week's conformalization window; the range is then re-conformalized every week.
    t0 = split.holdout_idx[0]
    train_rows = np.arange(0, t0 - 2 * h - n_cal + 1)
    ests = advice.fit_quantile_models(X.iloc[train_rows], y.iloc[train_rows], acfg["quantile_model"], conf)
    lo, hi = advice.rolling_range(ests, X, y, split.holdout_idx, h, n_cal, conf)
    metrics = advice.range_metrics(y.iloc[split.holdout_idx], lo, hi)
    final = advice.fit_range(X, y, h, acfg["quantile_model"], conf, n_cal)
    joblib.dump({"model": final, "features": feats, "task": "range", "horizon_w": h,
                 "labels_to": data["date"].max(),
                 "confidence": acfg["interval_confidence"], "target": cfg["target"]},
                models_dir / f"range_{h}w.joblib")
    return metrics


def _save_best(cfg, task, h, best, ctx, X, y, dates, split, feats, models_dir: Path, reports_dir: Path,
               calibrator=None) -> None:
    kind = TASKS[task]
    params = json.loads(best["params"])
    hl = params.get(HALFLIFE_KEY)
    # Permutation importance on the holdout, from a model fitted on dev only.
    m_dev = fit_model(make_model(kind, best["model"], ctx, params), X.iloc[split.dev_idx], y.iloc[split.dev_idx],
                      recency_weights(dates.iloc[split.dev_idx], hl))
    scoring = {"classification": "balanced_accuracy", "regression": "neg_mean_absolute_error"}.get(
        task, "average_precision")
    try:
        pi = permutation_importance(m_dev, X.iloc[split.holdout_idx], y.iloc[split.holdout_idx],
                                    scoring=scoring, n_repeats=10, random_state=0)
        pd.DataFrame({"feature": feats, "importance_mean": pi.importances_mean,
                      "importance_std": pi.importances_std}).sort_values(
            "importance_mean", ascending=False).to_csv(reports_dir / f"importance_{task}_{h}w.csv", index=False)
    except Exception as exc:  # baselines without fitted structure can fail here
        print(f"[train] permutation importance skipped for {best['model']}: {exc!r}")

    # Production model: refit on every labelled row.
    final = fit_model(make_model(kind, best["model"], ctx, params), X, y, recency_weights(dates, hl))
    if task in MOVE_TASKS:
        final = advice.CalibratedMoveModel(final, calibrator)
    joblib.dump({"model": final, "features": feats, "task": task, "horizon_w": h,
                 "move_threshold_ppl": cfg["advice"]["move_threshold_ppl"], "labels_to": dates.max(),
                 "name": best["model"], "params": params, "target": cfg["target"]},
                models_dir / f"{task}_{h}w.joblib")
