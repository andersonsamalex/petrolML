"""Current outlook and fill-up advice from the saved best models."""
from __future__ import annotations

import joblib
import pandas as pd

from . import db
from .advice import predict_range, verdict
from .config import Config
from .targets import direction_label_names


def _load(cfg: Config, name: str):
    path = cfg.path("models_dir") / f"{name}.joblib"
    return joblib.load(path) if path.exists() else None


def run(cfg: Config) -> pd.DataFrame:
    """One row per horizon. Pence figures are pump pence (VAT included, duty changes excluded)."""
    con = db.connect(cfg.path("database"))
    feats = con.execute("SELECT * FROM features_weekly ORDER BY date").df()
    con.close()
    latest = feats.iloc[[-1]]
    vat_factor = 1 + float(latest["vat_pct"].iloc[0]) / 100
    labels = direction_label_names(cfg["target"]["direction_mode"])
    out = []
    for h in cfg["target"]["horizons"]:
        row = {"horizon_w": h, "as_of": pd.Timestamp(latest["date"].iloc[0]).date(),
               "market_data_to": pd.Timestamp(latest["market_date"].iloc[0]).date(),
               "current_ppl": float(latest["pump_ppl"].iloc[0])}
        if b := _load(cfg, f"classification_{h}w"):
            X = latest[b["features"]]
            proba = b["model"].predict_proba(X)[0]
            row["direction"] = labels[int(b["model"].predict(X)[0])]
            for c, p in zip(b["model"].classes_, proba):
                row[f"p_{labels[int(c)].replace(' ', '_')}"] = round(float(p), 3)
        if b := _load(cfg, f"regression_{h}w"):
            rate = float(b["model"].predict(latest[b["features"]])[0])  # pre-tax pence per week
            row["expected_change_ppl"] = round(rate * h * vat_factor, 2)
        if b := _load(cfg, f"range_{h}w"):
            # Labels for week t arrive h weeks later, so a fresh model's labels end h weeks back.
            if "labels_to" in b:
                behind = (pd.Timestamp(latest["date"].iloc[0]) - pd.Timestamp(b["labels_to"])).days // 7 - h
                row["weeks_behind"] = max(int(behind), 0)
            _, lo, hi = predict_range(b["model"], latest[b["features"]])
            row["range_low_ppl"], row["range_high_ppl"] = round(float(lo[0]), 2), round(float(hi[0]), 2)
            row["range_confidence"] = b["confidence"]
        for side in ("rise", "fall"):
            if b := _load(cfg, f"{side}_{h}w"):
                row[f"p_big_{side}"] = round(float(b["model"].predict_proba(latest[b["features"]])[0, 1]), 3)
        out.append(row)
    return pd.DataFrame(out)


def advice_text(outlook: pd.DataFrame, cfg: Config) -> tuple[str, str]:
    return verdict(outlook, cfg["advice"])
