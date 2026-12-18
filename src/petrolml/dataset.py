"""Build, store and load the modelling dataset (features + targets)."""
from __future__ import annotations

import pandas as pd

from . import db
from .config import Config
from .features import build_features, feature_columns
from .lags import availability_lags
from .targets import build_targets


def materialise(cfg: Config) -> pd.DataFrame:
    t = cfg["target"]
    con = db.connect(cfg.path("database"))
    pump = db.read_pump_prices(con)
    market = db.read_market_wide(con)
    feats = build_features(pump, market, fuel=t["fuel"], lags=availability_lags(cfg))
    targets = build_targets(feats, t["horizons"], t["basis"], t["threshold_ppl"], t["direction_mode"],
                            move_threshold_ppl=cfg["advice"]["move_threshold_ppl"])
    db.write_table(con, "features_weekly", feats)
    db.write_table(con, "targets_weekly", targets)
    con.close()
    return feats.merge(targets, on="date")


def load(cfg: Config) -> pd.DataFrame:
    con = db.connect(cfg.path("database"))
    df = con.execute(
        "SELECT f.*, t.* EXCLUDE (date) FROM features_weekly f JOIN targets_weekly t USING (date) ORDER BY date"
    ).df()
    con.close()
    df["date"] = pd.to_datetime(df["date"])
    df["market_date"] = pd.to_datetime(df["market_date"])
    # Warm-up rows lack the rolling margin statistics.
    return df[df["margin_z_52w"].notna()].reset_index(drop=True)


__all__ = ["materialise", "load", "feature_columns"]
