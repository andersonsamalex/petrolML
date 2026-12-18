"""Publication lags: when each market series actually becomes available.

A value observed on date d is treated as usable from d + lag days. Training and
prediction both apply the same lags, so the model never learns from data that
would not have been published by the forecast date.
"""
from __future__ import annotations

import pandas as pd

from .config import Config


def availability_lags(cfg: Config) -> dict[str, int]:
    """Series name -> publication lag in days, from the source configuration."""
    src = cfg["sources"]
    lags: dict[str, int] = {}
    fred = src["fred"]
    for name in fred["series"].values():
        lags[name] = int(fred.get("publication_lag_days", 0))
    yahoo = src.get("yahoo", {})
    for name in yahoo.get("tickers", {}).values():
        lags[name] = int(yahoo.get("publication_lag_days", 0))
    eu = src.get("eu_oil_bulletin", {})
    for name in eu.get("series", {}).values():
        lags[name] = int(eu.get("publication_lag_days", 0))
    return lags


def apply_lags(market: pd.DataFrame, lags: dict[str, int] | None) -> pd.DataFrame:
    """Re-index every series by its availability date, then forward-fill daily."""
    if not lags:
        return market.sort_index()
    shifted = []
    for col in market.columns:
        s = market[col].dropna()
        s.index = s.index + pd.Timedelta(days=lags.get(col, 0))
        shifted.append(s.rename(col))
    out = pd.concat(shifted, axis=1).sort_index()
    return out.groupby(level=0).last()
