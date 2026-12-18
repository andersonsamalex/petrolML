"""Weekly feature matrix.

One row per DESNZ survey Monday ``t``. Market data is as-of joined to the
last trading day strictly before ``t`` so no same-day or future information
reaches the features. Pump-price features use the price observed at ``t``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .lags import apply_lags

LITRES_PER_US_GALLON = 3.785411784
GALLONS_PER_BARREL = 42.0

# Market series for each fuel
WHOLESALE_SERIES = {"ulsp": "gasoline_nyh_usd_gal", "ulsd": "heatingoil_nyh_usd_gal"}  # spot, $/gal
FUTURES_SERIES = {"ulsp": "rbob_fut_usd_gal", "ulsd": "heatingoil_fut_usd_gal"}       # $/gal
EU_SERIES = {"ulsp": "eu_pretax_petrol_eur_kl", "ulsd": "eu_pretax_diesel_eur_kl"}     # EUR/1000 l
OTHER_FUEL = {"ulsp": "ulsd", "ulsd": "ulsp"}


def usd_per_gal_to_ppl(usd_per_gal: pd.Series | float, gbpusd: pd.Series | float):
    """US dollars per US gallon -> UK pence per litre."""
    return usd_per_gal / LITRES_PER_US_GALLON / gbpusd * 100.0


def pretax_price(pump_ppl, duty_ppl, vat_pct):
    """Strip VAT then duty from a pump price (all in pence per litre)."""
    return pump_ppl / (1.0 + vat_pct / 100.0) - duty_ppl


def _coalesce(m: pd.DataFrame, preferred: str, fallback: str) -> pd.Series:
    if preferred in m:
        return m[preferred].combine_first(m[fallback]) if fallback in m else m[preferred]
    return m[fallback]


def daily_market_derived(market: pd.DataFrame, fuel: str, lags: dict[str, int] | None = None) -> pd.DataFrame:
    """Add GBP-denominated and spread series to the daily market frame.

    The index is the date each value became *available* (observation date plus
    publication lag), so an as-of join on it never uses unpublished data.
    """
    m = apply_lags(market, lags).ffill()
    # Same-day Yahoo FX where it exists, otherwise the (lagged) FRED rate.
    m["gbpusd"] = _coalesce(m, "gbpusd_live", "gbpusd")
    if "eurusd" in m or "eurusd_live" in m:
        m["eurusd"] = _coalesce(m, "eurusd_live", "eurusd")
    other = OTHER_FUEL[fuel]
    out = pd.DataFrame(index=m.index)
    out["brent_usd_bbl"] = m["brent_usd_bbl"]
    out["gbpusd"] = m["gbpusd"]
    out["brent_gbp_bbl"] = m["brent_usd_bbl"] / m["gbpusd"]
    wsl = m[WHOLESALE_SERIES[fuel]]
    out["wholesale_ppl"] = usd_per_gal_to_ppl(wsl, m["gbpusd"])
    out["other_wholesale_ppl"] = usd_per_gal_to_ppl(m[WHOLESALE_SERIES[other]], m["gbpusd"])
    out["crack_usd_bbl"] = wsl * GALLONS_PER_BARREL - m["brent_usd_bbl"]
    # Optional Yahoo futures: available same day, unlike FRED spot.
    if "brent_fut_usd_bbl" in m:
        out["brent_fut_gbp_bbl"] = m["brent_fut_usd_bbl"] / m["gbpusd"]
    if FUTURES_SERIES[fuel] in m:
        out["prod_fut_ppl"] = usd_per_gal_to_ppl(m[FUTURES_SERIES[fuel]], m["gbpusd"])
    # Optional EU Weekly Oil Bulletin: European pre-tax pump prices, EUR per 1,000 l.
    if "eurusd" in m:
        eur_to_ppl = m["eurusd"] / m["gbpusd"] / 10.0  # EUR/1000 l -> p/l
        for col, name in ((EU_SERIES[fuel], "eu_pretax_ppl"), ("nl_pretax_petrol_eur_kl", "nl_pretax_ppl")):
            if col in m:
                out[name] = m[col] * eur_to_ppl
    out = out.dropna(subset=["brent_usd_bbl", "gbpusd", "wholesale_ppl"])
    out.index.name = "market_date"
    return out


def _streak(changes: pd.Series) -> pd.Series:
    """Signed count of consecutive weeks moving in the same direction."""
    sign = np.sign(changes.fillna(0.0))
    streak = np.zeros(len(sign))
    for i, s in enumerate(sign.to_numpy()):
        if i and s != 0 and s == np.sign(streak[i - 1]):
            streak[i] = streak[i - 1] + s
        else:
            streak[i] = s
    return pd.Series(streak, index=changes.index)


def _rolling_z(s: pd.Series, window: int, min_periods: int) -> pd.Series:
    roll = s.rolling(window, min_periods=min_periods)
    return (s - roll.mean()) / roll.std()


def _since_turning_point(wholesale: pd.Series, pretax: pd.Series) -> pd.DataFrame:
    """Weeks since the 2-week wholesale trend last changed sign, the wholesale and
    pre-tax pump moves since then, and how much of the wholesale move hasn't yet
    reached the pump. Uses only rows up to and including the current week."""
    trend = np.sign(wholesale.diff(2)).replace(0, np.nan).ffill()
    regime = (trend != trend.shift()).cumsum()
    g = pd.DataFrame({"regime": regime, "wsl": wholesale, "pretax": pretax}).groupby("regime")
    wsl_move = wholesale - g["wsl"].transform("first")
    pump_move = pretax - g["pretax"].transform("first")
    return pd.DataFrame({
        "wsl_trend_sign": trend,
        "weeks_since_turn": g.cumcount().astype(float),
        "wsl_move_since_turn": wsl_move,
        "pump_move_since_turn": pump_move,
        "unpassed_ppl": wsl_move - pump_move,
    })


def build_features(pump: pd.DataFrame, market: pd.DataFrame, fuel: str = "ulsp",
                   lags: dict[str, int] | None = None) -> pd.DataFrame:
    daily = daily_market_derived(market, fuel, lags).reset_index()
    weekly = pump.sort_values("date").reset_index(drop=True)
    df = pd.merge_asof(
        weekly, daily, left_on="date", right_on="market_date",
        direction="backward", allow_exact_matches=False,
    )
    df = df.dropna(subset=["market_date"]).reset_index(drop=True)

    pump_col, duty_col, vat_col = f"{fuel}_ppl", f"{fuel}_duty", f"{fuel}_vat"
    f = pd.DataFrame({"date": df["date"], "market_date": df["market_date"]})
    f["pump_ppl"] = df[pump_col]
    f["duty_ppl"] = df[duty_col]
    f["vat_pct"] = df[vat_col]
    f["pretax_ppl"] = pretax_price(df[pump_col], df[duty_col], df[vat_col])
    f["wholesale_ppl"] = df["wholesale_ppl"]
    f["theoretical_pump_ppl"] = (df["wholesale_ppl"] + df[duty_col]) * (1 + df[vat_col] / 100)

    # Market levels and momentum
    f["brent_gbp_bbl"] = df["brent_gbp_bbl"]
    f["crack_usd_bbl"] = df["crack_usd_bbl"]
    for k in (1, 2, 4, 8, 13):
        f[f"brent_gbp_ret_{k}w"] = df["brent_gbp_bbl"].pct_change(k) * 100
        f[f"wholesale_chg_{k}w"] = df["wholesale_ppl"].diff(k)
    for k in (1, 4):
        f[f"crack_chg_{k}w"] = df["crack_usd_bbl"].diff(k)
        f[f"gbpusd_ret_{k}w"] = df["gbpusd"].pct_change(k) * 100
    # Asymmetric wholesale moves: rises and falls summed separately over k weeks
    wsl_d = df["wholesale_ppl"].diff()
    for k in (2, 4, 8):
        f[f"wsl_up_{k}w"] = wsl_d.clip(lower=0).rolling(k).sum()
        f[f"wsl_dn_{k}w"] = wsl_d.clip(upper=0).rolling(k).sum()

    # Futures momentum (NaN before the series starts; models impute or handle NaN natively).
    for k in (1, 2, 4):
        if "brent_fut_gbp_bbl" in df:
            f[f"brent_fut_ret_{k}w"] = df["brent_fut_gbp_bbl"].pct_change(k, fill_method=None) * 100
        if "prod_fut_ppl" in df:
            f[f"prod_fut_chg_{k}w"] = df["prod_fut_ppl"].diff(k)
    if "prod_fut_ppl" in df:
        f["prod_fut_vs_spot_ppl"] = df["prod_fut_ppl"] - df["wholesale_ppl"]
    logret = np.log(df["brent_gbp_bbl"]).diff()
    f["brent_vol_8w"] = logret.rolling(8).std() * 100
    f["brent_vol_26w"] = logret.rolling(26).std() * 100

    # Retail margin: how far the pre-tax pump price sits above wholesale cost
    f["margin_ppl"] = f["pretax_ppl"] - f["wholesale_ppl"]
    f["margin_z_52w"] = _rolling_z(f["margin_ppl"], 52, 26)
    # Against a 3-year baseline, so a lasting shift in margins (e.g. since 2022) isn't read as an anomaly
    f["margin_vs_156w"] = f["margin_ppl"] - f["margin_ppl"].rolling(156, min_periods=52).mean()
    f["margin_z_156w"] = _rolling_z(f["margin_ppl"], 156, 52)
    f["margin_chg_1w"] = f["margin_ppl"].diff(1)
    f["margin_chg_4w"] = f["margin_ppl"].diff(4)
    f["pump_gap_ppl"] = f["pump_ppl"] - f["theoretical_pump_ppl"]
    if "prod_fut_ppl" in df:  # same-day margin against futures
        f["margin_fut_ppl"] = f["pretax_ppl"] - df["prod_fut_ppl"]
        f["margin_fut_z_52w"] = _rolling_z(f["margin_fut_ppl"], 52, 26)

    # Pump momentum (pre-tax, so duty changes don't look like market moves)
    for k in (1, 2, 4):
        f[f"pretax_chg_{k}w"] = f["pretax_ppl"].diff(k)
    f["pretax_streak"] = _streak(f["pretax_ppl"].diff())

    # Pass-through since the last wholesale turning point
    turn = _since_turning_point(df["wholesale_ppl"], f["pretax_ppl"])
    f = pd.concat([f, turn], axis=1)

    # The other fuel: retailers often move petrol and diesel together
    other = OTHER_FUEL[fuel]
    other_pretax = pretax_price(df[f"{other}_ppl"], df[f"{other}_duty"], df[f"{other}_vat"])
    f["other_pretax_chg_1w"] = other_pretax.diff(1)
    f["other_pretax_chg_4w"] = other_pretax.diff(4)
    other_margin = other_pretax - df["other_wholesale_ppl"]
    f["other_margin_z_52w"] = _rolling_z(other_margin, 52, 26)
    f["fuel_spread_ppl"] = f["pretax_ppl"] - other_pretax
    f["fuel_spread_chg_4w"] = f["fuel_spread_ppl"].diff(4)

    # Europe: UK pre-tax price against the euro-area pre-tax price
    if "eu_pretax_ppl" in df:
        eu = df["eu_pretax_ppl"]
        f["eu_pretax_chg_1w"] = eu.diff(1)
        f["eu_pretax_chg_4w"] = eu.diff(4)
        f["uk_vs_eu_ppl"] = f["pretax_ppl"] - eu
        f["uk_vs_eu_z_52w"] = _rolling_z(f["uk_vs_eu_ppl"], 52, 26)
        f["uk_vs_eu_chg_4w"] = f["uk_vs_eu_ppl"].diff(4)
    if "nl_pretax_ppl" in df:
        f["nl_pretax_chg_1w"] = df["nl_pretax_ppl"].diff(1)

    # Tax events and seasonality
    f["duty_changed_1w"] = (f["duty_ppl"].diff() != 0).astype(int)
    f["vat_changed_1w"] = (f["vat_pct"].diff() != 0).astype(int)
    f["duty_chg_4w"] = f["duty_ppl"].diff(4)
    month = f["date"].dt.month
    f["month_sin"] = np.sin(2 * np.pi * month / 12)
    f["month_cos"] = np.cos(2 * np.pi * month / 12)
    return f


# Columns that are identifiers or raw levels kept for analysis, not model inputs.
NON_FEATURE_COLUMNS = {"date", "market_date", "pump_ppl", "duty_ppl", "vat_pct", "pretax_ppl", "theoretical_pump_ppl"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURE_COLUMNS and not c.startswith("y_")]
