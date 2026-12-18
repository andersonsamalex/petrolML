"""Optional futures prices from Yahoo Finance (install with `uv sync --extra yahoo`)."""
from __future__ import annotations

import pandas as pd


def fetch(tickers: dict[str, str], start: str) -> pd.DataFrame:
    import yfinance as yf  # optional dependency

    frames = []
    for ticker, name in tickers.items():
        hist = yf.Ticker(ticker).history(start=start, auto_adjust=False)
        if hist.empty:
            continue
        frames.append(
            pd.DataFrame(
                {
                    "series_id": name,
                    "date": pd.to_datetime(hist.index).tz_localize(None).normalize(),
                    "value": hist["Close"].to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["series_id", "date", "value"])
