"""Daily market series from FRED (St. Louis Fed). No API key needed for fredgraph.csv."""
from __future__ import annotations

import io

import pandas as pd
import requests

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def fetch_series(series_id: str, start: str, session: requests.Session | None = None) -> pd.DataFrame:
    s = session or requests.Session()
    r = s.get(FRED_CSV, params={"id": series_id, "cosd": start}, timeout=60)
    r.raise_for_status()
    raw = pd.read_csv(io.StringIO(r.text))
    date_col, value_col = raw.columns[0], raw.columns[1]
    return pd.DataFrame(
        {
            "date": pd.to_datetime(raw[date_col]),
            "value": pd.to_numeric(raw[value_col], errors="coerce"),  # FRED uses "." for gaps
        }
    ).dropna()


def fetch(series_map: dict[str, str], start: str) -> pd.DataFrame:
    """Return long frame (series_id, date, value) using the pipeline's short names."""
    s = requests.Session()
    frames = []
    for fred_id, name in series_map.items():
        df = fetch_series(fred_id, start, s)
        df["series_id"] = name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
