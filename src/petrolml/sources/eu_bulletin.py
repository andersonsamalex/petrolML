"""European pre-tax fuel prices from the EU Weekly Oil Bulletin (European Commission).

No free source publishes UK or Northwest European wholesale gasoline prices. The
bulletin's "prices without taxes" are pump prices with duty and VAT stripped,
reported weekly per EU country since 2005. Their week-to-week moves track
European wholesale markets, which UK forecourts price from, and give a
European comparison for the UK pre-tax price.

Prices are in EUR per 1,000 litres, dated Mondays, published on Thursdays.
"""
from __future__ import annotations

import io
import re
from datetime import datetime
from urllib.parse import urljoin

import pandas as pd
import requests

HISTORY_LINK = re.compile(r'href="([^"]*Prices_History[^"]*\.xlsx)"', re.IGNORECASE)
SHEET = "Prices wo taxes"


def discover_history_url(page_url: str, session: requests.Session | None = None) -> str:
    s = session or requests.Session()
    r = s.get(page_url, timeout=60)
    r.raise_for_status()
    m = HISTORY_LINK.search(r.text)
    if not m:
        raise RuntimeError(f"No price history workbook link found at {page_url}")
    return urljoin(page_url, m.group(1).replace("&amp;", "&"))


def parse_history(content: bytes, columns: dict[str, str]) -> pd.DataFrame:
    """Return long frame (series_id, date, value) for the requested sheet columns.

    ``columns`` maps workbook column names (e.g. ``EUR_price_wo_tax_euro95``) to
    pipeline series names.
    """
    raw = pd.read_excel(io.BytesIO(content), sheet_name=SHEET, header=0)
    missing = [c for c in columns if c not in raw.columns]
    if missing:
        raise ValueError(f"Columns not found in '{SHEET}': {missing}")
    first = raw.iloc[:, 0]  # first rows hold labels and units, not dates
    dates = pd.to_datetime(first.where(first.map(lambda v: isinstance(v, (pd.Timestamp, datetime)))))
    frames = []
    for col, name in columns.items():
        frames.append(pd.DataFrame({"series_id": name, "date": dates,
                                    "value": pd.to_numeric(raw[col], errors="coerce")}))
    out = pd.concat(frames, ignore_index=True).dropna()
    return out.drop_duplicates(["series_id", "date"], keep="first")


def fetch(page_url: str, columns: dict[str, str]) -> pd.DataFrame:
    s = requests.Session()
    url = discover_history_url(page_url, s)
    r = s.get(url, timeout=120)
    r.raise_for_status()
    return parse_history(r.content, columns)
