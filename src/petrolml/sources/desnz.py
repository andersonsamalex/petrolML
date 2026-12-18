"""UK weekly road fuel prices from DESNZ (gov.uk).

The CSV asset URLs change every week, so they are discovered through the
gov.uk Content API for the publication page.
"""
from __future__ import annotations

import io

import pandas as pd
import requests

COLUMN_KEYWORDS = {
    "ulsp_ppl": ("ulsp", "pump price"),
    "ulsd_ppl": ("ulsd", "pump price"),
    "ulsp_duty": ("ulsp", "duty"),
    "ulsd_duty": ("ulsd", "duty"),
    "ulsp_vat": ("ulsp", "vat"),
    "ulsd_vat": ("ulsd", "vat"),
}


def discover_csv_urls(content_api_url: str, session: requests.Session | None = None) -> list[str]:
    s = session or requests.Session()
    resp = s.get(content_api_url, timeout=30)
    resp.raise_for_status()
    attachments = resp.json().get("details", {}).get("attachments", [])
    urls = [
        a["url"]
        for a in attachments
        if a.get("content_type") == "text/csv" or a.get("url", "").lower().endswith(".csv")
    ]
    if not urls:
        raise RuntimeError(f"No CSV attachments found at {content_api_url}")
    return urls


def parse_csv(text: str) -> pd.DataFrame:
    raw = pd.read_csv(io.StringIO(text))
    raw.columns = [c.strip() for c in raw.columns]
    out = pd.DataFrame()
    date_col = next(c for c in raw.columns if c.lower().startswith("date"))
    out["date"] = pd.to_datetime(raw[date_col], format="%d/%m/%Y")
    lowered = {c: c.lower() for c in raw.columns}
    for name, (fuel, kind) in COLUMN_KEYWORDS.items():
        match = [c for c, lc in lowered.items() if lc.startswith(fuel) and kind in lc]
        if len(match) != 1:
            raise ValueError(f"Could not uniquely identify column for {name}: {match}")
        out[name] = pd.to_numeric(raw[match[0]], errors="coerce")
    return out.dropna(subset=["ulsp_ppl", "ulsd_ppl"])


def fetch(content_api_url: str) -> pd.DataFrame:
    s = requests.Session()
    frames = []
    for url in discover_csv_urls(content_api_url, s):
        r = s.get(url, timeout=60)
        r.raise_for_status()
        frames.append(parse_csv(r.content.decode("utf-8-sig")))
    df = pd.concat(frames).drop_duplicates("date", keep="last").sort_values("date")
    return df.reset_index(drop=True)
