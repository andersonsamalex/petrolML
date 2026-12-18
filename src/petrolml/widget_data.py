"""Export the current outlook as a small JSON file for the Android home screen widget."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import db
from .config import Config
from .predict import advice_text, run

VERDICTS = {"Fill up now": "fill", "Wait if you can": "wait", "No real difference": "same"}


def _num(v, digits=1):
    return None if v is None or pd.isna(v) else round(float(v), digits)


def build(cfg: Config, history_weeks: int = 26) -> dict:
    out = run(cfg)
    headline, reason = advice_text(out, cfg)
    acfg = cfg["advice"]
    con = db.connect(cfg.path("database"))
    hist = con.execute("SELECT date, pump_ppl FROM features_weekly ORDER BY date DESC LIMIT ?",
                       [history_weeks]).df().iloc[::-1]
    con.close()
    horizons = []
    for _, r in out.iterrows():
        horizons.append({
            "weeks": int(r["horizon_w"]),
            "change": _num(r.get("expected_change_ppl")),
            "low": _num(r.get("range_low_ppl")),
            "high": _num(r.get("range_high_ppl")),
            "rise": None if pd.isna(r.get("p_big_rise")) else round(float(r["p_big_rise"]) * 100),
            "fall": None if pd.isna(r.get("p_big_fall")) else round(float(r["p_big_fall"]) * 100),
        })
    # The horizon the verdict rests on: the biggest relevant chance among the decision horizons.
    dec = [h for h in horizons if h["weeks"] in acfg["decision_horizons"]]
    side = {"fill": "rise", "wait": "fall"}.get(VERDICTS.get(headline, "same"))
    key = max(dec, key=lambda h: h[side] or 0)["weeks"] if side and dec else None
    first = out.iloc[0]
    return {
        "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "survey": str(first["as_of"]),
        "price": _num(first["current_ppl"]),
        "verdict": VERDICTS.get(headline, "none"),
        "reason": reason,
        "key": key,
        "threshold": acfg["move_threshold_ppl"],
        "horizons": horizons,
        "history": [_num(v) for v in hist["pump_ppl"]],
    }


def export(cfg: Config, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build(cfg), separators=(",", ":")), encoding="utf-8")
    return path
