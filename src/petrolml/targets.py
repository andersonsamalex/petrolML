"""Direction, rate-of-change and big-move labels for each forecast horizon."""
from __future__ import annotations

import numpy as np
import pandas as pd

TERNARY_LABELS = {0: "down", 1: "flat", 2: "up"}
BINARY_LABELS = {0: "not up", 1: "up"}


def pump_equivalent_change(features: pd.DataFrame, h: int, basis: str = "pretax") -> pd.Series:
    """Change over ``h`` weeks in pence per litre at the pump.

    With the pre-tax basis this is the pre-tax change with today's VAT added back, so
    scheduled duty or VAT changes (policy, not market) are left out.
    """
    if basis == "pretax":
        return (features["pretax_ppl"].shift(-h) - features["pretax_ppl"]) * (1 + features["vat_pct"] / 100)
    return features["pump_ppl"].shift(-h) - features["pump_ppl"]


def build_targets(
    features: pd.DataFrame,
    horizons: list[int],
    basis: str = "pretax",
    threshold: float = 0.2,
    direction_mode: str = "binary",
    move_threshold_ppl: float = 2.0,
) -> pd.DataFrame:
    """Labels for weeks ahead. Rows with no future observation get NaN.

    ``y_rise``/``y_fall`` flag a pump-price move of at least ``move_threshold_ppl`` pence.
    """
    price = features["pretax_ppl"] if basis == "pretax" else features["pump_ppl"]
    out = pd.DataFrame({"date": features["date"]})
    for h in horizons:
        delta = price.shift(-h) - price
        out[f"y_delta_{h}w"] = delta
        out[f"y_rate_{h}w"] = delta / h  # pence per litre per week
        out[f"y_pct_{h}w"] = delta / price * 100
        if direction_mode == "ternary":
            d = np.select([delta < -threshold, delta > threshold], [0, 2], default=1).astype(float)
        else:
            d = (delta > threshold).astype(float)
        out[f"y_dir_{h}w"] = np.where(delta.isna(), np.nan, d)
        pump_chg = pump_equivalent_change(features, h, basis)
        out[f"y_pumpchg_{h}w"] = pump_chg
        missing = pump_chg.isna()
        out[f"y_rise_{h}w"] = np.where(missing, np.nan, (pump_chg >= move_threshold_ppl).astype(float))
        out[f"y_fall_{h}w"] = np.where(missing, np.nan, (pump_chg <= -move_threshold_ppl).astype(float))
    return out


def direction_label_names(direction_mode: str) -> dict[int, str]:
    return TERNARY_LABELS if direction_mode == "ternary" else BINARY_LABELS
