"""Trend analysis report: pass-through, lags and rockets-and-feathers asymmetry."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import db
from .config import Config
from .features import build_features

MAX_LAG = 8


def _lagged(x: pd.Series, prefix: str, max_lag: int = MAX_LAG) -> pd.DataFrame:
    return pd.concat({f"{prefix}_l{k}": x.shift(k) for k in range(max_lag + 1)}, axis=1)


def cross_correlation(pump_chg: pd.Series, wsl_chg: pd.Series, max_lag: int = MAX_LAG) -> pd.DataFrame:
    """Correlation of this week's pump change with the wholesale change k weeks earlier."""
    return pd.DataFrame({"lag_weeks": range(max_lag + 1),
                         "correlation": [pump_chg.corr(wsl_chg.shift(k)) for k in range(max_lag + 1)]})


def pass_through(pump_chg: pd.Series, wsl_chg: pd.Series, max_lag: int = MAX_LAG):
    """Distributed-lag OLS (HAC errors): pump change on lagged wholesale changes."""
    X = _lagged(wsl_chg, "wsl", max_lag)
    data = pd.concat([pump_chg.rename("y"), X], axis=1).dropna()
    res = sm.OLS(data["y"], sm.add_constant(data[X.columns])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    coefs = res.params[X.columns].to_numpy()
    table = pd.DataFrame({"lag_weeks": range(max_lag + 1), "coef": coefs, "cumulative": np.cumsum(coefs)})
    return res, table


def asymmetry(pump_chg: pd.Series, wsl_chg: pd.Series, max_lag: int = MAX_LAG):
    """Separate pass-through of wholesale rises and falls; Wald test that totals are equal."""
    up = _lagged(wsl_chg.clip(lower=0), "up", max_lag)
    dn = _lagged(wsl_chg.clip(upper=0), "dn", max_lag)
    data = pd.concat([pump_chg.rename("y"), up, dn], axis=1).dropna()
    res = sm.OLS(data["y"], sm.add_constant(data[list(up.columns) + list(dn.columns)])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 4})
    r = np.zeros(len(res.params))
    names = list(res.params.index)
    for c in up.columns:
        r[names.index(c)] = 1
    for c in dn.columns:
        r[names.index(c)] = -1
    wald = res.wald_test(r.reshape(1, -1), scalar=True)
    cum = pd.DataFrame({
        "lag_weeks": range(max_lag + 1),
        "cum_rise": np.cumsum(res.params[up.columns].to_numpy()),
        "cum_fall": np.cumsum(res.params[dn.columns].to_numpy()),
    })
    return res, cum, float(wald.pvalue)


def _plot_prices(f: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax[0].plot(f["date"], f["pump_ppl"], label="Pump price (actual)")
    ax[0].plot(f["date"], f["theoretical_pump_ppl"], label="Wholesale + duty + VAT", alpha=0.8)
    ax[0].set_ylabel("pence / litre")
    ax[0].legend()
    ax[0].set_title("UK petrol: pump price vs wholesale-implied price")
    ax[1].plot(f["date"], f["margin_ppl"], color="tab:green")
    ax[1].set_ylabel("pre-tax margin (p/l)")
    ax[1].set_title("Retail margin over wholesale proxy")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_passthrough(pt: pd.DataFrame, asym: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(pt["lag_weeks"], pt["cumulative"], marker="o", label="All moves")
    ax.plot(asym["lag_weeks"], asym["cum_rise"], marker="^", label="Wholesale rises")
    ax.plot(asym["lag_weeks"], asym["cum_fall"], marker="v", label="Wholesale falls")
    ax.axhline(1.0, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("weeks after wholesale move")
    ax.set_ylabel("cumulative pass-through (p per p)")
    ax.set_title("Pass-through of wholesale changes to pre-tax pump price")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(cfg: Config) -> Path:
    out_dir = cfg.path("reports_dir")
    out_dir.mkdir(exist_ok=True)
    # The economic analysis uses observation dates, not publication dates: rebuild the
    # weekly table without publication lags (the model's feature table applies them).
    con = db.connect(cfg.path("database"))
    pump, market = db.read_pump_prices(con), db.read_market_wide(con)
    con.close()
    f = build_features(pump, market, fuel=cfg["target"]["fuel"], lags=None)

    pump_chg = f["pretax_ppl"].diff()
    wsl_chg = f["wholesale_ppl"].diff()
    ccf = cross_correlation(pump_chg, wsl_chg)
    pt_res, pt = pass_through(pump_chg, wsl_chg)
    _, asym, p_asym = asymmetry(pump_chg, wsl_chg)
    _plot_prices(f, out_dir / "prices_and_margin.png")
    _plot_passthrough(pt, asym, out_dir / "pass_through.png")

    rise_total, fall_total = asym["cum_rise"].iloc[-1], asym["cum_fall"].iloc[-1]
    weeks_to_half = int((pt["cumulative"] >= 0.5 * pt["cumulative"].iloc[-1]).idxmax())
    peak_lag = int(ccf.loc[ccf["correlation"].idxmax(), "lag_weeks"])
    up_share = (pump_chg > cfg["target"]["threshold_ppl"]).mean()

    lines = [
        f"# UK {cfg['target']['fuel'].upper()} trend analysis",
        "",
        f"Data: {f['date'].min().date()} to {f['date'].max().date()} ({len(f)} weeks). "
        "Pump prices: DESNZ weekly survey. Wholesale proxy: NY Harbor spot (FRED), converted to p/litre at "
        "the GBP/USD rate. Changes use the pre-tax price, so duty and VAT changes are excluded.",
        "",
        "## Headline findings",
        f"- Wholesale moves correlate most strongly with pump moves **{peak_lag} week(s)** later.",
        f"- Cumulative pass-through after {MAX_LAG} weeks: **{pt['cumulative'].iloc[-1]:.2f}p** per 1p of "
        f"wholesale change. Half of it arrives within **{weeks_to_half} week(s)**.",
        f"- Rockets and feathers: rises pass through **{rise_total:.2f}**, falls **{fall_total:.2f}** "
        f"(Wald test of equal totals, p = {p_asym:.3f}; "
        f"{'significant' if p_asym < 0.05 else 'not significant'} at 5%).",
        f"- Share of weeks with a pre-tax rise above {cfg['target']['threshold_ppl']}p: {up_share:.0%}.",
        f"- Mean pre-tax margin over the wholesale proxy: {f['margin_ppl'].mean():.1f}p "
        f"(last 52 weeks: {f['margin_ppl'].tail(52).mean():.1f}p).",
        "",
        "![prices](prices_and_margin.png)",
        "",
        "![pass-through](pass_through.png)",
        "",
        "## Cross-correlation (pump change vs lagged wholesale change)",
        ccf.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Distributed-lag pass-through",
        pt.to_markdown(index=False, floatfmt=".3f"),
        f"\nR² = {pt_res.rsquared:.3f}, HAC standard errors.",
        "",
        "## Asymmetric pass-through",
        asym.to_markdown(index=False, floatfmt=".3f"),
    ]

    board_path = out_dir / "leaderboard.csv"
    if board_path.exists():
        board = pd.read_csv(board_path)
        lines += ["", "## Model leaderboard (walk-forward CV and holdout)"]
        for (task, h), g in board.groupby(["task", "horizon_w"]):
            metric, asc = {"classification": ("cv_balanced_accuracy", False), "regression": ("cv_mae", True),
                           "range": ("holdout_coverage", False)}.get(task, ("cv_average_precision", False))
            g = g.sort_values(metric, ascending=asc)
            cols = [c for c in g.columns if c.startswith(("cv_", "holdout_")) and g[c].notna().any()]
            lines += ["", f"### {task}, {h}-week horizon",
                      g[["model", "params"] + cols].to_markdown(index=False, floatfmt=".3f")]
        for imp in sorted(out_dir.glob("importance_*.csv")):
            top = pd.read_csv(imp).head(10)
            lines += ["", f"### Top features: {imp.stem.replace('importance_', '')} (permutation, holdout)",
                      top.to_markdown(index=False, floatfmt=".4f")]

    report = out_dir / "analysis.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report
