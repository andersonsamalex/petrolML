"""Command line entry point: `uv run petrolml <command>`."""
from __future__ import annotations

import os
from typing import Optional

import typer

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from .config import load_config  # noqa: E402
from .progress import console  # noqa: E402

app = typer.Typer(help="UK petrol price trend pipeline", no_args_is_help=True)
ConfigOpt = typer.Option(None, "--config", "-c", help="Path to pipeline.yaml")


def _step(title: str) -> None:
    console.rule(f"[bold]{title}")


@app.command()
def ingest(config: Optional[str] = ConfigOpt):
    """Download DESNZ pump prices and FRED market data into DuckDB."""
    from . import ingest as mod
    _step("Ingest")
    mod.run(load_config(config))


@app.command()
def features(config: Optional[str] = ConfigOpt):
    """Build the weekly feature and target tables."""
    from . import dataset
    _step("Features")
    with console.status("Building features and targets..."):
        df = dataset.materialise(load_config(config))
    console.print(f"[green]✓[/] {len(df)} weekly rows, {df['date'].min().date()} to {df['date'].max().date()}")


@app.command()
def train(
    config: Optional[str] = ConfigOpt,
    models: Optional[str] = typer.Option(None, help="Comma-separated model names to trial (baselines always run)"),
    no_mlflow: bool = typer.Option(False, "--no-mlflow", help="Skip MLflow logging"),
):
    """Trial all configured models with walk-forward CV and save the best per horizon."""
    from . import train as mod
    _step("Train")
    if not no_mlflow:
        console.print("Live view: run [bold]uv run petrolml ui[/] in another terminal.")
    board = mod.run(load_config(config), models.split(",") if models else None, log_mlflow=not no_mlflow)
    sel = board[board["selected"]]
    for task, g in sel.groupby("task"):
        cols = ["horizon_w", "model", "params"] + [c for c in g.columns if c.startswith("holdout_")]
        g = g[cols].dropna(axis=1, how="all")
        g.columns = [c.removeprefix("holdout_") for c in g.columns]
        console.print(f"\n[bold]Selected {task} models[/] (holdout metrics):")
        console.print(g.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


@app.command()
def analyse(config: Optional[str] = ConfigOpt):
    """Write the trend analysis report to reports/analysis.md."""
    from . import analysis
    _step("Analyse")
    with console.status("Fitting pass-through models and drawing charts..."):
        path = analysis.run(load_config(config))
    console.print(f"[green]✓[/] Report written to {path}")


@app.command()
def predict(config: Optional[str] = ConfigOpt):
    """Show the outlook and fill-up advice from the saved best models."""
    import pandas as pd
    from rich.table import Table

    from . import predict as mod
    _step("Predict")
    cfg = load_config(config)
    acfg = cfg["advice"]
    out = mod.run(cfg)
    first = out.iloc[0]
    t, litres = acfg["move_threshold_ppl"], acfg["tank_litres"]
    console.print(f"Petrol at [bold]{first['current_ppl']:.1f}p[/] per litre (survey {first['as_of']}, "
                  f"market data to {first['market_data_to']}). A big move here means {t:g}p or more "
                  f"(£{t * litres / 100:.2f} on a {litres} l tank).")

    def pct(v):
        return "–" if pd.isna(v) else f"{v:.0%}"

    def pence(v):
        return "–" if pd.isna(v) else f"{v:+.1f}p"

    table = Table(show_header=True, header_style="bold")
    for col in ("Horizon", "Expected change", "Likely range", f"Chance up ≥{t:g}p", f"Chance down ≥{t:g}p",
                "Chance of any rise"):
        table.add_column(col, justify="right")
    for _, r in out.iterrows():
        h = int(r["horizon_w"])
        conf = r.get("range_confidence")
        rng = "–" if pd.isna(r.get("range_low_ppl")) else (
            f"{r['range_low_ppl']:+.1f} to {r['range_high_ppl']:+.1f}p ({conf:.0%})")
        table.add_row("next week" if h == 1 else f"{h} weeks", pence(r.get("expected_change_ppl")), rng,
                      pct(r.get("p_big_rise")), pct(r.get("p_big_fall")), pct(r.get("p_up")))
    console.print(table)
    headline, reason = mod.advice_text(out, cfg)
    colour = {"Fill up now": "red", "Wait if you can": "green"}.get(headline, "yellow")
    console.print(f"[bold {colour}]{headline}[/]: {reason}.")
    console.print("[dim]Pump pence at today's VAT; scheduled duty or VAT changes are not included.[/]")
    behind = int(out["weeks_behind"].max()) if "weeks_behind" in out and out["weeks_behind"].notna().any() else 0
    if behind >= 2:
        console.print(f"[yellow]Models are {behind} weeks behind the data. The ranges and chances adapt to "
                      f"recent volatility only when retrained: run `petrolml all` weekly.[/]")


@app.command(name="widget-data")
def widget_data(
    config: Optional[str] = ConfigOpt,
    out: str = typer.Option("forecast/data.json", help="Where to write the widget's data file"),
):
    """Write the outlook as JSON for the Android home screen widget."""
    from pathlib import Path

    from . import widget_data as mod
    _step("Widget data")
    path = mod.export(load_config(config), Path(out))
    console.print(f"[green]✓[/] Widget data written to {path}")


@app.command()
def ui(
    config: Optional[str] = ConfigOpt,
    port: int = typer.Option(5000, help="Port for the MLflow web UI"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Don't open a browser tab"),
):
    """Open the MLflow web UI to watch training runs live and compare models."""
    import subprocess
    import sys
    import threading
    import webbrowser

    cfg = load_config(config)
    url = f"http://127.0.0.1:{port}"
    console.print(f"MLflow UI at [bold]{url}[/] (experiment '{cfg['mlflow_experiment']}'). Ctrl+C to stop.")
    if not no_browser:
        threading.Timer(4.0, lambda: webbrowser.open(url)).start()
    subprocess.run([sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", cfg.mlflow_uri,
                    "--host", "127.0.0.1", "--port", str(port)])


@app.command(name="all")
def run_all(config: Optional[str] = ConfigOpt):
    """Run ingest, features, train, analyse, predict and widget-data in order."""
    ingest(config)
    features(config)
    train(config, None, False)
    analyse(config)
    predict(config)
    widget_data(config, "forecast/data.json")


if __name__ == "__main__":
    app()
