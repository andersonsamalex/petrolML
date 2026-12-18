"""Pull every configured source into DuckDB."""
from __future__ import annotations

from .config import Config
from . import db
from .progress import console
from .sources import desnz, eu_bulletin, fred, yahoo


def run(cfg: Config) -> dict[str, int]:
    con = db.connect(cfg.path("database"))
    results: dict[str, int] = {}
    src = cfg["sources"]

    jobs = [
        ("desnz", lambda: db.upsert_pump_prices(con, desnz.fetch(src["desnz"]["content_api"]))),
        ("fred", lambda: db.upsert_market_series(con, fred.fetch(src["fred"]["series"], src["fred"]["start"]), "fred")),
    ]
    eu = src.get("eu_oil_bulletin", {})
    if eu.get("enabled"):
        jobs.append(
            ("eu_oil_bulletin", lambda: db.upsert_market_series(con, eu_bulletin.fetch(eu["page"], eu["series"]), "eu_wob"))
        )
    if src.get("yahoo", {}).get("enabled"):
        jobs.append(
            ("yahoo", lambda: db.upsert_market_series(con, yahoo.fetch(src["yahoo"]["tickers"], src["fred"]["start"]), "yahoo"))
        )

    for name, job in jobs:
        try:
            with console.status(f"Downloading [bold]{name}[/]..."):
                n = job()
            db.log_ingest(con, name, n, "ok")
            results[name] = n
            console.print(f"[green]✓[/] {name}: {n} rows upserted")
        except Exception as exc:  # record and continue with other sources
            db.log_ingest(con, name, 0, "error", repr(exc))
            results[name] = -1
            console.print(f"[red]✗[/] {name} failed: {exc!r}")
    con.close()
    return results
