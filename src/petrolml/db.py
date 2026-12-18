"""DuckDB storage: schema and idempotent upserts."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_pump_prices (
    date DATE PRIMARY KEY,
    ulsp_ppl DOUBLE,
    ulsd_ppl DOUBLE,
    ulsp_duty DOUBLE,
    ulsd_duty DOUBLE,
    ulsp_vat DOUBLE,
    ulsd_vat DOUBLE,
    fetched_at TIMESTAMP
);
CREATE TABLE IF NOT EXISTS raw_market_series (
    series_id VARCHAR,
    date DATE,
    value DOUBLE,
    source VARCHAR,
    fetched_at TIMESTAMP,
    PRIMARY KEY (series_id, date)
);
CREATE TABLE IF NOT EXISTS ingest_log (
    run_at TIMESTAMP,
    source VARCHAR,
    rows_upserted INTEGER,
    status VARCHAR,
    message VARCHAR
);
"""


def connect(db_path: str | Path) -> duckdb.DuckDBPyConnection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute(SCHEMA)
    return con


def upsert_pump_prices(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> int:
    cols = ["date", "ulsp_ppl", "ulsd_ppl", "ulsp_duty", "ulsd_duty", "ulsp_vat", "ulsd_vat"]
    frame = df[cols].copy()
    frame["fetched_at"] = pd.Timestamp.now()
    con.register("incoming", frame)
    con.execute("INSERT OR REPLACE INTO raw_pump_prices SELECT * FROM incoming")
    con.unregister("incoming")
    return len(frame)


def upsert_market_series(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, source: str) -> int:
    """df columns: series_id, date, value."""
    frame = df[["series_id", "date", "value"]].dropna().copy()
    frame["source"] = source
    frame["fetched_at"] = pd.Timestamp.now()
    con.register("incoming", frame)
    con.execute("INSERT OR REPLACE INTO raw_market_series SELECT * FROM incoming")
    con.unregister("incoming")
    return len(frame)


def log_ingest(con: duckdb.DuckDBPyConnection, source: str, rows: int, status: str, message: str = "") -> None:
    con.execute(
        "INSERT INTO ingest_log VALUES (now(), ?, ?, ?, ?)", [source, rows, status, message]
    )


def write_table(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame) -> None:
    con.register("frame", df)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM frame")
    con.unregister("frame")


def read_pump_prices(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute("SELECT * EXCLUDE (fetched_at) FROM raw_pump_prices ORDER BY date").df()
    df["date"] = pd.to_datetime(df["date"])
    return df


def read_market_wide(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Daily market data, one column per series, indexed by date."""
    long = con.execute("SELECT series_id, date, value FROM raw_market_series").df()
    long["date"] = pd.to_datetime(long["date"])
    return long.pivot(index="date", columns="series_id", values="value").sort_index()
