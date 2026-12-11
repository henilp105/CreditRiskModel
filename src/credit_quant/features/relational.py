"""Macro joins and multi-depth panel aggregations.

FRED values are lagged one publication month by default so the origination
decision does not see a same-month print that was not yet released.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import polars as pl

FRED_SERIES: tuple[str, ...] = ("UNRATE", "FEDFUNDS", "CPIAUCSL", "DGS10", "BAA10Y")


def fred_csv_url(series_id: str) -> str:
    return f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


def month_period(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        parsed = values
    else:
        parsed = pd.to_datetime(values, format="%b-%Y", errors="coerce")
        if float(parsed.notna().mean()) < 0.8:
            parsed = pd.to_datetime(values, errors="coerce")
    return parsed.dt.to_period("M").dt.to_timestamp()


def join_macro_on_issue_month(
    loans: pd.DataFrame,
    macro: pd.DataFrame,
    issue_col: str = "issue_d",
    macro_date_col: str = "date",
    lag_months: int = 1,
) -> pd.DataFrame:
    """Left-join macroeconomic prints onto origination month, after a release lag."""
    if lag_months < 0:
        raise ValueError("lag_months cannot be negative")
    left = loans.copy()
    decision_month = month_period(left[issue_col]) - pd.DateOffset(months=lag_months)
    left["_macro_month"] = month_period(pd.Series(decision_month))
    right = macro.copy()
    right["_macro_month"] = month_period(right[macro_date_col])
    value_cols = [col for col in right.columns if col not in {macro_date_col, "_macro_month"}]
    right = right[["_macro_month", *value_cols]].drop_duplicates("_macro_month")
    joined = left.merge(right, on="_macro_month", how="left")
    return joined.drop(columns="_macro_month")


def aggregate_panel(
    panel: pd.DataFrame,
    case_col: str = "case_id",
    value_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Collapse a depth=1 or depth=2 history to one row per case with DuckDB."""
    numeric = [
        col
        for col in panel.columns
        if col != case_col and pd.api.types.is_numeric_dtype(panel[col]) and (value_cols is None or col in value_cols)
    ]
    if not numeric:
        raise ValueError("panel aggregation needs at least one numeric measure")
    measure_sql = ", ".join(
        f'AVG("{col}") AS "{col}_mean", MAX("{col}") AS "{col}_max", SUM("{col}") AS "{col}_sum"'
        for col in numeric
    )
    con = duckdb.connect()
    con.register("panel", panel)
    query = f'SELECT "{case_col}", COUNT(*) AS n_records, {measure_sql} FROM panel GROUP BY "{case_col}"'
    return con.execute(query).fetchdf()


def aggregate_parquet_panel(
    path: str | Path,
    case_col: str = "case_id",
    value_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Lazy-scan a Parquet history with Polars, then aggregate in DuckDB."""
    lazy = pl.scan_parquet(path)
    names = lazy.collect_schema().names()
    if case_col not in names:
        raise KeyError(case_col)
    chosen = [col for col in names if col == case_col or value_cols is None or col in value_cols]
    frame = lazy.select(chosen).collect().to_pandas()
    return aggregate_panel(frame, case_col=case_col, value_cols=value_cols)
