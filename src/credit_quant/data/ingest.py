"""Lazy tape loading and the PD-matrix leakage guard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl

# Cash-flow and recovery fields that exist only after origination.
# They may stay on the servicing tape for LGD/EAD work. They must not enter a PD matrix.
LENDING_CLUB_QUARANTINE: tuple[str, ...] = (
    "total_pymnt",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "out_prncp",
    "last_pymnt_amnt",
    "last_pymnt_d",
    "next_pymnt_d",
    "last_credit_pull_d",
    "collection_recovery_fee",
    "debt_settlement_flag",
    "debt_settlement_flag_date",
    "settlement_status",
    "settlement_date",
    "settlement_amount",
    "settlement_percentage",
    "settlement_term",
    "hardship_flag",
    "hardship_type",
    "hardship_reason",
    "hardship_status",
    "hardship_amount",
    "hardship_start_date",
    "hardship_end_date",
    "hardship_length",
    "hardship_dpd",
    "hardship_loan_status",
    "pymnt_plan",
)


class LeakageError(Exception):
    """Raised when a post-origination field enters the underwriting PD matrix."""


def assert_no_leakage(columns: list[str] | tuple[str, ...], quarantine: list[str] | tuple[str, ...]) -> None:
    feature_names = {str(c) for c in columns}
    blocked = {str(c) for c in quarantine}
    leaked = sorted(feature_names & blocked)
    if leaked:
        raise LeakageError(
            "Post-origination columns entered the PD feature matrix: "
            + ", ".join(leaked)
            + ". Keep them on the servicing extract for LGD/EAD only."
        )


def select_pd_frame(
    frame: pd.DataFrame,
    allowlist: list[str],
    quarantine: list[str] | tuple[str, ...],
    target: str,
    auxiliaries: list[str] | None = None,
) -> pd.DataFrame:
    """Project an in-memory tape onto the underwriting allowlist.

    Quarantined columns may exist on `frame`. They are dropped here, and the
    call fails if the allowlist names any of them.
    """
    assert_no_leakage(allowlist, quarantine)
    extras = [c for c in (auxiliaries or []) if c and c not in allowlist and c != target]
    assert_no_leakage(extras, quarantine)
    missing = [c for c in allowlist + [target] if c not in frame.columns]
    if missing:
        raise KeyError(f"tape is missing required columns: {missing}")
    keep = allowlist + [target] + [c for c in extras if c in frame.columns]
    projected = frame.loc[:, keep].copy()
    assert_no_leakage([c for c in projected.columns if c != target and c not in extras], quarantine)
    return projected


def scan_table(path: str | Path) -> pl.LazyFrame:
    """Lazy Polars scan. The file is not materialised until a later collect."""
    source = Path(path)
    name = source.name.lower()
    if name.endswith(".parquet"):
        return pl.scan_parquet(source)
    if name.endswith(".csv") or name.endswith(".csv.gz") or name.endswith(".tsv"):
        separator = "\t" if name.endswith(".tsv") else ","
        return pl.scan_csv(source, separator=separator, infer_schema_length=10000)
    raise ValueError(f"unsupported tape format: {source}")


def table_dimensions(path: str | Path) -> tuple[int, int]:
    """Row and column counts via DuckDB, without a pandas materialisation."""
    import duckdb

    source = Path(path)
    con = duckdb.connect()
    reader = "read_parquet" if source.suffix == ".parquet" else "read_csv_auto"
    columns = con.execute(f"SELECT * FROM {reader}(?) LIMIT 0", [str(source)]).description
    count = con.execute(f"SELECT COUNT(*) FROM {reader}(?)", [str(source)]).fetchone()
    n_rows = int(count[0]) if count is not None else 0
    return n_rows, len(columns or [])


def read_columns(path: str | Path, columns: list[str]) -> pd.DataFrame:
    """Collect only the requested columns from a lazy scan."""
    lazy = scan_table(path)
    available = list(lazy.collect_schema().names())
    chosen = [column for column in columns if column in available]
    if not chosen:
        raise KeyError(f"none of the requested columns are in {path}")
    frame = lazy.select(chosen).collect().to_pandas()
    blank = [column for column in frame.columns if str(column).startswith("Unnamed") or str(column) == ""]
    return frame.drop(columns=blank, errors="ignore")


def load_underwriting_tape(
    path: str | Path,
    allowlist: list[str],
    quarantine: list[str] | tuple[str, ...],
    target: str,
    auxiliaries: list[str] | None = None,
) -> pd.DataFrame:
    """Project a CSV or Parquet tape onto the PD allowlist before collecting."""
    assert_no_leakage(allowlist, quarantine)
    extras = [c for c in (auxiliaries or []) if c and c not in allowlist and c != target]
    assert_no_leakage(extras, quarantine)
    lazy = scan_table(path)
    available = set(lazy.collect_schema().names())
    needed = [c for c in allowlist + [target] + extras if c in available]
    missing = [c for c in allowlist + [target] if c not in available]
    if missing:
        raise KeyError(f"tape is missing required columns: {missing}")
    frame = lazy.select(needed).collect().to_pandas()
    return select_pd_frame(frame, allowlist, quarantine, target, auxiliaries=extras)


def file_sha256(path: str | Path, chunk_bytes: int = 1 << 20) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()
