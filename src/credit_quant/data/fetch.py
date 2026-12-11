"""Kaggle loan-tape retrieval and the Lending Club checksum gate."""

from __future__ import annotations

import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from credit_quant.data.ingest import file_sha256, table_dimensions
from credit_quant.features.relational import FRED_SERIES, fred_csv_url

# Uncompressed accepted_2007_to_2018Q4.csv, as published for the CC0 tape.
LENDING_CLUB_SHA256 = "3eae03c28fd9d2e8a076ebeb73507e8d4d0f44d90500decdb0936e0933d1f36a"
LENDING_CLUB_ROWS = 2_260_701
LENDING_CLUB_COLUMNS = 151
LENDING_CLUB_BYTES = 1_675_133_810
LENDING_CLUB_FILENAME = "accepted_2007_to_2018Q4.csv"


def verify_lending_club_accepted(path: str | Path) -> dict[str, object]:
    """Reject a file that does not match the published hash, size, and shape."""
    source = Path(path)
    size = source.stat().st_size
    digest = file_sha256(source)
    rows, columns = table_dimensions(source)
    mismatches = []
    if size != LENDING_CLUB_BYTES:
        mismatches.append(f"bytes {size} != {LENDING_CLUB_BYTES}")
    if digest != LENDING_CLUB_SHA256:
        mismatches.append(f"sha256 {digest} != {LENDING_CLUB_SHA256}")
    if rows != LENDING_CLUB_ROWS:
        mismatches.append(f"rows {rows} != {LENDING_CLUB_ROWS}")
    if columns != LENDING_CLUB_COLUMNS:
        mismatches.append(f"columns {columns} != {LENDING_CLUB_COLUMNS}")
    if mismatches:
        raise ValueError("Lending Club accepted tape failed verification: " + "; ".join(mismatches))
    return {"path": str(source), "sha256": digest, "rows": rows, "columns": columns, "bytes": size}


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def download_kaggle(kind: str, destination: str | Path) -> Path:
    """Download a tape with the Kaggle CLI. Credentials come from ~/.kaggle/kaggle.json."""
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    if kind == "lending_club":
        _run(["kaggle", "datasets", "download", "-d", "wordsforthewise/lending-club", "-p", str(dest), "--unzip"])
        accepted = next(dest.rglob(LENDING_CLUB_FILENAME), None)
        if accepted is None:
            raise FileNotFoundError(f"{LENDING_CLUB_FILENAME} was not in the Kaggle archive")
        return accepted
    if kind == "givemesomecredit":
        _run(["kaggle", "competitions", "download", "-c", "GiveMeSomeCredit", "-p", str(dest)])
        for archive in dest.glob("*.zip"):
            with zipfile.ZipFile(archive) as handle:
                handle.extractall(dest)
        return dest
    if kind == "home_credit_stability":
        _run(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                "home-credit-credit-risk-model-stability",
                "-p",
                str(dest),
            ]
        )
        return dest
    raise ValueError(f"unknown dataset kind: {kind}")


def download_fred(destination: str | Path, series: tuple[str, ...] = FRED_SERIES) -> list[Path]:
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for series_id in series:
        target = dest / f"{series_id}.csv"
        urllib.request.urlretrieve(fred_csv_url(series_id), target)
        written.append(target)
    return written


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Fetch Kaggle credit tapes and FRED series, then verify checksums.")
    parser.add_argument("--dataset", choices=["lending_club", "givemesomecredit", "home_credit_stability", "fred"], required=True)
    parser.add_argument("--dest", default="data/raw")
    parser.add_argument("--verify", default=None, help="Path to an existing accepted_2007_to_2018Q4.csv to verify and then exit.")
    args = parser.parse_args(argv)
    if args.verify:
        print(verify_lending_club_accepted(args.verify))
        return
    dest = Path(args.dest) / args.dataset
    if args.dataset == "fred":
        paths = download_fred(dest)
        print("\n".join(str(path) for path in paths))
        return
    downloaded = download_kaggle(args.dataset, dest)
    print(downloaded)
    if args.dataset == "lending_club":
        print(verify_lending_club_accepted(downloaded))


if __name__ == "__main__":
    main(sys.argv[1:])
