"""Single entry point. Replaces the old root-level train.py and run_pipeline.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from credit_quant.config import load_experiment
from credit_quant.data.ingest import read_columns
from credit_quant.data.synthetic import make_gmsc, make_lending_club_like
from credit_quant.pipeline import run_experiment


def _load_frame(config, data: str | None, demo: bool) -> pd.DataFrame:
    if demo:
        if config.dataset == "lending_club":
            return make_lending_club_like()
        return make_gmsc()
    if data is None:
        raise SystemExit("Pass --data PATH or --demo. Multi-gigabyte tapes are not stored in the repository.")
    auxiliaries = [config.time_column, config.term_column, config.status_column, "days_past_due", config.target]
    columns = list(dict.fromkeys([*config.allowlist, *[column for column in auxiliaries if column]]))
    return read_columns(data, columns)


def _print_summary(report: dict) -> None:
    print(f"\n{report['experiment']}  train={report['n_train']}  val={report['n_validation']}  holdout={report['n_holdout']}")
    print(f"{'model':<22} {'gini':>8} {'ks':>8} {'brier':>8} {'ece':>8} {'psi':>8} {'RWA':>10}")
    for name, model in report["models"].items():
        disc = model["discrimination"]
        cal = model["calibration"]
        print(
            f"{name:<22} {disc['gini']:8.3f} {disc['ks']:8.3f} {cal['brier']:8.3f} "
            f"{cal['ece']:8.3f} {model['psi']:8.3f} {model['capital']['sum_rwa']:10.2f}"
        )
    print("Vasicek limitations:")
    for item in report["vasicek_limitations"]:
        print(f"  - {item}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="credit-quant")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Fit scorecard and GBDT baselines and write an SR 11-7 report.")
    train.add_argument("--config", required=True)
    train.add_argument("--data", default=None)
    train.add_argument("--demo", action="store_true", help="Run on a synthetic tape with the config schema.")
    train.add_argument("--shap", action="store_true")
    train.add_argument("--output", default="artifacts/validation_report.json")

    args = parser.parse_args(argv)
    if args.command == "train":
        config = load_experiment(args.config)
        if args.demo and config.status_column:
            frame = make_lending_club_like()
        elif args.demo:
            frame = make_gmsc()
        else:
            frame = _load_frame(config, args.data, demo=False)
            if config.status_column and config.target not in frame.columns and config.status_column in frame.columns:
                pass
        report = run_experiment(config, frame, compute_shap=args.shap)
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2))
        _print_summary(report)
        print(f"\nWrote {destination}")


if __name__ == "__main__":
    main()
