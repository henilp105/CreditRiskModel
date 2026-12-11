from pathlib import Path

import pandas as pd

LEGACY = Path(__file__).resolve().parents[1] / "data" / "legacy" / "german_credit.data"


def test_german_credit_matches_the_1973_specification_before_retirement():
    columns = [f"x{i}" for i in range(20)] + ["credit_status"]
    frame = pd.read_csv(LEGACY, sep=r"\s+", header=None, names=columns)
    assert frame.shape == (1000, 21)
    assert int((frame["credit_status"] == 1).sum()) == 700
    assert int((frame["credit_status"] == 2).sum()) == 300


def test_experiment_configs_parse():
    from credit_quant.config import load_experiment, load_scenarios

    load_scenarios(Path(__file__).resolve().parents[1] / "configs" / "macro_scenarios.yaml")
    root = Path(__file__).resolve().parents[1] / "configs"
    for name in ("ci_gmsc.yaml", "lending_club.yaml", "home_credit_stability.yaml"):
        load_experiment(root / name)


def test_retired_entry_points_are_gone():
    root = Path(__file__).resolve().parents[1]
    assert not (root / "train.py").exists()
    assert not (root / "run_pipeline.py").exists()
    assert not (root / "requirements.txt").exists()
    assert (root / "pyproject.toml").exists()
    assert (root / "src" / "credit_quant" / "__init__.py").exists()
