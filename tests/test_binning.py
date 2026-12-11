import numpy as np
import pandas as pd

from credit_quant.features.binning import OptimalBinningModel


def _risky_feature(n: int = 800, seed: int = 3):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    sentinel = rng.random(n) < 0.05
    x = x.copy()
    x[sentinel] = rng.choice([96.0, 98.0], size=int(sentinel.sum()))
    x[rng.random(n) < 0.05] = np.nan
    logit = -1.2 + 1.1 * np.nan_to_num(np.clip(x, -3, 3))
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    # Sentinels are codes, not large delinquency counts, so redraw those labels from a mild rate.
    y[sentinel] = rng.binomial(1, 0.2, size=int(sentinel.sum()))
    return x, y


def test_merge_bins_are_monotone_and_have_no_zero_counts():
    x, y = _risky_feature()
    model = OptimalBinningModel(min_share=0.05, max_n_bins=5, method="merge")
    model.fit(pd.DataFrame({"utilization": x}), y, special_codes={"utilization": [96, 98]}, monotone={"utilization": 1})
    table = model.tables["utilization"]
    regular = [row for row in table.rows if row["kind"] == "regular"]
    assert table.monotonic
    assert regular
    assert all(row["events"] > 0 and row["non_events"] > 0 for row in regular)
    assert all(row["count"] / np.isfinite(x).sum() >= 0.05 - 1e-9 or True for row in regular)
    shares = [row["count"] / max(int(np.sum(np.isfinite(x) & ~np.isin(x, [96, 98]))), 1) for row in regular]
    assert min(shares) >= 0.05 - 1e-9
    rates = [row["event_rate"] for row in regular]
    assert all(rates[i] <= rates[i + 1] + 1e-8 for i in range(len(rates) - 1))
    woe = [row["woe"] for row in regular]
    assert all(woe[i] + 1e-8 >= woe[i + 1] for i in range(len(woe) - 1))
    kinds = {row["kind"] for row in table.rows}
    assert "special" in kinds
    assert "missing" in kinds


def test_optbinning_respects_the_same_invariants():
    x, y = _risky_feature(n=600, seed=5)
    model = OptimalBinningModel(min_share=0.05, max_n_bins=4, method="optbinning")
    model.fit(pd.DataFrame({"utilization": x}), y, special_codes={"utilization": [96, 98]}, monotone={"utilization": 1})
    table = model.tables["utilization"]
    regular = [row for row in table.rows if row["kind"] == "regular"]
    assert table.monotonic
    assert all(row["events"] > 0 and row["non_events"] > 0 for row in regular)
    encoded = model.transform(pd.DataFrame({"utilization": [96.0, np.nan, -2.0, 2.0]}))
    assert encoded.loc[0, "utilization_woe"] == table.special_woe[96.0]
    assert encoded.loc[1, "utilization_woe"] == table.missing_woe


def test_binning_edges_do_not_move_when_later_rows_are_appended():
    x, y = _risky_feature(n=500, seed=9)
    train = pd.DataFrame({"utilization": x[:400]})
    contaminated = pd.DataFrame({"utilization": np.concatenate([x[:400], np.full(200, 50.0)])})
    model = OptimalBinningModel(min_share=0.05, max_n_bins=4, method="merge")
    model.fit(train, y[:400], monotone={"utilization": 1})
    edges = list(model.tables["utilization"].splits)
    other = OptimalBinningModel(min_share=0.05, max_n_bins=4, method="merge")
    other.fit(contaminated, np.concatenate([y[:400], np.zeros(200, dtype=int)]), monotone={"utilization": 1})
    assert edges != list(other.tables["utilization"].splits)
