import duckdb
import pandas as pd

from credit_quant.features.relational import aggregate_panel, join_macro_on_issue_month


def test_macro_join_uses_the_publication_lag():
    loans = pd.DataFrame({"issue_d": ["Dec-2018", "Jan-2019"], "loan_amnt": [1, 2]})
    macro = pd.DataFrame({"date": ["2018-11-01", "2018-12-01", "2019-01-01"], "UNRATE": [3.7, 3.9, 4.0]})
    joined = join_macro_on_issue_month(loans, macro, lag_months=1)
    assert joined.loc[0, "UNRATE"] == 3.7
    assert joined.loc[1, "UNRATE"] == 3.9


def test_depth_panel_aggregates_in_duckdb():
    panel = pd.DataFrame(
        {
            "case_id": [1, 1, 2],
            "num_group1": [0, 1, 0],
            "amount": [10.0, 30.0, 5.0],
        }
    )
    aggregated = aggregate_panel(panel, value_cols=["amount"])
    row = aggregated.set_index("case_id").loc[1]
    assert row["n_records"] == 2
    assert row["amount_mean"] == 20
    assert row["amount_max"] == 30
    assert duckdb.__version__
