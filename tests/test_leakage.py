import pandas as pd
import pytest

from credit_quant.data.ingest import LENDING_CLUB_QUARANTINE, LeakageError, assert_no_leakage, select_pd_frame


def test_quarantine_blocks_payment_fields():
    with pytest.raises(LeakageError, match="total_pymnt"):
        assert_no_leakage(["loan_amnt", "total_pymnt", "dti"], LENDING_CLUB_QUARANTINE)


def test_quarantine_columns_may_exist_on_the_tape_but_not_in_the_pd_matrix():
    frame = pd.DataFrame(
        {
            "loan_amnt": [1000.0, 2000.0],
            "dti": [10.0, 20.0],
            "total_pymnt": [100.0, 200.0],
            "recoveries": [0.0, 15.0],
            "default": [0, 1],
        }
    )
    projected = select_pd_frame(frame, ["loan_amnt", "dti"], LENDING_CLUB_QUARANTINE, "default")
    assert "total_pymnt" not in projected.columns
    assert "recoveries" not in projected.columns
    assert list(projected.columns) == ["loan_amnt", "dti", "default"]


def test_allowlist_cannot_name_a_quarantined_field():
    frame = pd.DataFrame({"loan_amnt": [1.0], "total_rec_prncp": [1.0], "default": [0]})
    with pytest.raises(LeakageError, match="total_rec_prncp"):
        select_pd_frame(frame, ["loan_amnt", "total_rec_prncp"], LENDING_CLUB_QUARANTINE, "default")
