import hashlib
from pathlib import Path

import pytest

from credit_quant.data.fetch import LENDING_CLUB_BYTES, LENDING_CLUB_COLUMNS, LENDING_CLUB_ROWS, LENDING_CLUB_SHA256, verify_lending_club_accepted
from credit_quant.data.ingest import file_sha256, table_dimensions


def test_sha256_helper_matches_hashlib(tmp_path: Path):
    target = tmp_path / "tiny.csv"
    payload = b"loan_amnt,default\n1000,0\n"
    target.write_bytes(payload)
    assert file_sha256(target) == hashlib.sha256(payload).hexdigest()
    rows, columns = table_dimensions(target)
    assert rows == 1
    assert columns == 2


def test_lending_club_contract_constants_and_rejection(tmp_path: Path):
    assert LENDING_CLUB_SHA256 == "3eae03c28fd9d2e8a076ebeb73507e8d4d0f44d90500decdb0936e0933d1f36a"
    assert LENDING_CLUB_ROWS == 2_260_701
    assert LENDING_CLUB_COLUMNS == 151
    assert LENDING_CLUB_BYTES == 1_675_133_810
    fake = tmp_path / "accepted_2007_to_2018Q4.csv"
    fake.write_text("a\n1\n")
    with pytest.raises(ValueError, match="failed verification"):
        verify_lending_club_accepted(fake)
