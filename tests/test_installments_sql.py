"""feat_inst on a hand-made installments table (no Kaggle data needed)."""
from pathlib import Path

import duckdb
import pytest

SQL = Path(__file__).resolve().parents[1] / "sql" / "features" / "03_installments.sql"

# SK_ID_CURR, SK_ID_PREV, version, number, DAYS_INSTALMENT, DAYS_ENTRY_PAYMENT,
# AMT_INSTALMENT, AMT_PAYMENT
ROWS = [
    # applicant 1: one installment paid on time in two parts, one paid 10 days late
    (1, 10, 1, 1, -100, -105, 100.0, 60.0),
    (1, 10, 1, 1, -100, -101, 100.0, 40.0),
    (1, 10, 1, 2, -70, -60, 100.0, 100.0),
    # applicant 2: one on time, one never paid
    (2, 20, 1, 1, -100, -100, 100.0, 100.0),
    (2, 20, 1, 2, -70, None, 100.0, None),
    # applicant 3: one installment of 100 split over two versions; the single
    # payment of 100 is recorded on both rows, as in the Kaggle data
    (3, 30, 1, 1, -100, -98, 30.0, 100.0),
    (3, 30, 2, 1, -100, -98, 70.0, 100.0),
    (3, 30, 2, 2, -70, -70, 100.0, 100.0),
]


@pytest.fixture()
def feat_inst():
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE raw_installments_payments (
            SK_ID_CURR INTEGER, SK_ID_PREV INTEGER, NUM_INSTALMENT_VERSION INTEGER,
            NUM_INSTALMENT_NUMBER INTEGER, DAYS_INSTALMENT DOUBLE,
            DAYS_ENTRY_PAYMENT DOUBLE, AMT_INSTALMENT DOUBLE, AMT_PAYMENT DOUBLE)""")
    con.executemany("INSERT INTO raw_installments_payments VALUES (?, ?, ?, ?, ?, ?, ?, ?)", ROWS)
    con.execute(SQL.read_text())
    df = con.execute("SELECT * FROM feat_inst ORDER BY SK_ID_CURR").df()
    return df.set_index("SK_ID_CURR")


def test_partial_payments_collapse_to_one_installment(feat_inst):
    a = feat_inst.loc[1]
    assert a.INST_N == 2
    assert a.INST_UNDERPAID_RATE == 0          # 60 + 40 covers the 100 due
    assert a.INST_LATE_RATE == 0.5
    assert a.INST_MAX_DPD == 10


def test_installment_split_over_versions_is_paid_once(feat_inst):
    c = feat_inst.loc[3]
    assert c.INST_N == 2
    assert c.INST_PAID_TO_DUE_RATIO == 1       # 200 paid / 200 due, not 300 / 200
    assert c.INST_LATE_RATE == 0.5
    assert c.INST_UNDERPAID_RATE == 0


def test_never_paid_installment_is_not_counted_as_on_time(feat_inst):
    b = feat_inst.loc[2]
    assert b.INST_N == 2
    # lateness is only measured on the installment that was paid
    assert b.INST_LATE_RATE == 0
    assert b.INST_AVG_DPD == 0
    # the unpaid one still shows up as underpaid
    assert b.INST_UNDERPAID_RATE == 0.5
    assert b.INST_PAID_TO_DUE_RATIO == 0.5
