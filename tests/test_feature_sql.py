"""NULL handling, tie-breaking and "active loan" rules in the bureau, previous-application,
POS and credit-card SQL, on hand-made tables (no Kaggle data needed)."""
from pathlib import Path

import duckdb
import pandas as pd
import pytest

SQL = Path(__file__).resolve().parents[1] / "sql" / "features"


def build(sql_file: str, out: str, **tables: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    for name, df in tables.items():
        con.register(f"{name}_df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM {name}_df")
    con.execute((SQL / sql_file).read_text())
    return con.execute(f"SELECT * FROM {out}").df().set_index("SK_ID_CURR")


# ---- bureau ------------------------------------------------------------------
@pytest.fixture()
def feat_bureau():
    loans = pd.DataFrame(
        [   # applicant, bureau loan, credit, debt
            (1, 11, 100.0, 50.0), (1, 12, 300.0, None),     # one of two debts unknown
            (2, 21, 100.0, None),                           # the only debt is unknown
            (3, 31, 100.0, 0.0),                            # really no debt
            (4, 41, 100.0, -20.0), (4, 42, 100.0, 80.0),    # credit balance floors at 0
        ], columns=["SK_ID_CURR", "SK_ID_BUREAU", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT"])
    loans = loans.assign(CREDIT_ACTIVE="Active", CREDIT_TYPE="Consumer credit", DAYS_CREDIT=-100,
                         AMT_CREDIT_SUM_OVERDUE=0.0, CREDIT_DAY_OVERDUE=0,
                         AMT_CREDIT_MAX_OVERDUE=0.0, CNT_CREDIT_PROLONG=0)
    balance = pd.DataFrame({"SK_ID_BUREAU": [11], "MONTHS_BALANCE": [-1], "STATUS": ["0"]})
    return build("01_bureau.sql", "feat_bureau", raw_bureau=loans, raw_bureau_balance=balance)


def test_unknown_debt_is_not_zero_debt(feat_bureau):
    assert pd.isna(feat_bureau.BUREAU_ACTIVE_DEBT_SUM[2])
    assert pd.isna(feat_bureau.BUREAU_ACTIVE_DEBT_RATIO[2])
    assert feat_bureau.BUREAU_ACTIVE_DEBT_RATIO[3] == 0


def test_debt_ratio_uses_only_loans_with_known_debt(feat_bureau):
    assert feat_bureau.BUREAU_ACTIVE_DEBT_RATIO[1] == 0.5       # 50 / 100, not 50 / 400
    assert feat_bureau.BUREAU_ACTIVE_CREDIT_SUM[1] == 400


def test_negative_debt_is_floored_at_zero(feat_bureau):
    assert feat_bureau.BUREAU_ACTIVE_DEBT_SUM[4] == 80
    assert feat_bureau.BUREAU_ACTIVE_DEBT_RATIO[4] == 0.4


# ---- previous applications -----------------------------------------------------
@pytest.mark.parametrize("order", [[0, 1, 2], [2, 1, 0]])
def test_latest_application_tie_is_broken_by_id(order):
    rows = pd.DataFrame({
        "SK_ID_CURR": 1, "SK_ID_PREV": [10, 11, 12], "DAYS_DECISION": [-50, -5, -5],
        "NAME_CONTRACT_STATUS": ["Approved", "Approved", "Refused"],
    }).iloc[order].assign(
        FLAG_LAST_APPL_PER_CONTRACT="Y", DAYS_FIRST_DUE=0.0, DAYS_LAST_DUE=0.0,
        DAYS_TERMINATION=0.0, AMT_CREDIT=100.0, AMT_APPLICATION=100.0, AMT_ANNUITY=10.0,
        CNT_PAYMENT=12.0, RATE_DOWN_PAYMENT=0.0, NAME_YIELD_GROUP="high")
    f = build("02_previous_application.sql", "feat_prev", raw_previous_application=rows)
    assert f.PREV_LAST_WAS_REFUSED[1] == 1      # SK_ID_PREV 12, whatever the row order


def test_only_loans_with_an_open_end_date_are_active():
    rows = pd.DataFrame(
        [   # last due, termination (365243 = has not happened yet)
            (365243.0, 365243.0),       # running
            (None, 365243.0),           # running, last due date not recorded
            (None, None),               # never paid out: no dates at all
            (-30.0, -25.0),             # ended
        ], columns=["DAYS_LAST_DUE", "DAYS_TERMINATION"])
    rows = rows.assign(
        SK_ID_CURR=1, SK_ID_PREV=[10, 11, 12, 13], DAYS_DECISION=-50,
        NAME_CONTRACT_STATUS="Approved", FLAG_LAST_APPL_PER_CONTRACT="Y", DAYS_FIRST_DUE=0.0,
        AMT_CREDIT=100.0, AMT_APPLICATION=100.0, AMT_ANNUITY=10.0, CNT_PAYMENT=12.0,
        RATE_DOWN_PAYMENT=0.0, NAME_YIELD_GROUP="high")
    f = build("02_previous_application.sql", "feat_prev", raw_previous_application=rows)
    assert f.PREV_N_ACTIVE[1] == 2


def test_credit_cards_have_no_term_and_are_left_out_of_the_average():
    rows = pd.DataFrame({
        "SK_ID_CURR": [1, 1, 1, 2], "SK_ID_PREV": [10, 11, 12, 20],
        "CNT_PAYMENT": [12.0, 24.0, 0.0, 0.0],      # 0 = revolving loan
    }).assign(
        DAYS_DECISION=-50, NAME_CONTRACT_STATUS="Approved", FLAG_LAST_APPL_PER_CONTRACT="Y",
        DAYS_FIRST_DUE=0.0, DAYS_LAST_DUE=0.0, DAYS_TERMINATION=0.0, AMT_CREDIT=100.0,
        AMT_APPLICATION=100.0, AMT_ANNUITY=10.0, RATE_DOWN_PAYMENT=0.0, NAME_YIELD_GROUP="high")
    f = build("02_previous_application.sql", "feat_prev", raw_previous_application=rows)
    assert f.PREV_AVG_TERM[1] == 18
    assert pd.isna(f.PREV_AVG_TERM[2])      # only a card: no term, not a term of 0


# ---- POS / cash loans ------------------------------------------------------------
def test_loan_whose_snapshots_stopped_long_ago_is_not_active():
    rows = pd.DataFrame(
        [   # applicant, loan, month, status, installments left
            (1, 10, -2, "Active", 6.0), (1, 10, -1, "Active", 5.0),     # running
            (1, 11, -31, "Active", 1.0), (1, 11, -30, "Active", 0.0),   # just stopped reporting
            (1, 12, -2, "Active", 1.0), (1, 12, -1, "Completed", 0.0),  # finished
        ], columns=["SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE", "NAME_CONTRACT_STATUS",
                    "CNT_INSTALMENT_FUTURE"]).assign(SK_DPD_DEF=0)
    f = build("04_pos_cash.sql", "feat_pos", raw_pos_cash_balance=rows)
    assert f.POS_N_LOANS[1] == 3
    assert f.POS_N_ACTIVE[1] == 1
    assert f.POS_REMAINING_INSTALMENTS[1] == 5


# ---- credit cards ----------------------------------------------------------------
def test_months_without_a_minimum_payment_are_left_out():
    rows = pd.DataFrame(
        [   # applicant, paid, minimum due
            (1, 50.0, 25.0), (1, 0.0, 0.0), (1, 0.0, None),     # one month with a minimum
            (2, 5000.0, 25.0),                                  # capped at 10
            (3, 0.0, 0.0),                                      # never had a minimum
        ], columns=["SK_ID_CURR", "AMT_PAYMENT_TOTAL_CURRENT", "AMT_INST_MIN_REGULARITY"])
    rows = rows.assign(SK_ID_PREV=1, AMT_BALANCE=10.0, AMT_CREDIT_LIMIT_ACTUAL=100.0,
                       MONTHS_BALANCE=-1, AMT_DRAWINGS_ATM_CURRENT=0.0, AMT_DRAWINGS_CURRENT=0.0,
                       SK_DPD_DEF=0)
    f = build("05_credit_card.sql", "feat_cc", raw_credit_card_balance=rows)
    assert f.CC_AVG_PAY_TO_MIN[1] == 2
    assert f.CC_AVG_PAY_TO_MIN[2] == 10
    assert pd.isna(f.CC_AVG_PAY_TO_MIN[3])


def test_months_without_any_drawing_count_as_zero_atm_drawings():
    rows = pd.DataFrame(
        [   # applicant, ATM drawings, all drawings
            (1, 100.0, 150.0), (1, None, 0.0),      # nothing drawn: a zero, not unknown
            (2, None, 80.0), (2, 40.0, 40.0),       # ATM share of the 80 is unknown
        ], columns=["SK_ID_CURR", "AMT_DRAWINGS_ATM_CURRENT", "AMT_DRAWINGS_CURRENT"])
    rows = rows.assign(SK_ID_PREV=1, AMT_BALANCE=10.0, AMT_CREDIT_LIMIT_ACTUAL=100.0,
                       MONTHS_BALANCE=-1, AMT_PAYMENT_TOTAL_CURRENT=0.0,
                       AMT_INST_MIN_REGULARITY=0.0, SK_DPD_DEF=0)
    f = build("05_credit_card.sql", "feat_cc", raw_credit_card_balance=rows)
    assert f.CC_AVG_ATM_DRAWINGS[1] == 50
    assert f.CC_AVG_ATM_DRAWINGS[2] == 40
