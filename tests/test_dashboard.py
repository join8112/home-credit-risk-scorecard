"""Smoke test: the Streamlit dashboard runs on the committed data in dashboard/data."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_dashboard_runs_across_approval_rates():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    for pct in (50, 85, 100):
        at.slider[0].set_value(pct).run()
        assert not at.exception, pct


def test_score_calculator_shows_a_decision():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    labels = [m.label for m in at.metric]
    assert {"Score", "Model PD", "Grade"} <= set(labels)
    assert at.success or at.error            # approve or decline message


def test_no_applicant_level_data_is_published():
    for f in (APP.parent / "data").iterdir():
        assert "SK_ID_" not in f.read_text(encoding="utf-8"), f.name
