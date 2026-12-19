"""The operator screen runs headless, end to end, and its Approve button uses the gate."""

from __future__ import annotations

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

APP = str(Path(__file__).resolve().parents[1] / "app" / "operator.py")


def _run(plant_label: str, fault: str, run=None):
    at = st_testing.AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.sidebar.radio[0].set_value(plant_label).run()
    at.sidebar.selectbox[0].set_value(fault).run()
    if run is not None:
        at.sidebar.selectbox[1].set_value(run).run()
    at.sidebar.button[0].click().run()
    assert not at.exception, at.exception
    return at


def test_local_case_and_approval_goes_through_the_registry():
    at = _run("Local simulator (small reactor unit)", "reactor_fouling")
    headers = [h.value for h in at.header]
    assert headers[:7] == ["1. Alarm", "2. Trends", "3. Physics checks", "4. Possible causes",
                           "5. Evidence", "6. Conclusion", "7. Recommended actions"]
    assert any("Backend: simulated" in i.value for i in at.info)

    res = at.session_state["result"]
    approve = [b for b in at.button if b.label == "Approve"]
    assert approve, "fouling has an action that changes the plant"
    approve[0].click().run()
    assert not at.exception, at.exception

    ctx = at.session_state["result"]["ctx"]
    applied = [r for r in ctx.audit_log if r.tool == "apply_action"]
    assert [r.outcome for r in applied] == ["ok"]
    assert "apply_action" not in ctx.approvals          # one approval, one action
    assert res["applied"]


def test_tep_case_says_it_is_recorded():
    at = _run("Tennessee Eastman (recorded data)", "idv6", run=1)
    assert any("Backend: recorded" in i.value for i in at.info)
    case = at.session_state["result"]["case"]
    assert case.plant == "tep" and case.conclusion["hypothesis_id"] == "idv6"
