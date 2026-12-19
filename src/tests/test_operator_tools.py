"""The operator tools: time_to_limit, simulate_fix, check_sensor_health."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faultlab.orchestrator import investigate, new_investigation  # noqa: E402
from faultlab.plant import dictionary, tep_dictionary  # noqa: E402
from faultlab.plant.backends import TEP_ROOT, LocalPlantSimulator, make_simulator  # noqa: E402
from faultlab.plant.model import normal_runs, simulate  # noqa: E402
from faultlab.science.detect import PCAMonitor, recorded_monitor  # noqa: E402
from faultlab.tools import limits  # noqa: E402
from faultlab.tools.registry import ToolContext, execute_tool, get_tool  # noqa: E402

needs_tep = pytest.mark.skipif(not (TEP_ROOT / "manifest.csv").exists(), reason="TEP slice not present")


@pytest.fixture(scope="module")
def cstr():
    runs = normal_runs(12, hours=20.0)
    monitor = PCAMonitor().fit(runs)
    baseline = pd.concat([r.iloc[60:] for r in runs], ignore_index=True)
    return monitor, baseline


@pytest.fixture(scope="module")
def tep():
    sim = make_simulator("tep")
    monitor, baseline = recorded_monitor(sim)
    return sim, monitor, baseline


def _case(cstr, fault, seed=7):
    monitor, baseline = cstr
    obs = simulate(fault, seed=seed, hours=20.0, onset_hours=8.0)
    return new_investigation(obs, monitor, baseline, simulator=LocalPlantSimulator(hours=20.0))


def _call(case, tool, **kw):
    out = execute_tool(tool, kw, ToolContext(case=case))
    assert out["ok"], out
    json.dumps(out["data"])                         # JSON-safe, all the way down
    return out["data"]


# ------------------------------------------------------------- time_to_limit
def test_tep_limits_are_downs_and_vogel_table_6():
    v = tep_dictionary.VARIABLES
    assert (v["xmeas_7"].low, v["xmeas_7"].high) == (None, 2895.0)
    assert (v["xmeas_8"].low, v["xmeas_8"].high) == (50.0, 100.0)
    assert (v["xmeas_9"].low, v["xmeas_9"].high) == (None, 150.0)
    assert (v["xmeas_12"].low, v["xmeas_12"].high) == (30.0, 100.0)
    assert (v["xmeas_15"].low, v["xmeas_15"].high) == (30.0, 100.0)
    assert "Table 6" in v["xmeas_7"].limit_source
    # Every CSTR limit says it is a design value, never passed off as published.
    for var in dictionary.VARIABLES.values():
        if var.low is not None or var.high is not None:
            assert var.limit_source


def test_time_to_limit_is_read_only():
    tool = get_tool("time_to_limit")
    assert tool is not None and not tool.mutates and not tool.requires_approval


def test_straight_line_arithmetic():
    """Reactor temperature at 106 degC and rising 6 degC/h: 110 degC is 40 minutes away."""
    t = np.round(np.arange(0, 1.0001, 0.05), 6)
    window = pd.DataFrame({"reactor_temp": 100.0 + 6.0 * t}, index=t)
    row = limits._one("reactor_temp", window, at=1.0, horizon_hours=12.0)
    assert row["limit_side"] == "high"
    assert row["minutes_to_limit"] == pytest.approx(40.0, abs=0.5)
    # Moving away from the only limit is not approaching.
    away = limits._one("reactor_temp", window.assign(reactor_temp=100.0 - 6.0 * t), at=1.0,
                       horizon_hours=12.0)
    assert away["minutes_to_limit"] is None and away["status"] == "not approaching a limit"


def test_noise_alone_is_not_approaching():
    rng = np.random.default_rng(0)
    t = np.round(np.arange(0, 1.0001, 0.05), 6)
    window = pd.DataFrame({"reactor_temp": 94.0 + rng.normal(0, 0.2, len(t))}, index=t)
    assert limits._one("reactor_temp", window, at=1.0, horizon_hours=12.0)["minutes_to_limit"] is None


def test_a_feed_loss_is_heading_for_limits(cstr):
    out = _call(_case(cstr, "feed_a_loss"), "time_to_limit")
    assert out["most_urgent"] is not None
    assert out["most_urgent"]["minutes_to_limit"] is not None
    assert "not a forecast" in out["method"]
    # Valves are pinned here too, but a measurement at its limit comes first.
    assert out["most_urgent"]["kind"] == "measurement"


def test_a_valve_reaches_its_end_of_travel_never_beyond():
    t = np.round(np.arange(0, 1.0001, 0.05), 6)
    window = pd.DataFrame({"cw_valve": 95.0 + 8.0 * t}, index=t)
    row = limits._one("cw_valve", window, at=1.0, horizon_hours=12.0)
    assert row["minutes_to_limit"] == 0.0 and row["now"] == 100.0
    assert "end of its travel" in row["status"] and "beyond" not in row["status"]


def test_scripted_investigator_calls_time_to_limit(cstr):
    monitor, baseline = cstr
    case = investigate(simulate("feed_a_loss", seed=7, hours=20.0), monitor, baseline,
                       mode="scripted", simulator=LocalPlantSimulator(hours=20.0))
    assert any(r.tool == "time_to_limit" and r.outcome == "ok" for r in case.audit_log)


@needs_tep
def test_tep_a_feed_loss_opens_the_a_feed_valve(tep):
    sim, monitor, baseline = tep
    case = new_investigation(sim.load("idv6", 1, "test"), monitor, baseline, simulator=sim)
    u = _call(case, "time_to_limit")["most_urgent"]
    assert u["variable"] == "xmv_3" and u["limit_side"] == "high"


# -------------------------------------------------------------- simulate_fix
def test_removing_the_cause_from_the_start_is_normal_operation():
    """The fix hook's anchor: a cause removed before it starts never happened."""
    for fault in ("cw_inlet_temp_step", "cw_valve_stiction", "reactor_temp_sensor_bias"):
        fixed = simulate(fault, seed=4, hours=12.0, fix={"remove_cause": True, "at_hours": 0.0})
        pd.testing.assert_frame_equal(fixed, simulate("none", seed=4, hours=12.0, onset_hours=None))


def test_simulate_fix_never_touches_the_plant():
    tool = get_tool("simulate_fix")
    assert tool is not None and not tool.mutates and not tool.requires_approval
    apply = get_tool("apply_action")
    assert apply.mutates and apply.requires_approval            # the gate is unchanged


def _concluded(cstr, fault):
    monitor, baseline = cstr
    case = investigate(simulate(fault, seed=7, hours=24.0), monitor, baseline,
                       mode="scripted", simulator=LocalPlantSimulator())
    assert case.conclusion and case.conclusion["hypothesis_id"] == fault
    return case


def test_servicing_a_sticking_valve_brings_the_plant_back(cstr):
    case = _concluded(cstr, "cw_valve_stiction")
    applied_before = [r for r in case.audit_log if r.tool == "apply_action"]
    out = _call(case, "simulate_fix", action="Raise a maintenance job on the cooling water valve packing")
    assert out["available"] and out["effect"] == {"remove_cause": True}
    assert out["back_to_normal_minutes"] is not None
    assert out["back_to_normal_minutes_without_action"] is None
    r = out["trajectory"]["readings"][0]
    assert len(r["with_action"]) == len(r["without_action"]) == len(out["trajectory"]["t"])
    assert "not from measurements of the plant" in out["basis"]
    assert [r for r in case.audit_log if r.tool == "apply_action"] == applied_before


def test_scripted_investigator_tries_every_recommended_action(cstr):
    case = _concluded(cstr, "reactor_fouling")
    tried = [r.inputs["action"] for r in case.audit_log if r.tool == "simulate_fix" and r.outcome == "ok"]
    from faultlab.tools.recommend import REMEDIES
    assert tried == [o["action"] for o in REMEDIES["reactor_fouling"]]
    assert not any(r.tool == "apply_action" for r in case.audit_log)


def test_back_to_normal_with_nothing_after_the_action():
    from faultlab.tools.fixes import _back_to_normal
    df = simulate("none", seed=1, hours=2.0, onset_hours=None)
    keys = ["reactor_temp"]
    assert _back_to_normal(df, keys, df[keys].mean(), df[keys].std(), fix_at=5.0) is None


def test_unmodelled_and_unrecommended_actions(cstr):
    case = _concluded(cstr, "feed_a_loss")
    out = _call(case, "simulate_fix", action="Cut the B feed to hold the feed ratio until A is restored")
    assert not out["available"] and out["reason"] == "not modelled by the simulator"
    refused = execute_tool("simulate_fix", {"action": "open every valve"}, ToolContext(case=case))
    assert not refused["ok"]


@needs_tep
def test_simulate_fix_is_not_available_on_recorded_data(tep):
    sim, monitor, baseline = tep
    case = investigate(sim.load("idv4", 3, "test"), monitor, baseline, mode="scripted", simulator=sim)
    out = _call(case, "simulate_fix", action="Reduce production rate until the reactor cooling water supply recovers")
    assert out["available"] is False and out["reason"] == "not available for recorded data"


# ------------------------------------------------------- check_sensor_health
def _health(cstr, obs):
    monitor, baseline = cstr
    case = new_investigation(obs, monitor, baseline, simulator=LocalPlantSimulator(hours=20.0))
    return case, _call(case, "check_sensor_health")


def _problems(out):
    return {(f["variable"], f["problem"]) for f in out["flags"]}


def test_injected_instrument_failures_are_flagged(cstr):
    obs = simulate("cw_inlet_temp_step", seed=7, hours=20.0)
    after = obs.index >= 8.0
    rng = np.random.default_rng(1)
    obs.loc[after, "reactor_temp"] = 94.2                                    # stuck transmitter
    obs.loc[after, "reactor_level"] += rng.normal(0, 4.0, after.sum())       # noisy
    obs.loc[after, "sep_temp"] = obs.loc[after, "sep_temp"].mean() + rng.normal(0, 0.005, after.sum())
    obs.loc[obs.index >= 12.0, "sep_level"] = 130.0                          # impossible level
    _, out = _health(cstr, obs)
    assert {("reactor_temp", "frozen"), ("reactor_level", "too noisy"),
            ("sep_temp", "flatlined"), ("sep_level", "out of range")} <= _problems(out)
    assert not out["healthy"]


@pytest.mark.parametrize("fault", ["none", "feed_a_loss", "cw_valve_stiction", "reactor_temp_sensor_bias"])
def test_simulated_instruments_are_healthy(cstr, fault):
    """Including the sensor bias: it reads smoothly and in range, which is why
    this tool can never be evidence against it."""
    _, out = _health(cstr, simulate(fault, seed=7, hours=20.0))
    assert out["healthy"], out["flags"]


def test_sensor_health_is_not_a_physics_check(cstr):
    from faultlab.science.physics import CHECKS_BY_PLANT
    names = {c.__name__ for checks in CHECKS_BY_PLANT.values() for c in checks}
    assert not any("health" in n or "sensor" in n for n in names)
    obs = simulate("feed_a_loss", seed=7, hours=20.0)
    obs.loc[obs.index >= 8.0, "reactor_temp"] = 94.0
    case, out = _health(cstr, obs)
    assert not out["healthy"]
    assert not case.belief.rejected and not case.checks     # advice only: the case is untouched


@needs_tep
def test_tep_shutdown_is_not_a_sensor_fault(tep):
    """IDV 6: all continuous readings stop together when reactor pressure hits
    3000 kPa. That is reported once, as the plant stopping, not as 22 failed sensors."""
    sim, monitor, baseline = tep
    case = new_investigation(sim.load("idv6", 1, "test"), monitor, baseline, simulator=sim)
    out = _call(case, "check_sensor_health")
    stops = out["record_stops"]
    assert stops and stops["readings"] >= 20
    assert case.observed.loc[stops["from_hours"], "xmeas_7"] == pytest.approx(3000.0)
    assert not any(f["problem"] == "frozen" for f in out["flags"])
    # And the reason it can never rule a cause out: the one flag left is the
    # true cause itself, the A feed flow that really did stop.
    assert _problems(out) == {("xmeas_1", "flatlined")}
