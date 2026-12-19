"""Tests for the parts that must not quietly break.

The guard tests matter most: they are the ones that would let a bad conclusion
or an unapproved plant change through if someone refactored carelessly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faultlab.knowledge.corpus import Corpus
from faultlab.orchestrator import investigate, new_investigation
from faultlab.plant.backends import LocalPlantSimulator
from faultlab.plant.model import DISTURBANCES, PlantParams, normal_runs, simulate
from faultlab.science.detect import PCAMonitor
from faultlab.science.physics import run_checks
from faultlab.tools.registry import ToolContext, execute_tool, load_tools


@pytest.fixture(scope="module")
def suite():
    runs = normal_runs(12, hours=20.0)
    monitor = PCAMonitor().fit(runs)
    baseline = pd.concat([r.iloc[60:] for r in runs], ignore_index=True)
    return monitor, baseline


# --------------------------------------------------------------- the plant
def test_plant_holds_its_setpoints():
    df = simulate("none", onset_hours=None, seed=3, hours=24.0)
    tail = df.iloc[-200:]
    p = PlantParams()
    assert abs(tail["reactor_temp"].mean() - p.sp_reactor_temp) < 1.0
    assert abs(tail["reactor_level"].mean() - p.sp_reactor_level) < 3.0
    assert abs(tail["reactor_pressure"].mean() - p.sp_pressure) < 80.0


def test_simulation_is_reproducible():
    a = simulate("reactor_fouling", seed=5, hours=14.0)
    b = simulate("reactor_fouling", seed=5, hours=14.0)
    pd.testing.assert_frame_equal(a, b)


# ------------------------------------------------------------- the detector
def test_detector_does_not_cry_wolf(suite):
    monitor, _ = suite
    fired = sum(monitor.detect(simulate("none", onset_hours=None, seed=900 + i, hours=20.0)).fired
                for i in range(8))
    assert fired == 0


@pytest.mark.parametrize("fault", [f for f in DISTURBANCES if f != "none"])
def test_detector_catches_every_fault(suite, fault):
    monitor, _ = suite
    alarm = monitor.detect(simulate(fault, seed=77, hours=20.0, onset_hours=8.0))
    assert alarm.fired, f"{fault} went undetected"


# --------------------------------------------------------------- the physics
@pytest.mark.parametrize("fault", [f for f in DISTURBANCES if f != "none"])
def test_physics_never_rules_out_the_truth(suite, fault):
    """The one property the physics checks must have: they may be unhelpful,
    but they must never exclude the thing that actually happened."""
    from faultlab.science.physics import screen

    monitor, _ = suite
    df = simulate(fault, seed=77, hours=20.0, onset_hours=8.0)
    alarm = monitor.detect(df)
    checks = run_checks(df, alarm.onset_hours or 8.0)
    rejected = screen([f for f in DISTURBANCES if f != "none"], checks)
    assert fault not in rejected, f"physics wrongly excluded {fault}: {rejected.get(fault)}"


def test_fouling_is_separated_from_a_feed_change(suite):
    """The two most confusable mechanisms, settled by heat transfer."""
    monitor, _ = suite
    out = {}
    for fault in ("reactor_fouling", "feed_temp_drift"):
        df = simulate(fault, seed=42, hours=20.0, onset_hours=8.0)
        checks = {c.name: c for c in run_checks(df, monitor.detect(df).onset_hours or 8.0)}
        out[fault] = checks["jacket_heat_transfer"].status
    assert out["reactor_fouling"] == "inconsistent"
    assert out["feed_temp_drift"] == "consistent"


# ----------------------------------------------------------------- the guards
@pytest.fixture
def case_and_ctx(suite):
    monitor, baseline = suite
    load_tools()
    observed = simulate("reactor_fouling", seed=1, hours=20.0, onset_hours=8.0)
    case = new_investigation(observed, monitor, baseline,
                             simulator=LocalPlantSimulator(hours=20.0, onset_hours=8.0),
                             corpus=Corpus())
    return case, ToolContext(case=case, actor="agent:investigator")


def test_hypothesis_needs_a_real_quote(case_and_ctx):
    case, ctx = case_and_ctx
    bad = execute_tool("propose_hypothesis", {
        "id": "reactor_fouling", "mechanism": "the jacket fouled",
        "prediction": "heat transfer falls", "kind": "process",
        "source_id": "manual-exchanger", "quote": "a sentence nobody ever wrote",
    }, ctx)
    assert not bad["ok"] and "quote" in bad["error"]["message"].lower()
    assert case.hypotheses == {}


def test_hypothesis_must_be_simulatable(case_and_ctx):
    case, ctx = case_and_ctx
    out = execute_tool("propose_hypothesis", {
        "id": "alien_interference", "mechanism": "something else",
        "prediction": "who knows", "kind": "process",
        "source_id": "unit-manual", "quote": "The unit is a cooled continuous stirred-tank reactor",
    }, ctx)
    assert not out["ok"] and "simulator" in out["error"]["message"].lower()


def test_cannot_conclude_without_an_experiment(case_and_ctx):
    case, ctx = case_and_ctx
    passage = case.corpus.search("fouling heat transfer", k=1)[0]
    execute_tool("propose_hypothesis", {
        "id": "reactor_fouling", "mechanism": "the jacket fouled",
        "prediction": "heat transfer falls", "kind": "process",
        "source_id": passage.doc_id, "quote": passage.text[:120],
    }, ctx)
    out = execute_tool("conclude", {
        "hypothesis_id": "reactor_fouling", "reasoning": "it looks right",
        "confidence": "high",
    }, ctx)
    assert not out["ok"] and "tested" in out["error"]["message"].lower()
    assert case.conclusion is None


def test_plant_changes_need_operator_approval(case_and_ctx):
    case, ctx = case_and_ctx
    denied = execute_tool("probe_plant", {"variable": "sp_reactor_temp", "delta": -1.0}, ctx)
    assert not denied["ok"]
    assert denied["error"]["code"] == "approval_required"

    ctx.grant("probe_plant")
    allowed = execute_tool("probe_plant", {"variable": "sp_reactor_temp", "delta": -1.0}, ctx)
    assert allowed["ok"]


def test_every_call_is_audited(case_and_ctx):
    _, ctx = case_and_ctx
    execute_tool("get_alarm", {}, ctx)
    execute_tool("probe_plant", {}, ctx)                 # denied
    execute_tool("no_such_tool", {}, ctx)                # unknown
    outcomes = [r.outcome for r in ctx.audit_log]
    assert outcomes == ["ok", "denied", "invalid"]


# ------------------------------------------------------------- the whole loop
@pytest.mark.parametrize("fault", ["reactor_fouling", "reactor_temp_sensor_bias", "feed_a_loss"])
def test_end_to_end_finds_the_cause(suite, fault):
    monitor, baseline = suite
    observed = simulate(fault, seed=123, hours=20.0, onset_hours=8.0)
    case = investigate(observed, monitor, baseline, mode="scripted",
                       simulator=LocalPlantSimulator(hours=20.0, onset_hours=8.0),
                       truth=fault)
    assert case.conclusion is not None
    assert case.conclusion["hypothesis_id"] == fault
    assert case.experiments_run >= 1


def test_runs_without_a_model(suite, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("FAULTLAB_LLM", "offline")
    monitor, baseline = suite
    case = investigate(simulate("feed_a_loss", seed=4, hours=20.0, onset_hours=8.0),
                       monitor, baseline, mode="auto",
                       simulator=LocalPlantSimulator(hours=20.0, onset_hours=8.0))
    assert case.conclusion is not None
