"""Tests for the Tennessee Eastman lane: the recorded backend and its physics.

They run on the slice committed under data/tep/, so they need no download.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faultlab.orchestrator import investigate  # noqa: E402
from faultlab.plant import tep_dictionary  # noqa: E402
from faultlab.plant.backends import TEP_ROOT, make_simulator  # noqa: E402
from faultlab.science.detect import PCAMonitor, recorded_monitor  # noqa: E402
from faultlab.science.physics import CHECKS, TEP_CHECKS, run_checks, screen  # noqa: E402

pytestmark = pytest.mark.skipif(not (TEP_ROOT / "manifest.csv").exists(),
                                reason="TEP slice not present; run scripts/fetch_tep.py")


@pytest.fixture(scope="module")
def tep():
    sim = make_simulator("tep")
    monitor, baseline = recorded_monitor(sim)
    return sim, monitor, baseline


def _onset(monitor, df):
    # The same onset the investigation itself would use, never the true one.
    alarm = monitor.detect(df)
    return alarm.onset_hours if alarm.fired else float(df.index[len(df) // 3])


# ------------------------------------------------------------ the dictionary
def test_dictionary_covers_every_column(tep):
    sim, _, _ = tep
    df = sim.load("idv1", 1, "test")
    assert set(df.columns) == set(tep_dictionary.VARIABLES)
    assert len(tep_dictionary.VARIABLES) == 52
    assert tep_dictionary.UNDETECTABLE == ["idv3", "idv9", "idv15"]
    assert tep_dictionary.UNDISCLOSED == [f"idv{k}" for k in range(16, 21)]


# ------------------------------------------------------- the recorded backend
def test_recorded_run_is_aligned_to_the_requested_onset(tep):
    sim, _, _ = tep
    raw = sim.load("idv4", 1)                       # training run, fault at 1 h
    assert raw.attrs["onset_hours"] == 1.0 and raw.index[0] == 0.0

    shifted = sim.run("idv4", seed=0, onset_hours=8.35)
    assert shifted.attrs["onset_hours"] == pytest.approx(8.35)
    assert shifted.attrs["pre_fault_hours"] == pytest.approx(1.0)
    assert shifted.index[0] == pytest.approx(7.35)
    # Same samples, only re-timed.
    assert (shifted.to_numpy() == raw.to_numpy()).all()
    # The pre-fault window the comparator will use is the hour that exists.
    pre = shifted.loc[(shifted.index >= 8.35 - 4.0) & (shifted.index < 8.35)]
    assert len(pre) == 20


def test_library_and_observations_do_not_overlap(tep):
    sim, _, _ = tep
    assert sim.runs("idv2") == list(range(1, 21))            # training: the library
    assert sim.runs("idv1", "test") == list(range(1, 11))     # testing: the observations
    assert sim.load("idv1", 1, "test").attrs["onset_hours"] == 8.0
    with pytest.raises(PermissionError):                      # idv1 is not a known fault
        sim.runs("idv1")
    assert "normal" not in sim.mechanisms and "none" in sim.mechanisms


# ------------------------------------------------------------------ physics
def test_cstr_checks_never_run_on_tep_columns(tep):
    sim, monitor, _ = tep
    df = sim.load("idv4", 1, "test")
    names = {c.name for c in run_checks(df, _onset(monitor, df), plant="tep")}
    assert names == {"reactor_cooling_circuit", "condenser_cooling_circuit",
                     "reactor_cooling_step_settles"}
    assert len(run_checks(df, 8.0, plant="tep")) == len(TEP_CHECKS)
    assert run_checks(df, 8.0, plant="unknown-plant") == []
    assert len(CHECKS) == 5


@pytest.mark.parametrize("fault", tep_dictionary.SCORED)
def test_tep_physics_never_rules_out_the_truth(tep, fault):
    """Invariant 4 on real data: across every committed testing run of IDV 1-15."""
    sim, monitor, _ = tep
    candidates = list(tep_dictionary.DISTURBANCES)
    for run in sim.runs(fault, "test"):
        df = sim.load(fault, run, "test")
        rejected = screen(candidates, run_checks(df, _onset(monitor, df), plant="tep"))
        assert fault not in rejected, f"physics wrongly excluded {fault} on run {run}: {rejected[fault]}"


# ---------------------------------------------------------------- the loop
def test_tep_end_to_end_says_it_compared_recordings(tep):
    sim, monitor, baseline = tep
    case = investigate(sim.load("idv4", 3, "test"), monitor, baseline, mode="scripted",
                       simulator=sim, truth="idv4")
    assert case.plant == "tep"
    assert case.conclusion is not None and case.conclusion["hypothesis_id"] == "idv4"
    exp = [e for e in case.notebook if e.step == "experiment"]
    assert exp and all("recorded run" in e.text and "no new simulation" in e.text for e in exp)
    ok = [r for r in case.audit_log if r.tool == "run_experiment" and r.outcome == "ok"]
    assert len(ok) == case.experiments_run
