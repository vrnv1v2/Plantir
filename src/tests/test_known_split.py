"""The known/unknown split on TEP: what the agent may learn from, and what it may not.

The loader is patched to record every file it is asked for, so these tests
check what was actually opened, not what the code meant to open.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

from faultlab.orchestrator import investigate  # noqa: E402
from faultlab.plant import catalog, tep_dictionary  # noqa: E402
from faultlab.plant.backends import TEP_ROOT, make_simulator  # noqa: E402
from faultlab.science.abstain import calibrate_recorded  # noqa: E402
from faultlab.science.detect import PCAMonitor, recorded_monitor  # noqa: E402

pytestmark = pytest.mark.skipif(not (TEP_ROOT / "manifest.csv").exists(),
                                reason="TEP slice not present; run scripts/fetch_tep.py")

KNOWN = set(tep_dictionary.KNOWN_FAULTS)
NOT_KNOWN = {d for d in tep_dictionary.DISTURBANCES} - KNOWN


@pytest.fixture
def opened(monkeypatch):
    """Every path pandas is asked to read, in order."""
    paths: list[Path] = []
    real = pd.read_parquet

    def spy(path, *a, **kw):
        paths.append(Path(path))
        return real(path, *a, **kw)

    monkeypatch.setattr(pd, "read_parquet", spy)
    return paths


def _fresh():
    # A new simulator has an empty cache, so every load goes through the spy.
    sim = make_simulator("tep")
    monitor, baseline = recorded_monitor(sim)
    return sim, monitor, baseline


def _training_faults(paths) -> set[str]:
    return {p.parent.name for p in paths if p.stem.startswith("train_") and p.parent.name != "normal"}


def test_the_split_is_what_the_design_says():
    assert tep_dictionary.KNOWN_FAULTS == ("idv2", "idv4", "idv6", "idv8", "idv10", "idv12", "idv14")
    assert set(tep_dictionary.UNKNOWN_FAULTS) == {"idv1", "idv5", "idv7", "idv11", "idv13"}
    assert set(tep_dictionary.EXCLUDED) == {"idv3", "idv9", "idv15"}
    groups = [KNOWN, set(tep_dictionary.UNKNOWN_FAULTS), set(tep_dictionary.UNDISCLOSED),
              set(tep_dictionary.EXCLUDED)]
    assert sum(len(g) for g in groups) == 20 and len(set().union(*groups)) == 20


def test_catalogue_lists_only_known_faults():
    assert {m["id"] for m in catalog.mechanisms("tep")} == KNOWN
    # Describing a fault is not listing it: the page still needs IDV 11's label.
    assert catalog.mechanism("tep", "idv11")["label"].startswith("Reactor cooling water")


def test_library_refuses_every_fault_that_is_not_known():
    sim = make_simulator("tep")
    assert set(sim.mechanisms) == KNOWN | {"none"}
    for f in sorted(NOT_KNOWN):
        with pytest.raises(PermissionError):
            sim.runs(f)
        with pytest.raises(PermissionError):
            sim.run(f)
        with pytest.raises(PermissionError):
            sim.load(f, 1)
    assert len(sim.runs("idv4")) == 20


def test_calibration_opens_only_known_training_runs(opened):
    sim, monitor, baseline = _fresh()
    opened.clear()
    calibrate_recorded(sim, monitor, baseline, list(sim.known), runs_per_fault=1)
    assert _training_faults(opened) <= KNOWN
    assert not any(p.stem.startswith("test_") for p in opened)


@pytest.mark.parametrize("fault", ["idv11", "idv17", "idv4"])
def test_a_case_opens_its_testing_run_and_known_training_runs_only(opened, fault):
    sim, monitor, baseline = _fresh()
    opened.clear()
    observed = sim.load_case(fault, 1)
    assert opened[0].stem.startswith("test_")
    # The agent gets the readings and nothing that would give the answer away.
    assert observed.attrs == {} and observed.shape[1] == 52
    investigate(observed, monitor, baseline, mode="scripted", simulator=sim)
    assert _training_faults(opened) <= KNOWN
    assert [p for p in opened if p.stem.startswith("test_")] == [opened[0]]


def test_cases_come_only_from_testing_runs(opened):
    sim = make_simulator("tep")
    for f in ("idv1", "idv4", "idv17"):
        sim.load_case(f, 2)
    assert opened and all(p.stem.startswith("test_") for p in opened)


def test_an_eval_run_never_opens_hidden_training_runs(opened):
    import run as evals

    df, notes = evals.run_even_suite(quick=True)
    assert _training_faults(opened) <= KNOWN
    case_faults = {p.parent.name for p in opened if p.stem.startswith("test_")}
    assert case_faults == KNOWN | set(tep_dictionary.UNKNOWN_FAULTS)
    assert set(notes["candidates"]) <= KNOWN
    assert set(df["method"]) >= {"random", "nearest-signature", "faultlab"}
    # The unknown condition can only be won by abstaining.
    unknown = df[df["condition"] == "unknown"]
    assert (unknown["correct"] == (unknown["predicted"] == evals.ABSTAIN)).all()
    assert not df[df["condition"] == "known"]["truth_ruled_out"].any()
