"""The evidence window: the same hour around the alarm, whatever comes after it."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faultlab.plant.backends import TEP_ROOT, make_simulator  # noqa: E402
from faultlab.science.compare import Comparator  # noqa: E402
from faultlab.science.detect import recorded_monitor  # noqa: E402
from faultlab.science.evidence import alarm_step_after, default_norm, evidence  # noqa: E402

pytestmark = pytest.mark.skipif(not (TEP_ROOT / "manifest.csv").exists(),
                                reason="TEP slice not present; run scripts/fetch_tep.py")


@pytest.fixture(scope="module")
def tep():
    sim = make_simulator("tep")
    monitor, baseline = recorded_monitor(sim)
    return sim, monitor, baseline


def test_window_is_twenty_rows_around_the_alarm(tep):
    sim, monitor, _ = tep
    df = sim.load_case("idv4", 1)
    step = monitor.detect(df).onset_index
    ev = evidence(df, step, norm=monitor.norm)
    assert len(ev["rows"]) == 20 and not ev["truncated"]
    assert ev["rows"].index[5] == df.index[step]
    assert ev["rows"].shape[1] == 52 and ev["features"].shape == (52, 4)
    # Standardised with the monitor's normal-operation mean and std.
    k = "xmeas_9"
    i = monitor.columns_.index(k)
    expect = (df[k].iloc[step - 5:step + 15] - monitor.mean_[i]) / monitor.scale_[i]
    assert np.allclose(ev["rows"][k], expect)


def test_rows_after_the_window_change_nothing(tep):
    sim, monitor, _ = tep
    df = sim.load_case("idv6", 3)
    step = monitor.detect(df).onset_index
    full = evidence(df, step, norm=monitor.norm)
    cut = evidence(df.iloc[:step + 15], step, norm=monitor.norm)
    pd.testing.assert_frame_equal(full["rows"], cut["rows"])
    pd.testing.assert_frame_equal(full["features"], cut["features"])
    assert not cut["truncated"]


def test_a_run_that_ends_early_is_marked_truncated(tep):
    sim, monitor, _ = tep
    df = sim.load_case("idv4", 1)
    step = monitor.detect(df).onset_index
    ev = evidence(df.iloc[:step + 8], step, norm=monitor.norm)
    assert ev["truncated"] and len(ev["rows"]) == 13


def test_features_of_a_straight_line():
    idx = pd.Index(np.arange(20) * 0.05, name="hours_elapsed")
    df = pd.DataFrame({"a": 2.0 * idx.to_numpy() + 1.0, "b": np.ones(20)}, index=idx)
    norm = {"columns": ["a", "b"], "mean": [1.0, 0.0], "std": [1.0, 2.0]}
    f = evidence(df, 5, norm=norm)["features"]
    assert f.at["a", "slope"] == pytest.approx(2.0)          # sigma per hour
    assert f.at["a", "delta"] == pytest.approx(2.0 * 0.95)
    assert f.at["b", "mean"] == pytest.approx(0.5) and f.at["b", "std"] == pytest.approx(0.0)


def test_norm_json_matches_the_monitor(tep):
    _, monitor, _ = tep
    norm = default_norm()
    assert norm["columns"] == monitor.columns_
    assert np.allclose(norm["mean"], monitor.mean_) and np.allclose(norm["std"], monitor.scale_)


def test_a_recorded_run_is_cut_at_its_own_alarm(tep):
    sim, monitor, _ = tep
    df = sim.load("idv2", 4)                               # training run: fault at 1 h
    step = alarm_step_after(monitor, df, not_before_hours=df.attrs["onset_hours"])
    assert step is not None and df.index[step] >= 1.0
    # The comparison with a recorded run does not depend on when its fault
    # started relative to the case: only on the run's own alarm.
    comp = Comparator(pd.concat([sim.load("none", r, "train").iloc[20:] for r in range(1, 41)]),
                      monitor=monitor)
    case = sim.load_case("idv2", 1)
    a = comp.fit("idv2", sim.run("idv2", seed=3, onset_hours=8.0), case, 8.0)
    b = comp.fit("idv2", sim.run("idv2", seed=3, onset_hours=8.0).iloc[:400], case, 8.0)
    assert a.rmse_sigma == pytest.approx(b.rmse_sigma)


def test_llm_alone_sees_the_window_and_may_only_name_known_faults():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
    import run as evals
    from faultlab.llm.provider import MockProvider

    suite = evals.Suite.build(plant="tep", split="even")
    case = suite.simulator.load_case("idv11", 1)
    allowed = suite.candidates
    model = MockProvider(replies=['{"answer": "none"}', '{"answer": "idv11"}', '{"answer": "idv4"}'])
    said = [evals.method_llm(suite, case, "idv11", allowed, model).predicted for _ in range(3)]
    assert said == [evals.ABSTAIN, None, "idv4"]           # idv11 is not a known fault
    prompt = model.calls[0]
    assert "over the hour around the alarm" in prompt and "idv11" not in prompt
    assert all(f in prompt for f in allowed)
