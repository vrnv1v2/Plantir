"""The dynamic PCA alarm: what it is fitted on, where its limits come from, what it returns."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faultlab.plant.backends import TEP_ROOT, make_simulator  # noqa: E402
from faultlab.plant.model import normal_runs, simulate  # noqa: E402
from faultlab.science.detect import PCAMonitor, recorded_monitor  # noqa: E402

pytestmark = pytest.mark.skipif(not (TEP_ROOT / "manifest.csv").exists(),
                                reason="TEP slice not present; run scripts/fetch_tep.py")


@pytest.fixture(scope="module")
def tep():
    sim = make_simulator("tep")
    monitor, baseline = recorded_monitor(sim)
    return sim, monitor, baseline


def test_fit_and_limits_use_separate_fault_free_training_runs(monkeypatch):
    opened: list[Path] = []
    real = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (opened.append(Path(p)), real(p, *a, **k))[1])
    sim = make_simulator("tep")
    monitor, baseline = recorded_monitor(sim)
    # Only fault-free training runs are read: never a faulty run, never a testing run.
    assert opened and all(p.parent.name == "normal" and p.stem.startswith("train_") for p in opened)
    assert sorted(int(p.stem.split("_")[1]) for p in opened) == list(range(1, 51))
    # Runs 1-40 fit the model (first hour skipped, then 2 rows lost to the lags);
    # runs 41-50 set the limits.
    assert monitor.fit_rows_ == 40 * (500 - 20 - 2)
    assert monitor.threshold_rows_ == 10 * (500 - 20 - 2)
    assert len(baseline) == 40 * 480


def test_limits_are_the_99th_percentile_of_the_held_out_runs(tep):
    sim, monitor, _ = tep
    held = [sim.load("none", r, "train").iloc[20:] for r in range(41, 51)]
    H = np.vstack([monitor._augment(monitor._standardize(f)) for f in held])
    t2, spe = monitor._stats(H)
    assert monitor.t2_limit_ == pytest.approx(np.quantile(t2, 0.99))
    assert monitor.spe_limit_ == pytest.approx(np.quantile(spe, 0.99))
    # The held-out runs do not shape the model: other held-out runs, same loadings.
    other = PCAMonitor().fit([sim.load("none", r, "train") for r in range(1, 41)], burn_in=20,
                             threshold_runs=[sim.load("none", r, "train") for r in range(41, 46)])
    assert np.allclose(np.abs(other.loadings_), np.abs(monitor.loadings_))


def test_contributions_are_keyed_by_the_52_variables(tep):
    sim, monitor, _ = tep
    alarm = monitor.detect(sim.load_case("idv4", 1))
    assert alarm.fired
    assert set(alarm.contributions.index) == set(monitor.columns_) and len(alarm.contributions) == 52
    assert alarm.contributions.sum() == pytest.approx(1.0)
    # The direction is known: IDV 4 opens the reactor cooling water valve.
    assert len(alarm.deviations) == 52 and alarm.deviations["xmv_10"] > 3


def test_lag_augmentation_drops_rows_without_lags(tep):
    sim, monitor, _ = tep
    df = sim.load_case("idv6", 2)
    alarm = monitor.detect(df)
    assert len(alarm.t2) == len(df) - 2 and alarm.t2.index[0] == df.index[2]
    assert alarm.onset_hours == df.index[alarm.onset_index]
    static, _ = recorded_monitor(sim, lags=0)
    a0 = static.detect(df)
    assert len(a0.t2) == len(df) and len(a0.contributions) == 52
    assert static.loadings_.shape[0] == 52 and monitor.loadings_.shape[0] == 156


def test_variance_sets_the_number_of_components(tep):
    _, monitor, _ = tep
    assert monitor.variance == 0.90
    assert 2 <= monitor.k_ < 156


def test_without_held_out_runs_a_quarter_is_held_out():
    runs = normal_runs(8, hours=20.0)
    monitor = PCAMonitor().fit(runs)
    assert monitor.fit_rows_ == 6 * (len(runs[0]) - 60 - 2)
    assert monitor.threshold_rows_ == 2 * (len(runs[0]) - 60 - 2)
    assert monitor.detect(simulate("reactor_fouling", seed=3, hours=20.0, onset_hours=8.0)).fired


def test_save_and_load(tep, tmp_path):
    sim, monitor, _ = tep
    monitor.save(tmp_path)
    norm = json.loads((tmp_path / "norm.json").read_text())
    assert norm["columns"] == monitor.columns_ and len(norm["mean"]) == 52
    again = PCAMonitor.load(tmp_path / "monitor.pkl")
    df = sim.load_case("idv2", 1)
    assert again.detect(df).onset_index == monitor.detect(df).onset_index
