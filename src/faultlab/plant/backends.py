"""Where experiments actually run.

Everything above this file asks one question: "if this mechanism were the cause,
what would the instruments have shown?" A backend answers it. Swapping the
in-repo plant for the real Tennessee Eastman simulator means implementing `run`
and nothing else.

    local     the CSTR in `model.py`. Default. No downloads, runs in milliseconds.
    recorded  a library of pre-computed runs on disk, keyed by mechanism. Used
              for the Rieth Tennessee Eastman data (`data/tep/`), where you
              cannot start a new simulation but you do have many recorded ones.
              An experiment here is a comparison, not a simulation.
    tep2py    the original Fortran Tennessee Eastman simulator, if installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pandas as pd

from faultlab.plant import model

TEP_ROOT = Path(__file__).resolve().parents[2] / "data" / "tep"


class Simulator(Protocol):
    name: str
    mechanisms: list[str]

    def run(self, mechanism: str, *, seed: int = 0, hours: float = 24.0,
            onset_hours: float | None = 8.0, **params) -> pd.DataFrame: ...


class LocalPlantSimulator:
    """The CSTR in `model.py`. Fast enough to run dozens of experiments live."""

    name = "local"
    plant = "cstr"
    recorded = False

    def __init__(self, hours: float = 24.0, onset_hours: float = 8.0):
        self.hours = hours
        self.onset_hours = onset_hours
        self.mechanisms = [k for k in model.DISTURBANCES if k != "none"] + ["none"]
        self.calls = 0

    def run(self, mechanism: str, *, seed: int = 0, hours: float | None = None,
            onset_hours: float | None = None, **params) -> pd.DataFrame:
        self.calls += 1
        hours = hours if hours is not None else self.hours
        onset = self.onset_hours if onset_hours is None else onset_hours
        if mechanism == "none":
            onset = None
        # An experiment may ask to watch for longer or to nudge a setpoint.
        extra = float(params.get("extra_hours", 0.0) or 0.0)
        p = model.PlantParams()
        if params.get("variable") == "sp_reactor_temp":
            p.sp_reactor_temp += float(params.get("delta", 0.0))
        return model.simulate(
            mechanism, hours=hours + extra, onset_hours=onset, seed=seed,
            params=p, magnitude=float(params.get("magnitude", 1.0)), fix=params.get("fix"),
        )


class RecordedSimulator:
    """A library of trajectories already on disk, one folder per mechanism.

    This is the lane for the Rieth Tennessee Eastman data. It cannot start a new
    simulation: asking it "what would IDV 4 look like?" returns a run that was
    recorded under IDV 4, not a fresh one. So an "experiment" on this backend is
    a comparison of the observation against recorded runs of that fault, and
    every report that uses it says so.

    Layout (written by `scripts/fetch_tep.py`):

        root/manifest.csv                   mechanism, split, run, onset_hours, path
        root/normal/train_<run>.parquet     fault-free runs
        root/<mechanism>/<split>_<run>.parquet

    Alignment. Each recorded run starts its fault at a fixed time (1 h into a
    training run, 8 h into a testing run). `run()` shifts the run's time index
    so that its fault starts exactly at the `onset_hours` the investigation asks
    for, which is what the comparator assumes of any simulator.

    The short pre-fault window. Training runs, the library hypotheses are scored
    against, have only 1 h (20 samples) of normal operation before the fault,
    against the 4 h the comparator would like. After the shift that hour sits
    immediately before `onset_hours`, and the comparator uses what is there; the
    pre-fault mean is then noisier (about 0.2 sigma) but unbiased. The frame
    carries `attrs["pre_fault_hours"]` so a caller can see this rather than
    discover it. Nothing is padded or invented to fill the gap.

    Known faults. The library serves training runs of the `known` faults only
    (on TEP, `tep_dictionary.KNOWN_FAULTS`) and raises for any other, so a fault
    the agent is meant to meet unseen cannot leak in through its training runs.
    Cases come from testing runs, through `load_case`, which hands over the
    readings and nothing else.
    """

    name = "recorded"
    recorded = True

    def __init__(self, root: str | Path, plant: str = "tep", library_split: str = "train",
                 known: tuple[str, ...] | None = None):
        self.root = Path(root)
        self.plant = plant
        self.library_split = library_split
        self.calls = 0
        self._cache: dict[Path, pd.DataFrame] = {}
        manifest = self.root / "manifest.csv"
        if manifest.exists():
            self.manifest = pd.read_csv(manifest)
        else:
            # A bare folder of runs with no manifest: infer what we can.
            rows = []
            for path in sorted(self.root.glob("*/*.parquet")) + sorted(self.root.glob("*/*.csv")):
                split, _, run = path.stem.rpartition("_")
                rows.append({"mechanism": path.parent.name, "split": split or "train",
                             "run": int(run) if run.isdigit() else 0, "onset_hours": None,
                             "path": path.relative_to(self.root).as_posix()})
            self.manifest = pd.DataFrame(rows, columns=["mechanism", "split", "run", "onset_hours", "path"])
        faults = sorted(set(self.manifest["mechanism"]) - {"normal"}, key=_natural)
        if known is None and plant == "tep":
            from faultlab.plant.tep_dictionary import KNOWN_FAULTS
            known = KNOWN_FAULTS
        self.known = tuple(faults) if known is None else tuple(known)
        self.mechanisms = [f for f in faults if f in self.known] + ["none"]

    def _guard(self, mechanism: str, split: str) -> None:
        # Testing runs are cases and may be of any fault; every other split is
        # learning material and is limited to the known faults.
        if split != "test" and mechanism not in ("none", "normal") and mechanism not in self.known:
            raise PermissionError(
                f"{mechanism!r} is not a known fault, so its {split} runs are not part of the "
                "library. Known: " + ", ".join(self.known))

    # ------------------------------------------------------------- library
    def runs(self, mechanism: str, split: str | None = None) -> list[int]:
        """Run ids recorded for a mechanism in one split (default: the library)."""
        folder = "normal" if mechanism == "none" else mechanism
        split = split or self.library_split
        self._guard(mechanism, split)
        m = self.manifest
        return sorted(int(r) for r in m[(m["mechanism"] == folder) & (m["split"] == split)]["run"])

    def load(self, mechanism: str, run: int, split: str | None = None) -> pd.DataFrame:
        """One recorded run, exactly as recorded: time from the start of the run."""
        folder = "normal" if mechanism == "none" else mechanism
        split = split or self.library_split
        self._guard(mechanism, split)
        m = self.manifest
        row = m[(m["mechanism"] == folder) & (m["split"] == split) & (m["run"] == run)]
        if row.empty:
            raise FileNotFoundError(f"no recorded {split} run {run} for {mechanism!r} under {self.root}")
        path = self.root / row["path"].iat[0]
        if path not in self._cache:
            df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, index_col=0)
            self._cache[path] = df.astype("float64")
        df = self._cache[path].copy()
        onset = row["onset_hours"].iat[0]
        df.attrs.update({
            "disturbance": mechanism, "split": split, "run": int(run), "source": str(path),
            "onset_hours": None if pd.isna(onset) else float(onset), "recorded": True,
        })
        return df

    def load_case(self, fault: str, run: int) -> pd.DataFrame:
        """A testing run as a case: the 52 readings on a time index, nothing else.

        `load` records the fault, file and onset in `attrs`; a case must not
        carry them, or the answer would travel with the question.
        """
        df = self.load(fault, run, "test")
        out = pd.DataFrame(df.to_numpy(copy=True), index=df.index.copy(), columns=list(df.columns))
        out.attrs = {}
        return out

    def normal_runs(self) -> list[pd.DataFrame]:
        return [self.load("none", r, "train") for r in self.runs("none", "train")]

    # ----------------------------------------------------------------- run
    def run(self, mechanism: str, *, seed: int = 0, hours: float | None = None,
            onset_hours: float | None = 8.0, split: str | None = None, **params) -> pd.DataFrame:
        """A recorded run of `mechanism`, re-timed so its fault starts at `onset_hours`.

        `seed` picks which recorded run (modulo how many there are). Parameters a
        simulator would honour, such as magnitude or a setpoint nudge, cannot be
        honoured by a recording and are ignored.
        """
        self.calls += 1
        ids = self.runs(mechanism, split)
        if not ids:
            raise FileNotFoundError(f"no recorded runs for {mechanism!r} under {self.root}")
        df = self.load(mechanism, ids[seed % len(ids)], split)
        recorded_onset = df.attrs.get("onset_hours")
        if mechanism != "none" and onset_hours is not None and recorded_onset is not None:
            df.index = (df.index + (onset_hours - recorded_onset)).round(6)
            df.index.name = "hours_elapsed"
            df.attrs["onset_hours"] = float(onset_hours)
            df.attrs["shifted_by_hours"] = float(onset_hours - recorded_onset)
            df.attrs["pre_fault_hours"] = float(recorded_onset)
        if hours is not None:
            df = df.loc[df.index <= hours + float(params.get("extra_hours", 0.0) or 0.0)]
        return df


def _natural(name: str):
    import re
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


class Tep2PySimulator:
    """The original Tennessee Eastman Fortran simulator, via the tep2py wrapper.

    Not implemented here: install tep2py, then map FaultLab mechanism names onto
    TEP's IDV indices and return a frame whose columns match the detector's.
    Keeping the shape of the class in the repository makes the swap a small,
    obvious piece of work rather than a redesign.
    """

    name = "tep2py"
    plant = "tep"
    recorded = False

    def __init__(self) -> None:
        try:
            import tep2py  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "tep2py is not installed. `pip install git+https://github.com/camaramm/tep2py` "
                "(needs a Fortran compiler), or stay on the local backend."
            ) from exc
        self.mechanisms = [f"idv{i}" for i in range(1, 21)]
        self.calls = 0

    def run(self, mechanism: str, *, seed: int = 0, hours: float = 24.0,
            onset_hours: float | None = 8.0, **params) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError(
            "Map FaultLab mechanisms onto TEP IDV indices here and return a frame "
            "with the same columns the detector was fitted on."
        )


def make_simulator(kind: str = "local", **kwargs) -> Simulator:
    if kind == "local":
        return LocalPlantSimulator(**kwargs)
    if kind == "recorded":
        return RecordedSimulator(**kwargs)
    if kind == "tep":
        from faultlab.plant.tep_dictionary import known_faults
        split = kwargs.pop("split", None)
        kwargs.setdefault("known", known_faults(split))
        return RecordedSimulator(kwargs.pop("root", TEP_ROOT), plant="tep", **kwargs)
    if kind == "tep2py":
        return Tep2PySimulator()
    raise ValueError(f"unknown simulator backend {kind!r}")
