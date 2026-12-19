"""The alarm: a dynamic PCA monitor, the method plants already use.

This is deliberately the industry baseline, not something clever. It answers two
questions and no more: has the plant left normal operation, and which readings
are responsible. Everything downstream treats its output as a starting point for
an investigation, never as a diagnosis.

    monitor = PCAMonitor().fit(normal_runs)
    alarm   = monitor.detect(observed)

Dynamic. Each sample is augmented with the same readings `lags` samples earlier
(default 2), so the model learns how the plant normally moves from one sample to
the next, not only where it sits. A fault that breaks the dynamics without
moving a mean shows up in the residual. `lags=0` is the static monitor, kept for
comparison (`scripts/check_monitor.py`).

Fit and thresholds come from different runs. The PCA and the standardisation
are fitted on one set of fault-free runs; the T-squared and SPE limits are the
99th percentiles on a second, held-out set. On TEP that is training runs 1-40
and 41-50 (`recorded_monitor`). A limit set on the data the model was fitted to
is too tight on new data, and the monitor would cry wolf. No faulty or testing
run is ever used for either.
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from faultlab.plant.dictionary import describe

MODELS = Path(__file__).resolve().parents[2] / "models"
log = logging.getLogger(__name__)


@dataclass
class Alarm:
    fired: bool
    onset_index: int | None          # row of the observation where the alarm first held (the alarm step)
    onset_hours: float | None
    t2: pd.Series                    # indexed by the rows that have all their lags
    spe: pd.Series
    t2_limit: float
    spe_limit: float
    contributions: pd.Series = field(default_factory=pd.Series)  # variable -> share, lags summed
    deviations: pd.Series = field(default_factory=pd.Series)     # variable -> signed sigma at the alarm

    def top_variables(self, n: int = 5) -> list[tuple[str, float]]:
        return list(self.contributions.sort_values(ascending=False).head(n).items())

    def summary(self) -> str:
        if not self.fired:
            return "No alarm: the plant stayed inside normal operation."
        when = f"{self.onset_hours:.2f} h" if self.onset_hours is not None else "unknown"
        tops = ", ".join(f"{describe(k)} {v:.0%}" + (f" ({self.deviations[k]:+.1f} sigma)"
                                                      if k in self.deviations else "")
                         for k, v in self.top_variables(5))
        return f"Alarm at {when}. Largest contributions: {tops}."


class PCAMonitor:
    """Hotelling's T-squared and squared prediction error on a PCA of lagged normal data."""

    def __init__(self, n_components: int | None = None, variance: float = 0.90,
                 confidence: float = 0.99, persistence: int = 3, lags: int = 2):
        self.n_components = n_components
        self.variance = variance
        self.confidence = confidence
        self.persistence = persistence  # consecutive new samples over a limit before alarming
        self.lags = lags
        self.columns_: list[str] = []
        self.mean_: np.ndarray | None = None    # per original variable
        self.scale_: np.ndarray | None = None
        self.loadings_: np.ndarray | None = None
        self.eigenvalues_: np.ndarray | None = None
        self.k_: int = 0
        self.t2_limit_: float = np.inf
        self.spe_limit_: float = np.inf
        self.fit_rows_: int = 0
        self.threshold_rows_: int = 0

    # ------------------------------------------------------------------ fit
    def fit(self, normal: list[pd.DataFrame] | pd.DataFrame, burn_in: int = 60,
            threshold_runs: list[pd.DataFrame] | None = None) -> "PCAMonitor":
        """Fit on `normal`; set the limits on `threshold_runs`.

        Without `threshold_runs` the last quarter of `normal` is held out for the
        limits (the last quarter of the rows, if `normal` is one frame), so a
        limit is never set on data the model was fitted to.
        """
        frames = [normal] if isinstance(normal, pd.DataFrame) else list(normal)
        if threshold_runs is None:
            if len(frames) >= 2:
                cut = len(frames) - max(1, len(frames) // 4)
                frames, threshold_runs = frames[:cut], frames[cut:]
            else:
                body = frames[0].iloc[burn_in:]
                cut = int(len(body) * 0.75)
                frames, threshold_runs, burn_in = [body.iloc[:cut]], [body.iloc[cut:]], 0
        fit_frames = [f.iloc[burn_in:] for f in frames]
        held_out = [f.iloc[burn_in:] for f in threshold_runs]

        X = pd.concat(fit_frames, ignore_index=True)
        self.columns_ = list(X.columns)
        self.mean_ = X.to_numpy().mean(axis=0)
        self.scale_ = X.to_numpy().std(axis=0)
        self.scale_[self.scale_ < 1e-9] = 1.0

        Z = np.vstack([self._augment(self._standardize(f)) for f in fit_frames])
        self.fit_rows_ = len(Z)
        # SVD rather than a covariance eigendecomposition: better conditioned.
        # Lagged copies are standardised with the same mean and scale, so their
        # columns are centred only approximately; centre the stack exactly.
        self._centre = Z.mean(axis=0)
        Zc = Z - self._centre
        _, sv, vt = np.linalg.svd(Zc, full_matrices=False)
        eig = (sv ** 2) / max(len(Zc) - 1, 1)
        if self.n_components is None:
            share = np.cumsum(eig) / eig.sum()
            k = int(np.searchsorted(share, self.variance) + 1)
            k = max(2, min(k, len(eig) - 1))
        else:
            k = self.n_components
        self.k_ = k
        log.info("PCA monitor: lags=%d, %d of %d components (%.0f%% of variance)",
                 self.lags, k, len(eig), 100 * float(np.cumsum(eig)[k - 1] / eig.sum()))
        self.loadings_ = vt[:k].T
        self.eigenvalues_ = np.maximum(eig[:k], 1e-12)

        # Empirical limits on held-out normal runs: the chi-squared
        # approximation assumes Gaussian, independent residuals, and these are neither.
        H = np.vstack([self._augment(self._standardize(f)) for f in held_out])
        self.threshold_rows_ = len(H)
        t2, spe = self._stats(H)
        self.t2_limit_ = float(np.quantile(t2, self.confidence))
        self.spe_limit_ = float(np.quantile(spe, self.confidence))
        return self

    # --------------------------------------------------------------- detect
    def detect(self, observed: pd.DataFrame) -> Alarm:
        Zb = self._standardize(observed)
        Z = self._augment(Zb)
        t2, spe = self._stats(Z)
        idx = observed.index[self.lags:]
        t2 = pd.Series(t2, index=idx)
        spe = pd.Series(spe, index=idx)

        over = (t2 > self.t2_limit_) | (spe > self.spe_limit_)
        # One bad sample sits in `lags + 1` consecutive lagged rows, so "three
        # samples in a row" must mean three *new* samples: persistence + lags rows.
        # Requiring only `persistence` rows let single spikes alarm 40% of normal
        # TEP testing runs before their fault (scripts/check_monitor.py).
        first = _first_run(over.to_numpy(), self.persistence + self.lags)
        onset = None if first is None else first + self.lags   # back to a row of `observed`
        contributions = pd.Series(dtype=float)
        deviations = pd.Series(dtype=float)
        if first is not None:
            contributions = self._contributions(Z, start=first)
            # The samples that tripped the alarm, averaged: one sample is noisy.
            seg = Zb[onset:onset + self.persistence]
            deviations = pd.Series(seg.mean(axis=0), index=self.columns_)

        return Alarm(
            fired=onset is not None,
            onset_index=onset,
            onset_hours=float(observed.index[onset]) if onset is not None else None,
            t2=t2, spe=spe,
            t2_limit=self.t2_limit_, spe_limit=self.spe_limit_,
            contributions=contributions, deviations=deviations,
        )

    # ------------------------------------------------------------- persist
    @property
    def norm(self) -> dict:
        """The standardisation, per original variable: what the evidence window uses."""
        return {"columns": list(self.columns_), "mean": [float(x) for x in self.mean_],
                "std": [float(x) for x in self.scale_]}

    def save(self, folder: str | Path = MODELS) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "norm.json").write_text(json.dumps(self.norm, indent=1), encoding="utf-8")
        with open(folder / "monitor.pkl", "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path = MODELS / "monitor.pkl") -> "PCAMonitor":
        # Only ever our own file, written by `save`.
        with open(path, "rb") as fh:
            return pickle.load(fh)

    # ----------------------------------------------------------- internals
    def _standardize(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.columns_ if c not in df.columns]
        if missing:
            raise ValueError(f"observation is missing columns: {missing}")
        return (df[self.columns_].to_numpy() - self.mean_) / self.scale_

    def _augment(self, Z: np.ndarray) -> np.ndarray:
        """Each row beside its `lags` predecessors; rows without them are dropped."""
        L = self.lags
        if L == 0:
            return Z
        n = len(Z)
        if n <= L:
            return np.empty((0, Z.shape[1] * (L + 1)))
        return np.hstack([Z[L - j: n - j] for j in range(L + 1)])

    def _stats(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        P = self.loadings_
        Zc = Z - self._centre
        scores = Zc @ P
        t2 = np.sum((scores ** 2) / self.eigenvalues_, axis=1)
        residual = Zc - scores @ P.T
        spe = np.sum(residual ** 2, axis=1)
        return t2, spe

    def _contributions(self, Z: np.ndarray, start: int, window: int = 40) -> pd.Series:
        """Share of the deviation each variable is responsible for, after onset.

        Combines the T-squared contribution (the variable's weight in the
        out-of-control scores) with its residual, which is what catches a fault
        that breaks the normal correlation structure rather than moving a mean.
        Computed per lagged column, then summed over each variable's lags, so
        the keys are the plant's own variable names.
        """
        seg = Z[start:start + window] if window else Z[start:]
        if len(seg) == 0:
            return pd.Series(dtype=float)
        P = self.loadings_
        seg = seg - self._centre
        scores = seg @ P
        weighted = (scores / self.eigenvalues_) @ P.T
        t2_contrib = np.abs(weighted * seg).mean(axis=0)
        residual = seg - scores @ P.T
        spe_contrib = (residual ** 2).mean(axis=0)

        total = t2_contrib / max(t2_contrib.sum(), 1e-12) + spe_contrib / max(spe_contrib.sum(), 1e-12)
        per_var = total.reshape(self.lags + 1, len(self.columns_)).sum(axis=0)
        share = per_var / max(per_var.sum(), 1e-12)
        return pd.Series(share, index=self.columns_).sort_values(ascending=False)


def recorded_monitor(simulator, lags: int = 2, fit_runs=range(1, 41), threshold_runs=range(41, 51),
                     burn_in: int = 20, **kwargs) -> tuple[PCAMonitor, pd.DataFrame]:
    """The TEP monitor: fitted on fault-free training runs 1-40, limits from 41-50.

    `burn_in` skips each run's first hour (20 samples), while the controllers
    settle. Returns the monitor and the fitting data, which is also the
    baseline that sets the noise scale everywhere else.
    """
    have = set(simulator.runs("none", "train"))
    fit = [simulator.load("none", r, "train") for r in fit_runs if r in have]
    held = [simulator.load("none", r, "train") for r in threshold_runs if r in have]
    monitor = PCAMonitor(lags=lags, **kwargs).fit(fit, burn_in=burn_in, threshold_runs=held)
    baseline = pd.concat([f.iloc[burn_in:] for f in fit], ignore_index=True)
    return monitor, baseline


def _first_run(flags: np.ndarray, k: int) -> int | None:
    """Index where `k` consecutive True values first begin."""
    if k <= 1:
        hits = np.flatnonzero(flags)
        return int(hits[0]) if hits.size else None
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= k:
            return i - k + 1
    return None
