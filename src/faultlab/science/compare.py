"""Scoring a hypothesis: how well does its simulation reproduce what we saw?

The comparison is deliberately boring and fully deterministic. A model never
decides which hypothesis fits better; this module does, from numbers, and the
model is left to explain the result.

Method. Cut the one-hour evidence window (`science/evidence.py`) out of the
observation around its alarm, and out of each simulated or recorded run around
that run's own alarm. Describe each variable in each window by its mean, spread,
slope and change, in units of normal noise. Compare the two descriptions
variable by variable, and read the result as a Gaussian log-likelihood.
Variables that the detector blamed carry more weight, because a hypothesis that
reproduces every quiet signal and misses the three that moved has not explained
anything.

Spread and slope are there because the mean alone could not tell random
variation (IDV 8, 10-12) or a sticking valve (IDV 14) from a step.

Without a monitor, the comparator falls back to the older method: the mean shift
from before the alarm to the six hours after it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Fit:
    hypothesis_id: str
    log_likelihood: float
    rmse_sigma: float                     # average deviation in units of normal noise
    per_variable: pd.Series               # deviation in sigma, per variable
    worst: list[tuple[str, float]]        # variables this hypothesis fails to reproduce

    def summary(self) -> str:
        bad = ", ".join(f"{k} off by {v:.1f} sigma" for k, v in self.worst[:3])
        return f"{self.hypothesis_id}: {self.rmse_sigma:.2f} sigma average" + (f"; {bad}" if bad else "")


class Comparator:
    """Compares simulated trajectories against an observation."""

    def __init__(self, baseline: pd.DataFrame, weights: pd.Series | None = None,
                 window_hours: float = 6.0, pre_hours: float = 4.0,
                 floor_sigma: float = 1.5, effective_n: float = 3.0, monitor=None):
        """
        Args:
            baseline: concatenated normal-operation data; sets the noise scale.
            weights: per-variable weights, normally the detector's contributions.
            window_hours: how much post-alarm data to compare.
            pre_hours: how much pre-alarm data sets each series' own reference.
            floor_sigma: model-mismatch allowance. Our simulator is not the
                plant, and a likelihood that does not say so will happily report
                certainty in a wrong answer.
            effective_n: independent observations the window is worth, after
                autocorrelation. Deliberately small.
            monitor: the alarm. With it, both sides are compared on their
                evidence windows, each cut at its own alarm.
        """
        self.monitor = monitor
        self._observed_window: tuple[int, dict] | None = None
        self.columns = list(baseline.columns)
        self.sigma = baseline.std()
        self.sigma[self.sigma < 1e-9] = 1.0
        self.window_hours = window_hours
        self.pre_hours = pre_hours
        self.floor_sigma = floor_sigma
        self.effective_n = effective_n
        self.weights = self._prepare_weights(weights)

    def _prepare_weights(self, weights: pd.Series | None) -> pd.Series:
        if weights is None or weights.empty:
            w = pd.Series(1.0, index=self.columns)
        else:
            w = weights.reindex(self.columns).fillna(0.0)
            # Every variable keeps some say, so a hypothesis cannot win by
            # matching only the handful the detector happened to flag.
            w = 0.25 / len(self.columns) + 0.75 * w / max(w.sum(), 1e-12)
        return w / w.sum()

    def fit(self, hypothesis_id: str, simulated: pd.DataFrame, observed: pd.DataFrame,
            onset_hours: float) -> Fit:
        """Compare the *signature* of the fault: how far each measurement moved.

        Comparing trajectories point by point would mostly measure whether the
        simulation and the plant happened to start from the same place and
        whether the fault began at exactly the same minute. Neither is knowable,
        and both swamp the thing we care about. So each series is reduced to the
        shift in each measurement from before the alarm to after it, and the two
        shift vectors are compared. Operating-point offsets and a few minutes of
        timing error drop out; the physics of the fault does not.
        """
        if self.monitor is not None:
            per_var = self._window_distance(simulated, observed, onset_hours)
        else:
            obs_shift = self._shift(observed, onset_hours)
            sim_shift = self._shift(simulated, onset_hours)
            per_var = (obs_shift - sim_shift).abs() / self.sigma[self.columns]
        per_var = per_var.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        # Effective sample size, not raw sample count: the samples inside the
        # window are heavily autocorrelated, and pretending otherwise drives the
        # posterior to certainty after a single experiment.
        var = 1.0 + self.floor_sigma ** 2
        ll = float(-0.5 * self.effective_n * np.sum(
            self.weights.to_numpy() * (per_var.to_numpy() ** 2) / var))

        rmse = float(np.sqrt((self.weights * per_var ** 2).sum()))
        worst = list(per_var.sort_values(ascending=False).head(5).items())
        return Fit(hypothesis_id, ll, rmse, per_var, worst)

    def _window_distance(self, simulated: pd.DataFrame, observed: pd.DataFrame,
                         onset_hours: float) -> pd.Series:
        """Per variable: root mean square difference of the four window features, in sigma."""
        from faultlab.science.evidence import FEATURES, alarm_step_after, evidence

        norm = self.monitor.norm
        if self._observed_window is None or self._observed_window[0] != id(observed):
            # The case's own alarm; its true fault start is never known.
            step = alarm_step_after(self.monitor, observed)
            if step is None:
                step = _row_at(observed, onset_hours)
            self._observed_window = (id(observed), evidence(observed, step, norm=norm))
        obs = self._observed_window[1]["features"]
        # A run under test is known to start its fault at `onset_hours`: an
        # alarm before that is a false alarm and does not anchor its window.
        step = alarm_step_after(self.monitor, simulated, not_before_hours=onset_hours)
        if step is None:
            step = _row_at(simulated, onset_hours)
        sim = evidence(simulated, step, norm=norm)["features"]
        diff = (obs[list(FEATURES)] - sim[list(FEATURES)]).reindex(self.columns).fillna(0.0)
        return np.sqrt((diff ** 2).mean(axis=1))

    def _shift(self, df: pd.DataFrame, onset_hours: float) -> pd.Series:
        """Mean of each measurement after the alarm, minus its mean before."""
        cols = self.columns
        pre = df.loc[(df.index >= max(0.0, onset_hours - self.pre_hours)) & (df.index < onset_hours)]
        post = _window(df, onset_hours, self.window_hours)
        if post.empty:
            post = df.loc[df.index >= onset_hours]
        if post.empty:
            raise ValueError("the window after the alarm is empty")
        if pre.empty:
            pre = df.iloc[: max(len(df) // 8, 2)]
        return post[cols].mean() - pre[cols].mean()


def update_belief(priors: dict[str, float], fits: dict[str, float],
                  temperature: float = 1.0) -> dict[str, float]:
    """Bayes on log-likelihoods, in a numerically safe way.

    `temperature` > 1 flattens the posterior. It exists because our likelihood
    treats samples as independent when they are not, which otherwise drives the
    posterior to 1.0 on the first experiment.
    """
    if not fits:
        return dict(priors)
    keys = list(fits)
    prior = np.array([max(priors.get(k, 1.0), 1e-12) for k in keys])
    ll = np.array([fits[k] for k in keys]) / max(temperature, 1e-6)
    ll = ll - ll.max()
    post = prior * np.exp(ll)
    total = post.sum()
    if total <= 0 or not np.isfinite(total):
        post = prior / prior.sum()
    else:
        post = post / total
    return {k: float(v) for k, v in zip(keys, post)}


def _row_at(df: pd.DataFrame, hours: float) -> int:
    return int(min(np.searchsorted(np.asarray(df.index, dtype=float), hours), len(df) - 1))


def _window(df: pd.DataFrame, onset_hours: float, span: float) -> pd.DataFrame:
    return df.loc[(df.index >= onset_hours) & (df.index < onset_hours + span)]
