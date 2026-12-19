"""When to say "no known mechanism fits".

Every hypothesis is tested against the observation, so there is a scale on
which even the best one can be bad. Past a threshold, the honest answer is that
nothing in the catalogue explains what happened. The evaluation and the
operator screen both use the thresholds here, so they cannot drift apart.

    cstr   a fixed 6.0 sigma, chosen for the in-repo simulator.
    tep    calibrated on the recorded *training* runs only (leave one out), so
           the testing runs used as observations never set it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from faultlab.science.compare import Comparator

CSTR_ABSTAIN_SIGMA = 6.0


_CUTOFFS: dict[tuple, float] = {}


def cutoff(case) -> float:
    """The fit distance a true cause stays within, for this case's plant.

    The CSTR's is fixed; a recorded plant's is calibrated on training runs of
    its known faults (cached: it is the same for every case on one library).
    """
    if case.abstain_sigma is None:
        sim = case.simulator
        case.abstain_sigma = (recorded_cutoff(sim, case.monitor, case.baseline)
                              if getattr(sim, "recorded", False) else CSTR_ABSTAIN_SIGMA)
    return case.abstain_sigma


def recorded_cutoff(simulator, monitor, baseline: pd.DataFrame, runs_per_fault: int = 5) -> float:
    key = (str(getattr(simulator, "root", "")), tuple(simulator.known), monitor.lags, monitor.k_,
           round(monitor.t2_limit_, 9), round(monitor.spe_limit_, 9), len(baseline), runs_per_fault)
    if key not in _CUTOFFS:
        _CUTOFFS[key] = calibrate_recorded(simulator, monitor, baseline, list(simulator.known),
                                           runs_per_fault=runs_per_fault)
    return _CUTOFFS[key]


def no_known_fits(case, threshold: float) -> bool:
    """The verdict "no known mechanism fits": the leading hypothesis was tested and
    its distance from the observation is still past `threshold`. Untested means no
    verdict at all, not this one (no conclusion without an experiment)."""
    ranked = case.belief.ranked()
    fit = case.fits.get(ranked[0][0]) if ranked else None
    return bool(fit is not None and fit.rmse_sigma > threshold)


def calibrate_recorded(simulator, monitor, baseline: pd.DataFrame, faults: list[str],
                       runs_per_fault: int = 5, quantile: float = 0.95) -> float:
    """The distance a true cause stays under `quantile` of the time, from training runs.

    Leave one out: treat a training run as the observation, score it against the
    other training runs of its own fault, and record the best distance.
    """
    distances = []
    for f in faults:
        ids = simulator.runs(f)
        for r in ids[:runs_per_fault]:
            obs = simulator.load(f, r)
            alarm = monitor.detect(obs)
            if not alarm.fired:
                continue
            comp = Comparator(baseline, weights=alarm.contributions, monitor=monitor)
            distances.append(min(
                comp.fit(f, simulator.run(f, seed=i, onset_hours=alarm.onset_hours), obs,
                         alarm.onset_hours).rmse_sigma
                for i, other in enumerate(ids) if other != r
            ))
    return float(np.quantile(distances, quantile))
