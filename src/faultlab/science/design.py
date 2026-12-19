"""Choosing the next experiment.

When two hypotheses both fit, running more of the same tells you nothing. The
experiment worth running is the one whose outcome would differ most between the
leading explanations, measured in units of the noise you would have to see
through.

    plan = design_experiment(contenders, simulate, baseline)
    # -> "watch the cooling water outlet temperature; fouling and a feed change
    #     differ by 4.2 sigma there"

Two families of experiment are offered:

  observe  widen the window or focus on particular instruments. Always available,
           costs nothing but time, and is what a plant will usually allow.
  probe    a small, bounded, reversible change to a setpoint. Far more
           informative, and gated behind operator approval everywhere it is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from faultlab.plant.dictionary import describe


@dataclass
class Experiment:
    id: str
    kind: str                     # observe | probe
    description: str
    requires_approval: bool
    params: dict


@dataclass
class ExperimentPlan:
    experiment: Experiment
    expected_separation: float            # sigma between the contenders' predictions
    discriminating_variables: list[tuple[str, float]]
    contenders: tuple[str, str]

    def summary(self) -> str:
        v = ", ".join(f"{describe(k)} ({d:.1f} sigma)" for k, d in self.discriminating_variables[:3])
        return (f"{self.experiment.description} Expected separation between "
                f"{self.contenders[0]} and {self.contenders[1]}: "
                f"{self.expected_separation:.1f} sigma, mostly in {v}.")


# Catalogue of experiments the agent may propose. Probes are bounded and
# reversible by construction; the registry refuses anything outside these.
CATALOGUE: list[Experiment] = [
    Experiment("observe_longer", "observe",
               "Keep watching for another two hours and compare the drift.",
               requires_approval=False, params={"extra_hours": 2.0}),
    Experiment("observe_jacket", "observe",
               "Look closely at the cooling water inlet, outlet and flow together.",
               requires_approval=False,
               params={"focus": ["cw_inlet_temp", "cw_outlet_temp", "cw_flow", "reactor_temp"]}),
    Experiment("observe_feed", "observe",
               "Look closely at the feed flows and reactor composition together.",
               requires_approval=False,
               params={"focus": ["feed_a_flow", "feed_b_flow", "reactor_conc_a", "product_purity"]}),
    Experiment("probe_cw_setpoint", "probe",
               "Step the reactor temperature setpoint down by 1 degC for 30 minutes and watch the response.",
               requires_approval=True, params={"variable": "sp_reactor_temp", "delta": -1.0, "minutes": 30}),
]


def separation(sim_a: pd.DataFrame, sim_b: pd.DataFrame, sigma: pd.Series,
               columns: Iterable[str] | None = None) -> pd.Series:
    """Per-variable distance between two predicted trajectories, in sigma."""
    cols = list(columns) if columns is not None else [c for c in sim_a.columns if c in sim_b.columns]
    n = min(len(sim_a), len(sim_b))
    if n == 0:
        return pd.Series(0.0, index=cols)
    a = sim_a[cols].iloc[:n].to_numpy()
    b = sim_b[cols].iloc[:n].to_numpy()
    s = sigma.reindex(cols).replace(0, 1.0).to_numpy()
    return pd.Series(np.sqrt((((a - b) / s) ** 2).mean(axis=0)), index=cols).sort_values(ascending=False)


def design_experiment(
    contenders: tuple[str, str],
    simulate: Callable[[str, dict], pd.DataFrame],
    sigma: pd.Series,
    allow_probes: bool = False,
) -> ExperimentPlan | None:
    """Pick the experiment that best separates the two leading hypotheses.

    Args:
        contenders: the two hypothesis ids still in contention.
        simulate: (hypothesis_id, experiment_params) -> trajectory.
        sigma: noise scale per variable, from normal operation.
        allow_probes: include experiments that change the plant. Off by default;
            the orchestrator turns it on only once an operator has approved.
    """
    a, b = contenders
    best: ExperimentPlan | None = None

    for exp in CATALOGUE:
        if exp.kind == "probe" and not allow_probes:
            continue
        try:
            sim_a = simulate(a, exp.params)
            sim_b = simulate(b, exp.params)
        except Exception:
            continue

        focus = exp.params.get("focus")
        if focus is not None:
            focus = [c for c in focus if c in sim_a.columns and c in sim_b.columns]
            if not focus:
                continue
        sep = separation(sim_a, sim_b, sigma, columns=focus)
        if sep.empty:
            continue
        # Score on the few variables that actually separate, not the average:
        # one decisive instrument is worth more than broad mediocrity.
        score = float(sep.head(3).mean())
        if best is None or score > best.expected_separation:
            best = ExperimentPlan(
                experiment=exp,
                expected_separation=score,
                discriminating_variables=list(sep.head(5).items()),
                contenders=(a, b),
            )
    return best
