"""Tools that run experiments and update what the investigation believes.

`run_experiment` is the heart of FaultLab: it takes a hypothesis, simulates the
plant under that mechanism, compares the result with what was actually observed,
and moves the belief. The comparison is arithmetic in `science/compare.py`; no
model is consulted about which trajectory fits better.

`probe_plant` is the one tool here that would change a real plant. It is marked
`requires_approval`, so the registry refuses it until an operator has granted
that approval explicitly.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from faultlab.plant.dictionary import describe
from faultlab.science.compare import update_belief
from faultlab.science.design import design_experiment
from faultlab.science.physics import screen
from faultlab.tools.registry import ToolContext, ToolError, define_tool


class RunArgs(BaseModel):
    hypothesis_id: str = Field(description="which proposed hypothesis to test")
    extra_hours: float = Field(default=0.0, ge=0.0, le=12.0,
                               description="watch this much longer than the default window")


class Empty(BaseModel):
    pass


class ProbeArgs(BaseModel):
    variable: str = Field(default="sp_reactor_temp", description="setpoint to nudge")
    delta: float = Field(default=-1.0, ge=-2.0, le=2.0, description="size of the nudge")
    minutes: int = Field(default=30, ge=5, le=60)


@define_tool(
    name="screen_hypotheses",
    description=(
        "Apply the physics checks to the proposed hypotheses and rule out the ones that "
        "contradict a conservation law. Run after proposing and before experimenting, so you "
        "do not spend experiments on explanations the physics has already excluded."
    ),
    inputs=Empty,
    agents=["*"],
)
def screen_hypotheses(_: Empty, ctx: ToolContext) -> dict:
    case = ctx.case
    if not case.checks:
        from faultlab.science.physics import run_checks
        case.checks = run_checks(case.observed, case.onset_hours, plant=case.plant)
    rejected = screen(list(case.hypotheses), case.checks)
    case.belief.rejected.update(rejected)
    for h, why in rejected.items():
        case.note("screen", f"Ruled out {h}. {why}", hypothesis=h)
    return {
        "ruled_out": [{"id": h, "reason": why} for h, why in rejected.items()],
        "still_in_contention": case.live_hypotheses(),
    }


@define_tool(
    name="run_experiment",
    description=(
        "Simulate the plant under one hypothesis and compare the result with what was actually "
        "observed. Returns how far the simulation sits from the observation, in standard "
        "deviations, and which measurements it fails to reproduce. This is how a hypothesis is "
        "tested; a hypothesis that has not been through here has not been tested."
    ),
    inputs=RunArgs,
    agents=["*"],
)
def run_experiment(args: RunArgs, ctx: ToolContext) -> dict:
    case = ctx.case
    hid = args.hypothesis_id
    if hid not in case.hypotheses:
        raise ToolError(f"{hid!r} has not been proposed. Call propose_hypothesis first.")
    if hid in case.belief.rejected:
        raise ToolError(f"{hid!r} was ruled out by the physics checks: {case.belief.rejected[hid]}")

    comparator = case.comparator()
    best_fit = None
    best_sim = None
    recorded = getattr(case.simulator, "recorded", False)

    if recorded:
        # A recording cannot be re-run at a different strength, so the
        # magnitude sweep has no meaning here. What a library of recorded runs
        # does offer is variety: the same fault under different noise and
        # timing. Score the hypothesis against every recorded run of it and
        # keep the best fit. This is a comparison, not a simulation.
        runs = case.simulator.runs(hid)
        for i, run_id in enumerate(runs):
            sim = case.simulator.run(hid, seed=i, onset_hours=case.onset_hours,
                                     hours=float(case.observed.index[-1]))
            fit = comparator.fit(hid, sim, case.observed, case.onset_hours)
            if best_fit is None or fit.rmse_sigma < best_fit.rmse_sigma:
                best_fit, best_sim, best_run = fit, sim, run_id
    else:
        # A hypothesis says *what* is wrong, not how badly. "The jacket is fouled"
        # is the claim; how far it has fouled is a free parameter, and a scientist
        # fits it rather than guessing. So the mechanism is simulated at several
        # strengths and scored at its best. Counted as one experiment, because it
        # is one hypothesis being tested.
        for magnitude in (0.5, 0.75, 1.0, 1.3, 1.7):
            sim = case.simulator.run(
                hid, seed=11, onset_hours=case.onset_hours,
                hours=float(case.observed.index[-1]) + args.extra_hours,
                extra_hours=args.extra_hours, magnitude=magnitude,
            )
            fit = comparator.fit(hid, sim, case.observed, case.onset_hours)
            if best_fit is None or fit.rmse_sigma < best_fit.rmse_sigma:
                best_fit, best_sim, best_mag = fit, sim, magnitude

    case.simulations[hid] = best_sim
    case.experiments_run += 1
    fit = best_fit
    case.fits[hid] = fit

    priors = {h: case.hypotheses[h].prior or 1.0 for h in case.live_hypotheses()}
    lls = {h: f.log_likelihood for h, f in case.fits.items() if h in priors}
    case.belief.probabilities = update_belief(priors, lls)
    case.belief.log_likelihood = lls
    case.belief.experiments = case.experiments_run

    if recorded:
        case.note(
            "experiment",
            f"Compared the observation with {len(runs)} recorded runs of {hid} (no new simulation): "
            f"closest is recorded run {best_run}, {fit.rmse_sigma:.2f} sigma away.",
            hypothesis=hid, rmse_sigma=round(fit.rmse_sigma, 3), recorded_run=best_run,
            runs_compared=len(runs),
        )
        detail = {"experiment_type": "comparison against recorded runs (not a fresh simulation)",
                  "best_matching_recorded_run": best_run, "recorded_runs_compared": len(runs)}
    else:
        case.note(
            "experiment",
            f"Simulated {hid} at {best_mag:.2f}x strength: {fit.rmse_sigma:.2f} sigma from the observation.",
            hypothesis=hid, rmse_sigma=round(fit.rmse_sigma, 3), magnitude=best_mag,
        )
        detail = {"experiment_type": "simulation", "best_fitting_strength": best_mag}
    return {
        "hypothesis_id": hid,
        "distance_sigma": round(fit.rmse_sigma, 3),
        **detail,
        "worst_variables": [{"variable": k, "off_by_sigma": round(v, 2)} for k, v in fit.worst[:4]],
        "belief": {h: round(p, 3) for h, p in case.belief.ranked()},
        "experiments_run": case.experiments_run,
    }


@define_tool(
    name="design_discriminating_experiment",
    description=(
        "When two hypotheses both fit, find the experiment whose outcome would differ most "
        "between them, and say which measurements would separate them and by how much. Use this "
        "instead of running more of the same."
    ),
    inputs=Empty,
    agents=["*"],
)
def design_discriminating_experiment(_: Empty, ctx: ToolContext) -> dict:
    case = ctx.case
    live = [h for h, _ in case.belief.ranked() if h in case.live_hypotheses()]
    if len(live) < 2:
        return {"available": False, "reason": "fewer than two hypotheses are still in contention"}

    pair = (live[0], live[1])

    if getattr(case.simulator, "recorded", False):
        # Nothing new can be run on a recording. What can still be said is which
        # readings separate the two leaders' best-matching recorded runs, which
        # tells the engineer where to look on the live plant.
        from faultlab.science.design import separation

        sims = [case.simulations.get(h) for h in pair]
        if any(s is None for s in sims):
            return {"available": False, "reason": "test both leading hypotheses first"}
        a, b = (s.loc[s.index >= case.onset_hours] for s in sims)
        sep = separation(a, b, case.sigma)
        summary = (f"Recorded data only, so no new experiment can be run. {pair[0]} and {pair[1]} "
                   f"differ most in " + ", ".join(f"{describe(k)} ({v:.1f} sigma)"
                                                  for k, v in list(sep.items())[:3]) + ".")
        case.note("discriminate", summary, contenders=list(pair))
        return {
            "available": False,
            "reason": "recorded backend: no new experiment can be run",
            "contenders": list(pair),
            "discriminating_variables": [
                {"variable": k, "separation_sigma": round(float(v), 2)} for k, v in list(sep.items())[:4]
            ],
            "summary": summary,
        }

    allow = "probe_plant" in ctx.approvals

    def run(hid: str, params: dict):
        return case.simulator.run(
            hid, seed=11, onset_hours=case.onset_hours,
            hours=float(case.observed.index[-1]), **params,
        )

    plan = design_experiment(pair, run, case.sigma, allow_probes=allow)
    if plan is None:
        return {"available": False, "reason": "no experiment separates them"}

    case.note("discriminate", plan.summary(), contenders=list(pair),
              separation=round(plan.expected_separation, 2))
    return {
        "available": True,
        "contenders": list(pair),
        "experiment": plan.experiment.id,
        "kind": plan.experiment.kind,
        "description": plan.experiment.description,
        "requires_approval": plan.experiment.requires_approval,
        "expected_separation_sigma": round(plan.expected_separation, 2),
        "discriminating_variables": [
            {"variable": k, "separation_sigma": round(v, 2)}
            for k, v in plan.discriminating_variables[:4]
        ],
        "summary": plan.summary(),
    }


@define_tool(
    name="probe_plant",
    description=(
        "Make a small, bounded, reversible change to a setpoint on the real plant and watch the "
        "response. This changes the running process, so it needs an operator's approval before "
        "it will run."
    ),
    inputs=ProbeArgs,
    agents=["*"],
    mutates=True,
    requires_approval=True,
)
def probe_plant(args: ProbeArgs, ctx: ToolContext) -> dict:
    case = ctx.case
    case.note("experiment", f"Operator approved a probe: {args.variable} {args.delta:+.1f} "
                            f"for {args.minutes} minutes.", probe=args.model_dump())
    case.experiments_run += 1
    return {"applied": True, "probe": args.model_dump(),
            "note": "In this build the probe runs against the simulator, not a real plant."}
