"""Tools for closing an investigation.

`conclude` is where the last guard sits: a conclusion is refused unless the
hypothesis it names has actually been through an experiment, survived the
physics checks, and fits within the abstain cutoff (`science/abstain.py`).
The agent cannot talk its way to an answer.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from faultlab.tools.registry import ToolContext, ToolError, define_tool


class Empty(BaseModel):
    pass


class ConcludeArgs(BaseModel):
    hypothesis_id: str = Field(description="the cause the evidence supports")
    reasoning: str = Field(description="the chain from cause to the measurements that were seen")
    confidence: str = Field(default="moderate", description="high, moderate or low")


@define_tool(
    name="get_belief",
    description=(
        "Where the investigation stands: each hypothesis still in contention with its "
        "probability, how far its simulation sat from the observation, how many experiments "
        "have been run, and the gap between the leader and the runner-up."
    ),
    inputs=Empty,
    agents=["*"],
)
def get_belief(_: Empty, ctx: ToolContext) -> dict:
    case = ctx.case
    rows = []
    for hid, p in case.belief.ranked():
        fit = case.fits.get(hid)
        rows.append({
            "hypothesis_id": hid,
            "probability": round(p, 3),
            "prior": round(case.hypotheses[hid].prior, 3) if hid in case.hypotheses else None,
            "distance_sigma": round(fit.rmse_sigma, 3) if fit else None,
            "tested": hid in case.fits,
            "mechanism": case.hypotheses[hid].mechanism if hid in case.hypotheses else "",
        })
    return {
        "ranking": rows,
        "margin": round(case.belief.margin(), 3),
        "experiments_run": case.experiments_run,
        "ruled_out": [{"id": h, "reason": w} for h, w in case.belief.rejected.items()],
        "untested": [h for h in case.live_hypotheses() if h not in case.fits],
    }


@define_tool(
    name="conclude",
    description=(
        "Record the cause the evidence supports and close the investigation. Only a hypothesis "
        "that has been tested by experiment and not ruled out by the physics checks may be "
        "named. If nothing is well supported, say so rather than choosing the least bad option."
    ),
    inputs=ConcludeArgs,
    agents=["*"],
)
def conclude(args: ConcludeArgs, ctx: ToolContext) -> dict:
    case = ctx.case
    hid = args.hypothesis_id

    if hid not in case.hypotheses:
        raise ToolError(f"{hid!r} was never proposed, so it cannot be the conclusion.")
    if hid in case.belief.rejected:
        raise ToolError(
            f"{hid!r} was ruled out by the physics: {case.belief.rejected[hid]} "
            "A conclusion cannot contradict a conservation check."
        )
    if hid not in case.fits:
        raise ToolError(
            f"{hid!r} has not been tested. Run run_experiment on it before concluding; an "
            "untested hypothesis is a guess, however plausible it reads."
        )

    if case.unknown:
        raise ToolError("The verdict is already 'no known mechanism fits' (declare_unknown).")
    from faultlab.science.abstain import cutoff

    fit = case.fits[hid]
    cut = cutoff(case)
    if fit.rmse_sigma > cut:
        raise ToolError(
            f"{hid!r} was tested and fits poorly: {fit.rmse_sigma:.2f} sigma from the observation, past "
            f"the {cut:.2f} sigma a true cause stays within. Test another known fault, or, if every "
            "tested fault fails, call declare_unknown.")
    probability = case.belief.probabilities.get(hid, 0.0)
    case.conclusion = {
        "hypothesis_id": hid,
        "mechanism": case.hypotheses[hid].mechanism,
        "kind": case.hypotheses[hid].kind,
        "reasoning": args.reasoning,
        "confidence": args.confidence,
        "probability": round(probability, 3),
        "distance_sigma": round(fit.rmse_sigma, 3),
        "experiments_run": case.experiments_run,
        "citations": [c.model_dump() for c in case.hypotheses[hid].citations],
        "physics_checks": [
            {"name": c.name, "status": c.status, "message": c.message} for c in case.checks
        ],
    }
    case.note("conclude", f"Concluded {hid} ({probability:.0%}, {case.experiments_run} experiments). "
                          f"{args.reasoning}", hypothesis=hid)
    return case.conclusion
