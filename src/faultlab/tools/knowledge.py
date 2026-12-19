"""Tools for reading the literature and proposing hypotheses.

The guard that matters is in `propose_hypothesis`: a candidate cause is only
admitted if it names a mechanism the simulator can run and quotes a document
that really contains the quote. That single rule is what stops the agent from
explaining an anomaly with a story nobody can test or check.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from faultlab.science.hypothesis import Citation, Hypothesis
from faultlab.tools.registry import ToolContext, ToolError, define_tool


class SearchArgs(BaseModel):
    query: str = Field(description="what you want to know, in plain words")
    k: int = Field(default=5, ge=1, le=10)


class ProposeArgs(BaseModel):
    id: str = Field(description="mechanism key the simulator understands, from list_mechanisms")
    mechanism: str = Field(description="one sentence: the physical cause and how it reaches the measurements")
    prediction: str = Field(description="what else must be true if this is the cause")
    kind: str = Field(default="process", description="process, sensor or actuator")
    source_id: str = Field(description="id of the document this comes from")
    quote: str = Field(description="verbatim words from that document that support it")


class Empty(BaseModel):
    pass


@define_tool(
    name="list_mechanisms",
    description=(
        "Every mechanism the simulator can run, with the plant description. A hypothesis must "
        "name one of these, because a cause that cannot be simulated cannot be tested."
    ),
    inputs=Empty,
    agents=["*"],
)
def list_mechanisms(_: Empty, ctx: ToolContext) -> dict:
    from faultlab.plant.catalog import description, mechanisms

    plant = ctx.case.plant
    out = {
        "plant": description(plant),
        "mechanisms": [m for m in mechanisms(plant, getattr(ctx.case.simulator, "known", None))
                       if m["id"] in ctx.case.simulator.mechanisms],
    }
    if getattr(ctx.case.simulator, "recorded", False):
        out["note"] = ("Recorded backend: testing a mechanism compares the observation with "
                       "recorded runs of that fault. No new simulation is run.")
    return out


@define_tool(
    name="search_literature",
    description=(
        "Search the plant documentation and the papers for passages about a symptom or a "
        "mechanism. Returns passages with the document id you must cite to use them."
    ),
    inputs=SearchArgs,
    agents=["*"],
)
def search_literature(args: SearchArgs, ctx: ToolContext) -> dict:
    hits = ctx.case.corpus.search(args.query, k=args.k)
    return {
        "query": args.query,
        "passages": [
            {"source_id": p.doc_id, "title": p.title, "text": p.text, "score": round(p.score, 4)}
            for p in hits
        ],
    }


@define_tool(
    name="propose_hypothesis",
    description=(
        "Add a candidate cause to the investigation. Requires a mechanism the simulator can run "
        "and a verbatim quote from a document that supports it. Uncited or unsimulatable "
        "hypotheses are refused, so search the literature first."
    ),
    inputs=ProposeArgs,
    agents=["*"],
)
def propose_hypothesis(args: ProposeArgs, ctx: ToolContext) -> dict:
    case = ctx.case

    if args.id not in case.simulator.mechanisms:
        raise ToolError(
            f"{args.id!r} is not a mechanism this simulator can run, so the hypothesis cannot be "
            f"tested. Call list_mechanisms and choose one of those ids."
        )
    if not case.corpus.verify_quote(args.source_id, args.quote):
        raise ToolError(
            f"The quote was not found in document {args.source_id!r}. Cite words that appear in "
            "the document exactly, or search again for a passage that supports this mechanism."
        )
    if args.id in case.hypotheses:
        return {"accepted": False, "reason": "already proposed", "id": args.id}

    prior, source = literature_prior(case, args.id)
    case.hypotheses[args.id] = Hypothesis(
        id=args.id,
        mechanism=args.mechanism,
        prediction=args.prediction,
        kind=args.kind,
        citations=[Citation(source_id=args.source_id, quote=args.quote)],
        prior=prior,
        prior_source=source or "",
    )
    case.note("read", f"Proposed {args.id}: {args.mechanism} (literature support {prior:.2f})",
              hypothesis=args.id, source=args.source_id, prior=round(prior, 3))
    return {"accepted": True, "id": args.id, "prior": round(prior, 3),
            "total_hypotheses": len(case.hypotheses)}


# Every hypothesis keeps some prior, so a cause the reading list happens to say
# little about can still win on the evidence. The floor sets how much the
# literature can tilt the start: at most a few-fold, never a veto.
PRIOR_FLOOR = 0.25


def literature_prior(case, hid: str) -> tuple[float, str | None]:
    """A hypothesis's prior: how strongly the corpus links it to what the alarm saw.

    Computed in code from the mechanism's own name and description, never from
    the wording a model chose, so the same case always gets the same priors.
    """
    from faultlab.plant.catalog import literature_query
    from faultlab.plant.dictionary import lookup

    blamed = [k for k, _ in case.alarm.top_variables(6)] if case.alarm and case.alarm.fired else []
    readings = [lookup(k).label if lookup(k) else k for k in blamed]
    support = case.corpus.support(literature_query(case.plant, hid), readings)
    return PRIOR_FLOOR + support["score"], support["source_id"]
