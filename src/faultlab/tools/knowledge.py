"""Tools for reading the literature and proposing hypotheses.

The guard that matters is in `propose_hypothesis`: a candidate cause is only
admitted if it names a mechanism the simulator can run and quotes a document
that really contains the quote. That single rule is what stops the agent from
explaining an anomaly with a story nobody can test or check.
"""

from __future__ import annotations

import re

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


# --------------------------------------------------------------------------- #
# Hidden faults in the reading list. A published table names every TEP fault,
# the hidden ones included ("Fault 11 ... (alias 4,14)"). The library cannot
# test those, so a model that reads their numbers spends calls proposing them
# and being refused. Their numbers are masked in what search_literature shows
# the model; the passage itself is kept, and nothing else reads this text: the
# scripted investigator and the literature priors search the corpus directly.
# --------------------------------------------------------------------------- #
MASK = "[fault not in library]"


def _hidden_numbers() -> set[int]:
    from faultlab.plant import tep_dictionary

    ids = tuple(tep_dictionary.UNKNOWN_FAULTS) + tuple(tep_dictionary.UNDISCLOSED)
    return {int(i.removeprefix("idv")) for i in ids}


_IDV = re.compile(r"\bidv\s*\(\s*(\d{1,2})\s*\)|\bidv\s*(\d{1,2})(?!\d)", re.I)
_LIST = r"\d{1,2}(?:\s*(?:,|&|and|or|to|-|–)\s*\d{1,2})*(?!\d)"
_FAULTS = re.compile(rf"\b(faults?)\s+({_LIST})", re.I)
_ALIAS = re.compile(rf"\b(alias(?:es)?)\s+({_LIST})", re.I)


def mask_hidden(text: str) -> str:
    """`text` with the numbers of faults outside the library replaced by MASK."""
    hidden = _hidden_numbers()

    def idv(m):
        return MASK if int(m.group(1) or m.group(2)) in hidden else m.group(0)

    def numbers(seq: str) -> str:
        return re.sub(r"\d{1,2}", lambda n: MASK if int(n.group(0)) in hidden else n.group(0), seq)

    def faults(m):
        nums = re.findall(r"\d{1,2}", m.group(2))
        if len(nums) == 1 and int(nums[0]) in hidden:
            return MASK
        return f"{m.group(1)} {numbers(m.group(2))}"

    text = _IDV.sub(idv, text)
    text = _FAULTS.sub(faults, text)
    return _ALIAS.sub(lambda m: f"{m.group(1)} {numbers(m.group(2))}", text)


def _shown(case):
    """How this case's passages are rewritten for the model: masked on TEP, untouched elsewhere."""
    return mask_hidden if case.plant == "tep" else None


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
    shown = _shown(ctx.case) or (lambda t: t)
    out = {
        "query": args.query,
        "passages": [
            {"source_id": p.doc_id, "title": p.title, "text": shown(p.text), "score": round(p.score, 4)}
            for p in hits
        ],
    }
    if any(MASK in p["text"] for p in out["passages"]):
        out["note"] = f"{MASK} marks a fault the library has no recorded runs of: it cannot be proposed or tested."
    return out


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
    if not case.corpus.verify_quote(args.source_id, args.quote, shown=_shown(case)):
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
