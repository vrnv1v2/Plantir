"""An untested hypothesis for the engineer, when no known mechanism fits. Read-only.

When the best-fitting known fault is still a bad fit, the verdict is "no known
mechanism fits", and that verdict is final: it comes from the experiments and
the calibrated threshold (`science/abstain.py`), never from a model. What an
engineer still wants is somewhere to start looking. This tool asks a language
model, given only the alarm's top readings and a description of the plant, for
one guess at the plant area and cause.

The guess is labelled "Untested hypothesis for the engineer" everywhere it is
shown. It is not proposed as a hypothesis, not tested, not scored, and it never
changes the verdict or the conclusion. Its reply is validated: it must be the
JSON asked for, and every reading it cites must exist in the dictionary. With
no model connected it says so and returns no guess.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from faultlab.plant import tep_dictionary
from faultlab.plant.dictionary import lookup
from faultlab.tools.registry import ToolContext, define_tool

TITLE = "Untested hypothesis for the engineer"
NO_MODEL = "connect a model for a hypothesis"
FIELDS = ("plant_area", "likely_cause", "reasoning", "readings_cited")
UNITS = ("feeds", "reactor", "condenser", "separator", "compressor", "stripper")

SYSTEM = ("You are a process engineer looking at an alarm on the Tennessee Eastman plant. "
          "None of the plant's known fault mechanisms explains it. Suggest where to look. "
          "Answer with one JSON object and nothing else.")


class SuggestArgs(BaseModel):
    top: int = Field(default=5, ge=1, le=10, description="how many of the alarm's readings to describe")


@define_tool(
    name="suggest_unknown_cause",
    description=(
        "Only after the verdict is 'no known mechanism fits': ask the connected language model "
        "for one untested guess at the plant area and cause, from the alarm's top readings. "
        "Read-only; never changes the verdict."
    ),
    inputs=SuggestArgs,
    agents=["*"],
)
def suggest_unknown_cause(args: SuggestArgs, ctx: ToolContext) -> dict:
    case = ctx.case
    readings = alarm_readings(case, args.top)
    out = {"title": TITLE, "readings": readings, "available": False,
           "note": "A model's guess. Not tested by any experiment; it does not change the verdict."}

    provider = ctx.services.get("provider")
    if provider is None:
        from faultlab.llm.provider import make_provider
        provider = make_provider()
    out["provider"] = provider.name
    if provider.name == "offline":
        out["reason"] = NO_MODEL
        return out

    reply = provider.complete(_prompt(readings), system=SYSTEM, max_tokens=500, temperature=0.2)
    if reply.error:
        out["reason"] = f"the model could not be reached ({reply.error}); {NO_MODEL}"
        return out
    hypothesis, problem = validate(reply.json())
    if problem:
        out["reason"] = f"the model's reply was not usable: {problem}"
        return out
    out.update(available=True, hypothesis=hypothesis)
    return out


def alarm_readings(case, top: int = 5) -> list[dict]:
    """The alarm's top readings, described from the evidence window (`science/evidence.py`).

    Direction and size are the window's mean, in normal-operation sigma; slope
    (sigma per hour) and spread (multiples of normal noise) say how it moved.
    """
    from faultlab.science.evidence import evidence

    a = case.alarm
    if not a or not a.fired:
        return []
    feats = evidence(case.observed, a.onset_index, norm=case.monitor.norm)["features"]
    out = []
    for key, share in a.top_variables(top):
        var = lookup(key)
        f = feats.loc[key] if key in feats.index else None
        mean = float(f["mean"]) if f is not None else 0.0
        out.append({"key": key, "name": var.label if var else key, "unit": var.unit if var else "",
                    "direction": "up" if mean >= 0 else "down", "size_sigma": round(abs(mean), 2),
                    "slope_sigma_per_hour": round(float(f["slope"]), 2) if f is not None else 0.0,
                    "spread_x_normal": round(float(f["std"]), 2) if f is not None else 0.0,
                    "at_alarm_sigma": round(float(a.deviations.get(key, 0.0)), 2),
                    "alarm_share": round(float(share), 3)})
    return out


def _prompt(readings: list[dict]) -> str:
    lines = "\n".join(f"- {r['key']}: {r['name']} ({r['unit']}), {r['direction']} {r['size_sigma']:.1f} sigma "
                      f"on average, slope {r['slope_sigma_per_hour']:+.1f} sigma/h, spread "
                      f"{r['spread_x_normal']:.1f}x normal" for r in readings)
    return (f"Plant:\n{tep_dictionary.PLANT_DESCRIPTION}\n"
            f"Plant areas: {', '.join(UNITS)}.\n\n"
            "The readings that moved most, over the hour around the alarm (5 samples before it, "
            "14 after; in standard deviations of normal operation):\n"
            f"{lines}\n\n"
            "Reply with JSON only: {\"plant_area\": one of the plant areas, \"likely_cause\": "
            "a short phrase, \"reasoning\": two or three sentences, \"readings_cited\": a list "
            "of the reading ids (such as xmeas_9) your reasoning relies on}.")


def validate(raw) -> tuple[dict | None, str | None]:
    """The reply as a clean dict, or why it cannot be used."""
    if not isinstance(raw, dict):
        return None, "no JSON object in the reply"
    missing = [k for k in FIELDS if k not in raw]
    if missing:
        return None, f"missing {', '.join(missing)}"
    text = {k: raw[k] for k in FIELDS[:3]}
    if not all(isinstance(v, str) and v.strip() for v in text.values()):
        return None, "plant_area, likely_cause and reasoning must be non-empty text"
    cited = raw["readings_cited"]
    if not isinstance(cited, list) or not cited or not all(isinstance(c, str) for c in cited):
        return None, "readings_cited must be a non-empty list of reading ids"
    unknown = [c for c in cited if c not in tep_dictionary.VARIABLES]
    if unknown:
        return None, f"cites readings that do not exist: {', '.join(unknown)}"
    return {**{k: v.strip() for k, v in text.items()}, "readings_cited": list(cited)}, None


# --------------------------------------------------------------------------- #
# The agent's own route when nothing known fits: declare it, propose a new
# cause with predictions, and let code check the predictions against the data.
# None of this is a hypothesis in the sense of invariant 2 (there is no
# mechanism to run and no quote), so none of it enters the belief or can become
# a conclusion. It is reported beside the verdict, with what held and what did not.
# --------------------------------------------------------------------------- #
PREDICTION_SIGMA = 2.0       # up / down: the window mean moved past this, in normal sigma
SPREAD_RATIO = 2.0           # varies: the window's spread is over this many times normal


class NoArgs(BaseModel):
    pass


class DeclareArgs(BaseModel):
    reasoning: str = Field(default="", description="one or two sentences: why none of the tested faults fits")


@define_tool(
    name="declare_unknown",
    description=(
        "Record the verdict 'no known mechanism fits'. Refused unless at least 2 known faults were "
        "tested with run_experiment and every one of them fits worse than the abstain cutoff."
    ),
    inputs=DeclareArgs,
    agents=["*"],
)
def declare_unknown(args: DeclareArgs, ctx: ToolContext) -> dict:
    from faultlab.science.abstain import cutoff
    from faultlab.tools.registry import ToolError

    case = ctx.case
    if case.conclusion:
        raise ToolError(f"The investigation already concluded {case.conclusion['hypothesis_id']}.")
    if case.unknown:
        return case.unknown
    tested = {h: f.rmse_sigma for h, f in case.fits.items()}
    cut = cutoff(case)
    if len(tested) < 2:
        raise ToolError(
            f"Only {len(tested)} known fault(s) tested. Test at least 2 with run_experiment before "
            "declaring that none fits.")
    passing = {h: d for h, d in tested.items() if d <= cut}
    if passing:
        listed = ", ".join(f"{h} ({d:.2f} sigma)" for h, d in sorted(passing.items(), key=lambda kv: kv[1]))
        raise ToolError(
            f"{listed} fits within the cutoff of {cut:.2f} sigma, so a known fault does explain this. "
            "Conclude it, or test the close contenders further.")
    nearest = min(tested, key=tested.get)
    case.unknown = {
        "verdict": "no known mechanism fits",
        "cutoff_sigma": round(cut, 3),
        "tested": {h: round(d, 3) for h, d in sorted(tested.items(), key=lambda kv: kv[1])},
        "nearest": nearest,
        "reasoning": args.reasoning,
    }
    case.note("conclude", f"No known mechanism fits: {len(tested)} known faults tested, the nearest "
                          f"({nearest}) is {tested[nearest]:.2f} sigma away, past the {cut:.2f} sigma cutoff.",
              verdict="unknown")
    return case.unknown


class Prediction(BaseModel):
    variable: str = Field(description="a reading id, such as xmeas_9")
    direction: Literal["up", "down", "varies"] = Field(
        description="up or down: the reading's window mean moved that way; varies: it fluctuates "
                    "more than normal (for a cause that makes a reading fluctuate)")


class NewCauseArgs(BaseModel):
    plant_area: Literal["feeds", "reactor", "condenser", "separator", "compressor", "stripper"]
    cause: str = Field(min_length=3, description="the proposed cause, in a short phrase")
    reasoning: str = Field(min_length=3, description="why the evidence points there")
    predictions: list[Prediction] = Field(
        min_length=3, max_length=5,
        description="3-5 readings and how each must have behaved if the cause is right: up, down "
                    "or varies")


@define_tool(
    name="propose_new_cause",
    description=(
        "Only after declare_unknown: propose a cause outside the known faults, with 3-5 predictions "
        "(reading, and up, down or varies) that must hold if it is right. test_predictions then "
        "checks them on the evidence window."
    ),
    inputs=NewCauseArgs,
    agents=["*"],
)
def propose_new_cause(args: NewCauseArgs, ctx: ToolContext) -> dict:
    from faultlab.tools.registry import ToolError

    case = ctx.case
    if not case.unknown:
        raise ToolError("Call declare_unknown first: a new cause is only for when no known fault fits.")
    if case.new_cause and case.new_cause.get("test"):
        raise ToolError("The predictions of the proposed cause were already tested. A cause chosen "
                        "after seeing the result would be fitted to it; report what was found.")
    names = [p.variable for p in args.predictions]
    unknown_vars = [v for v in names if v not in tep_dictionary.VARIABLES]
    if unknown_vars:
        raise ToolError(f"These readings do not exist: {', '.join(unknown_vars)}. Use ids such as "
                        "xmeas_9 or xmv_10, as get_alarm reports them.")
    if len(set(names)) != len(names):
        raise ToolError("Each prediction must be about a different reading.")
    case.new_cause = {"plant_area": args.plant_area, "cause": args.cause.strip(),
                      "reasoning": args.reasoning.strip(),
                      "predictions": [p.model_dump() for p in args.predictions], "test": None}
    case.note("read", f"Proposed a new cause ({args.plant_area}): {args.cause}. "
                      f"{len(names)} predictions to test.")
    return {"accepted": True, **case.new_cause}


@define_tool(
    name="test_predictions",
    description=(
        "Check each prediction of the proposed new cause against the evidence window: up or down "
        "holds if the reading's window mean moved that way by more than 2 sigma of normal "
        "operation; varies holds if its window standard deviation is more than 2x its normal one. "
        "Deterministic; returns held/failed per prediction and the share held."
    ),
    inputs=NoArgs,
    agents=["*"],
)
def test_predictions(_: NoArgs, ctx: ToolContext) -> dict:
    from faultlab.science.evidence import evidence
    from faultlab.tools.registry import ToolError

    case = ctx.case
    if not case.new_cause:
        raise ToolError("There is no proposed new cause to test. Call propose_new_cause first.")
    if not (case.alarm and case.alarm.fired):
        raise ToolError("There is no alarm, so there is no evidence window to test against.")
    # norm.json: the same normal-operation scale every method uses.
    feats = evidence(case.observed, case.alarm.onset_index)["features"]
    rows = []
    for p in case.new_cause["predictions"]:
        m = float(feats.at[p["variable"], "mean"])
        spread = float(feats.at[p["variable"], "std"])   # standardised rows: window std / normal std
        held = {"up": m > PREDICTION_SIGMA, "down": m < -PREDICTION_SIGMA,
                "varies": spread > SPREAD_RATIO}[p["direction"]]
        rows.append({**p, "window_mean_sigma": round(m, 2), "held": bool(held),
                     "window_spread_ratio": round(spread, 2)})
    share = sum(r["held"] for r in rows) / len(rows)
    case.new_cause["test"] = {"predictions": rows, "share_held": round(share, 3),
                              "rule": f"up/down held if the evidence-window mean moved that way by more "
                                      f"than {PREDICTION_SIGMA:g} sigma; varies held if the window's "
                                      f"spread is over {SPREAD_RATIO:g}x normal"}
    case.note("experiment", f"Tested the new cause's predictions: {sum(r['held'] for r in rows)} of "
                            f"{len(rows)} held.", share_held=round(share, 3))
    return case.new_cause["test"]
