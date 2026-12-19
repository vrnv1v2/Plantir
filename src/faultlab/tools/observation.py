"""Tools for looking at what the plant did. Read-only, every one of them."""

from __future__ import annotations

from pydantic import BaseModel, Field

from faultlab.plant.dictionary import describe, lookup
from faultlab.science.physics import run_checks
from faultlab.tools.registry import ToolContext, define_tool


class Empty(BaseModel):
    pass


class WindowArgs(BaseModel):
    variables: list[str] = Field(default_factory=list,
                                 description="measurement keys; empty means the ones the alarm blamed")
    hours_after_alarm: float = Field(default=4.0, ge=0.25, le=24.0)


@define_tool(
    name="get_alarm",
    description=(
        "What the dynamic PCA monitor saw: whether an alarm fired, the alarm step and time, the "
        "one-hour evidence window around it, and the 5 readings that moved most. For each: up or "
        "down and size in sigma of normal operation at the alarm moment, and over the evidence "
        "window its mean (sigma) and spread ratio (window std / normal std). Predictions of a new "
        "cause are tested on the window mean and spread, not the alarm moment. Start here. These "
        "are symptoms, not causes."
    ),
    inputs=Empty,
    agents=["*"],
)
def get_alarm(_: Empty, ctx: ToolContext) -> dict:
    case = ctx.case
    if case.alarm is None:
        return {"fired": False, "message": "The monitor has not been run yet."}
    a = case.alarm
    if not a.fired:
        return {"fired": False, "summary": a.summary()}
    from faultlab.science.evidence import evidence

    ev = evidence(case.observed, a.onset_index, norm=case.monitor.norm)
    feats = ev["features"]
    top = []
    for k, share in a.top_variables(5):
        var = lookup(k)
        dev = float(a.deviations.get(k, 0.0))
        f = feats.loc[k] if k in feats.index else None
        top.append({"variable": k, "name": var.label if var else k, "unit": var.unit if var else "",
                    "direction": "up" if dev >= 0 else "down", "size_sigma": round(abs(dev), 2),
                    "window_mean_sigma": round(float(f["mean"]), 2) if f is not None else None,
                    "window_spread_ratio": round(float(f["std"]), 2) if f is not None else None,
                    "share": round(float(share), 3)})
    return {
        "fired": True,
        "alarm_step": a.onset_index,
        "alarm_hours": round(a.onset_hours, 3),
        "evidence_window": {"from_hours": round(ev["start_hours"], 3), "to_hours": round(ev["end_hours"], 3),
                            "samples": len(ev["rows"]), "truncated": ev["truncated"]},
        "top_readings": top,
        "summary": a.summary(),
        "note": "direction and size_sigma: each reading's deviation at the alarm moment, in standard "
                "deviations of normal operation. window_mean_sigma: its mean over the evidence window, "
                "in the same units. window_spread_ratio: its standard deviation over the window divided "
                "by its normal one (1 is normal). Predictions are tested on the window: up or down "
                "holds if window_mean_sigma is past +2 or -2; varies holds if window_spread_ratio is over 2.",
    }


@define_tool(
    name="get_plant_state",
    description=(
        "Average value of each measurement before and after the alarm, with the change "
        "expressed in standard deviations of normal operation. Use this to see what moved."
    ),
    inputs=WindowArgs,
    agents=["*"],
)
def get_plant_state(args: WindowArgs, ctx: ToolContext) -> dict:
    case = ctx.case
    onset = case.onset_hours
    df = case.observed
    pre = df.loc[(df.index >= max(0.0, onset - 4.0)) & (df.index < onset)]
    post = df.loc[(df.index >= onset) & (df.index < onset + args.hours_after_alarm)]
    if pre.empty or post.empty:
        return {"error": "not enough data either side of the alarm"}

    keys = args.variables or [k for k, _ in (case.alarm.top_variables(6) if case.alarm else [])]
    keys = [k for k in keys if k in df.columns] or list(df.columns)

    sigma = case.sigma
    rows = []
    for k in keys:
        before, after = float(pre[k].mean()), float(post[k].mean())
        rows.append({
            "variable": k,
            "description": describe(k),
            "before": round(before, 3),
            "after": round(after, 3),
            "change_sigma": round((after - before) / max(float(sigma.get(k, 1.0)), 1e-9), 2),
            "note": lookup(k).note if lookup(k) else "",
        })
    rows.sort(key=lambda r: -abs(r["change_sigma"]))
    return {"onset_hours": onset, "window_hours": args.hours_after_alarm, "variables": rows}


@define_tool(
    name="run_physics_checks",
    description=(
        "Run the physics checks for this plant on the observed data (balances and loop "
        "consistency checks). These are arithmetic on measurements, not opinions, and they rule "
        "hypotheses in and out. Always run them before proposing a cause."
    ),
    inputs=Empty,
    agents=["*"],
)
def run_physics_checks_tool(_: Empty, ctx: ToolContext) -> dict:
    case = ctx.case
    if not case.checks:
        case.checks = run_checks(case.observed, case.onset_hours, plant=case.plant)
    return {
        "checks": [
            {
                "name": c.name,
                "status": c.status,
                "message": c.message,
                "value": None if c.value is None else round(float(c.value), 4),
                "expected": None if c.expected is None else round(float(c.expected), 4),
            }
            for c in case.checks
        ]
    }
