"""What a recommended action is predicted to do, tried on the simulator first.

`simulate_fix` replays the concluded cause on the simulator, at the strength
that fitted the observation best, up to "now", applies the action from that
moment and runs on. It reports the predicted trajectory of the alarm's readings
with and without the action, how long until they are back to normal, and which
operating limits each path crosses.

It never touches the plant. It is simulation-only, needs no approval and
changes nothing in the case; doing the action is still `apply_action`, behind
the registry's approval gate.

Two honest limits on what it can say:
  * The simulator starts from its own replay of the fault, not from the plant's
    measured state; there is no state estimator here. On the recorded TEP
    backend there is no simulator at all, so the tool says it is not available.
  * An action is simulated only if `recommend.REMEDIES` says how
    (its `effect`), or if it reverses the cause, which is simulated as the
    cause stopping at once. Real repairs take longer than that.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from faultlab.plant.dictionary import describe, lookup
from faultlab.tools.recommend import REMEDIES
from faultlab.tools.registry import ToolContext, ToolError, define_tool

# Back to normal: every alarm reading's 30-minute average within this many
# normal standard deviations of its normal mean, and staying there to the end
# of the prediction. Three, not one: valve positions have a normal spread of well under
# 1%, and a loop still unwinding its last fraction of a percent is back in
# normal operation for any practical purpose.
NORMAL_BAND_SIGMA = 3.0
SETTLE_SAMPLES = 10
SEED = 11                       # the seed run_experiment simulates with
# The CSTR model holds its steady state for about a day; with no fault at all
# its pressure loop saturates somewhere after 24 h and the plant drifts. So no
# prediction runs past the length of the runs it was built and tested for.
MAX_SIM_HOURS = 24.0


class SimulateFixArgs(BaseModel):
    action: str = Field(description="the action to try, exactly as recommend_actions listed it")
    hours_after_alarm: float = Field(
        default=1.0, ge=0.25, le=24.0,
        description="when the action would be taken, in hours after the alarm (same 'now' as time_to_limit)")
    horizon_hours: float = Field(default=8.0, ge=1.0, le=24.0,
                                 description="how far ahead to simulate after the action")


@define_tool(
    name="simulate_fix",
    description=(
        "Try a recommended corrective action on the simulator, from the moment it would be taken, "
        "and predict the alarm's readings with and without it: the trajectory, the time back to "
        "normal, and any operating limits crossed. Simulation only; it never touches the plant."
    ),
    inputs=SimulateFixArgs,
    agents=["*"],
)
def simulate_fix(args: SimulateFixArgs, ctx: ToolContext) -> dict:
    case = ctx.case
    if getattr(case.simulator, "recorded", False):
        return {"available": False, "action": args.action, "reason": "not available for recorded data",
                "detail": "The recorded backend can only replay runs that were already recorded; "
                          "it cannot simulate an action that nobody took."}
    if not case.conclusion:
        raise ToolError("There is no concluded cause yet. Finish the diagnosis first.")

    hid = case.conclusion["hypothesis_id"]
    entry = next((o for o in REMEDIES.get(hid, []) if o["action"] == args.action), None)
    if entry is None:
        raise ToolError(f"{args.action!r} is not one of the actions recommended for {hid}.")

    effect = entry.get("effect") or ({"remove_cause": True} if entry["reverses_cause"] else None)
    if effect is None:
        return {"available": False, "action": args.action, "cause": hid,
                "reason": "not modelled by the simulator",
                "detail": "The simulator has no way to represent this action, so no prediction is made."}

    onset = case.onset_hours
    fix_at = min(onset + args.hours_after_alarm, float(case.observed.index[-1]))
    hours = min(fix_at + args.horizon_hours, MAX_SIM_HOURS)
    horizon = round(hours - fix_at, 3)
    if horizon < 1.0:       # the shortest horizon the tool accepts; less says nothing
        raise ToolError(f"The action time {fix_at:.2f} h leaves less than an hour before the "
                        f"simulator's {MAX_SIM_HOURS:g} h limit.")
    magnitude = _fitted_magnitude(case, hid)
    run = dict(seed=SEED, hours=hours, onset_hours=onset, magnitude=magnitude)
    with_fix = case.simulator.run(hid, fix={**effect, "at_hours": fix_at}, **run)
    without = case.simulator.run(hid, **run)

    keys = [k for k, _ in case.alarm.top_variables(6)] if case.alarm else []
    keys = [k for k in keys if k in with_fix.columns] or list(with_fix.columns[:6])
    mu = case.baseline[keys].mean()
    sd = case.sigma[keys]

    back = _back_to_normal(with_fix, keys, mu, sd, fix_at)
    back_without = _back_to_normal(without, keys, mu, sd, fix_at)
    shown = with_fix.loc[with_fix.index >= fix_at - 1.0]
    return {
        "available": True,
        "action": args.action,
        "cause": hid,
        "effect": effect,
        "fix_at_hours": round(fix_at, 3),
        "horizon_hours": horizon,
        "back_to_normal_minutes": back,
        "back_to_normal_minutes_without_action": back_without,
        "limits_crossed": {"with_action": _limits_crossed(with_fix, fix_at),
                           "without_action": _limits_crossed(without, fix_at)},
        "trajectory": {
            "t": [round(float(x), 3) for x in shown.index],
            "readings": [{
                "variable": k, "description": describe(k),
                "unit": lookup(k).unit if lookup(k) else "",
                "normal_mean": round(float(mu[k]), 4), "normal_sigma": round(float(sd[k]), 4),
                "with_action": [round(float(x), 4) for x in shown[k]],
                "without_action": [round(float(x), 4) for x in without.loc[shown.index, k]],
            } for k in keys[:3]],
        },
        "summary": _summary(back, back_without, effect, horizon),
        "basis": (f"simulation: the concluded cause ({hid}) replayed at {magnitude:g}x, the strength that "
                  f"fitted the observation best, with the action applied at {fix_at:.2f} h. It starts "
                  "from the simulator's own replay of the fault, not from measurements of the plant."),
        "note": "A prediction only. Nothing was sent to the plant; applying the action still needs "
                "an operator's approval.",
    }


def _fitted_magnitude(case, hid: str) -> float:
    """The strength run_experiment found best for this cause, from the notebook."""
    for e in reversed(case.notebook):
        if e.step == "experiment" and e.data.get("hypothesis") == hid and "magnitude" in e.data:
            return float(e.data["magnitude"])
    return 1.0


def _back_to_normal(df, keys, mu, sd, fix_at: float) -> float | None:
    """Minutes after the action until the readings are inside the normal band
    for good: from then to the end of the prediction, and for at least 30 min.
    "Inside once" is not enough; a slow fault can still be on its way out."""
    avg = df[keys].rolling(SETTLE_SAMPLES).mean()
    inside = ((avg - mu).abs() <= NORMAL_BAND_SIGMA * sd).all(axis=1).to_numpy()
    t = df.index.to_numpy(dtype=float)
    after = np.flatnonzero(t >= fix_at)
    if after.size == 0:
        return None
    outside = after[~inside[after]]
    # The average at t covers the 30 min before t, so t is when it got there.
    settled = after[0] if outside.size == 0 else outside[-1] + 1
    if len(t) - settled < SETTLE_SAMPLES:
        return None
    return round(max(0.0, (t[settled] - fix_at) * 60.0), 1)


def _limits_crossed(df, fix_at: float) -> list[dict]:
    """Operating limits a 15-minute average crosses after the action."""
    out = []
    after = df.loc[df.index >= fix_at]
    smooth = after.rolling(5, min_periods=5).mean()
    for k in df.columns:
        var = lookup(k)
        if var is None or (var.low is None and var.high is None):
            continue
        for side, limit in (("high", var.high), ("low", var.low)):
            if limit is None:
                continue
            hit = smooth[k] >= limit if side == "high" else smooth[k] <= limit
            if hit.any():
                first = float(hit.idxmax())
                out.append({"variable": k, "description": describe(k), "side": side, "limit": limit,
                            "minutes_after_action": round((first - fix_at) * 60.0, 1)})
    return sorted(out, key=lambda r: r["minutes_after_action"])


def _summary(back, back_without, effect: dict, horizon: float) -> str:
    def say(m):
        return f"about {m:.0f} min" if m is not None else f"not within {horizon:g} h"

    text = f"Back to normal {say(back)} after the action (without it: {say(back_without)})."
    if back is None and "feed_scale" in effect:
        text += (" Expected: reduced throughput holds the plant at a different operating point "
                 "for as long as it is in force.")
    return text
