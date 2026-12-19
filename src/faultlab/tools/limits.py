"""How long until the alarm's readings hit their operating limits. Read-only.

The diagnosis answers "why"; an operator also needs "how long have I got". This
tool takes the readings the alarm blamed, fits a straight line to each one's
recent trend and reports when that line crosses the reading's limit from the
dictionary (`plant/dictionary.py`, `plant/tep_dictionary.py`).

A straight line is deliberately crude. The controllers bend most trends before
they reach a limit, so the answer is a warning about the direction of travel,
not a forecast, and the output says so. A reading is only called "approaching"
when its slope is clearly not noise and points at a limit.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from faultlab.plant.dictionary import describe, lookup
from faultlab.tools.registry import ToolContext, define_tool

# A slope is trusted only when it is this many standard errors from zero.
# Higher than the usual 2 because neighbouring samples are not independent.
SLOPE_T = 3.0


class TimeToLimitArgs(BaseModel):
    hours_after_alarm: float = Field(
        default=1.0, ge=0.25, le=24.0,
        description="the moment to look from, in hours after the alarm (capped at the end of the data)")
    trend_hours: float = Field(default=1.0, ge=0.25, le=4.0,
                               description="how much recent data the trend is fitted to")
    horizon_hours: float = Field(default=12.0, ge=0.5, le=72.0,
                                 description="crossings further away than this count as not approaching")
    top: int = Field(default=6, ge=1, le=12, description="how many of the alarm's readings to check")


@define_tool(
    name="time_to_limit",
    description=(
        "For the readings the alarm blamed, extrapolate each one's recent trend and say how many "
        "minutes until it crosses its operating limit (None if it is not heading for one). "
        "Read-only. A straight-line warning, not a forecast."
    ),
    inputs=TimeToLimitArgs,
    agents=["*"],
)
def time_to_limit(args: TimeToLimitArgs, ctx: ToolContext) -> dict:
    case = ctx.case
    df = case.observed
    onset = case.onset_hours
    end = float(df.index[-1])
    at = min(onset + args.hours_after_alarm, end)
    # Fit only after the alarm: the flat stretch before it would drag the slope to zero.
    start = max(onset, at - args.trend_hours)
    window = df.loc[(df.index >= start) & (df.index <= at)]

    keys = [k for k, _ in case.alarm.top_variables(args.top)] if case.alarm else []
    readings = [_one(k, window, at, args.horizon_hours) for k in keys if k in df.columns]

    # A measurement heading for an operating limit outranks a valve running out
    # of travel: the valve is the loop doing its job, the limit is the hazard.
    timed = [r for r in readings if r["minutes_to_limit"] is not None]
    process = [r for r in timed if r["kind"] == "measurement"]
    pool = process or timed
    urgent = min(pool, key=lambda r: r["minutes_to_limit"]) if pool else None
    return {
        "at_hours": round(at, 3),
        "trend_from_hours": round(start, 3),
        "readings": readings,
        "most_urgent": urgent,
        "method": (f"straight line fitted to {at - start:.2f} h of data after the alarm; "
                   "controllers usually bend a trend before it reaches a limit, so treat this "
                   "as a warning about direction, not a forecast"),
    }


def _one(key: str, window, at: float, horizon_hours: float) -> dict:
    var = lookup(key)
    low = var.low if var else None
    high = var.high if var else None
    row = {
        "variable": key,
        "description": describe(key),
        "unit": var.unit if var else "",
        "kind": var.kind if var else "measurement",
        "low_limit": low,
        "high_limit": high,
        "limit_source": var.limit_source if var else "",
        "now": None,
        "slope_per_hour": None,
        "minutes_to_limit": None,
        "limit_side": None,
        "status": "no limit on file",
    }
    y = window[key].to_numpy(dtype=float)
    t = window.index.to_numpy(dtype=float)
    if len(y) < 4 or np.ptp(t) == 0:
        row["status"] = "not enough data after the alarm"
        return row

    slope, intercept = np.polyfit(t, y, 1)
    fitted = intercept + slope * t
    resid = y - fitted
    se = np.sqrt(resid @ resid / (len(y) - 2) / ((t - t.mean()) @ (t - t.mean())))
    now = float(intercept + slope * at)
    row["now"] = round(now, 3)
    row["slope_per_hour"] = round(float(slope), 4)
    if low is None and high is None:
        return row

    # Already there: the fitted value is used rather than the last sample, so a
    # single noisy reading does not trip it. A valve cannot pass its end of
    # travel, it can only reach it, so it gets its own words.
    valve = var is not None and var.kind == "manipulated"
    reached = "at the end of its travel: its control loop has no room left" if valve else "beyond its limit"
    if high is not None and now >= high:
        row.update(now=round(high, 3) if valve else row["now"], minutes_to_limit=0.0,
                   limit_side="high", status=reached)
        return row
    if low is not None and now <= low:
        row.update(now=round(low, 3) if valve else row["now"], minutes_to_limit=0.0,
                   limit_side="low", status=reached)
        return row

    significant = abs(slope) > SLOPE_T * se
    if slope > 0 and high is not None and significant:
        side, gap = "high", high - now
    elif slope < 0 and low is not None and significant:
        side, gap = "low", now - low
    else:
        row["status"] = "not approaching a limit"
        return row

    hours = gap / abs(slope)
    if hours > horizon_hours:
        row.update(limit_side=side, status=f"moving toward its {side} limit, but not within {horizon_hours:g} h")
        return row
    row.update(minutes_to_limit=round(hours * 60.0, 1), limit_side=side,
               status=f"approaching its {side} limit")
    return row
