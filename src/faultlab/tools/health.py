"""Is each instrument behaving like an instrument? Read-only.

`check_sensor_health` looks at every measurement after the alarm and flags the
ways a transmitter visibly fails:

    frozen      the same value repeated for longer than it ever is in normal
                operation (an analyser that holds between samples is allowed
                its usual hold)
    flatlined   the reading has stopped varying: spread below a tenth of normal
    too noisy   sample-to-sample scatter more than three times normal
    out of range  a value the quantity cannot physically take (a level
                outside 0-100%, a negative flow, a mole fraction above 1),
                beyond what measurement noise and normal operation explain

One pattern is not an instrument fault and is reported separately: many
readings freezing on the same sample. No set of independent transmitters fails
in step; the plant, or the recording of it, has stopped. In the recorded TEP
runs this happens when reactor pressure reaches 3000 kPa, Downs and Vogel's
shutdown limit (every IDV 6 and IDV 18 testing run, for instance).

Valves are controller outputs, not sensors, so they are not checked here.

Why this is not a physics check (`science/physics.py`): a check there may rule a
cause out, and nothing this tool sees can do that soundly. A sensor *bias* --
the only instrument fault in either catalogue -- reads smoothly, with normal
noise and in range, so a clean bill of health says nothing against it. And a
flag cannot rule out a process cause either: a noisier reading can be a noisier
process (TEP's random-variation disturbances are exactly that), a flatlined
flow can be a flow that really stopped (TEP IDV 6, the loss of A feed, flatlines
the A feed flow reading in every testing run), and a failed instrument can sit
on a plant with a real process fault. So the result is
advice to the operator about which readings to trust, and it changes nothing
in the case.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from faultlab.plant.dictionary import describe, lookup
from faultlab.tools.registry import ToolContext, define_tool

FLAT_RATIO = 0.1
NOISY_RATIO = 3.0
MIN_FROZEN_SAMPLES = 5          # 15 minutes at the 3-minute sample interval
RANGE_NOISE_MARGIN = 4.0        # noise standard deviations allowed past a physical bound
COMMON_FREEZE = 5               # this many readings freezing on one sample is the plant, not sensors

_FLOWS = {"kmol/h", "kscmh", "kg/h", "m3/h", "kW"}
_BOUNDS = {"%": (0.0, 100.0), "mol %": (0.0, 100.0), "mol frac": (0.0, 1.0), "mol frac C": (0.0, 1.0)}


class Empty(BaseModel):
    pass


@define_tool(
    name="check_sensor_health",
    description=(
        "Check every measurement after the alarm for signs of a failed instrument: frozen, "
        "flatlined, too noisy, or physically out of range. Read-only advice on which readings to "
        "trust; it does not rule causes in or out (a biased sensor passes every one of these checks)."
    ),
    inputs=Empty,
    agents=["*"],
)
def check_sensor_health(_: Empty, ctx: ToolContext) -> dict:
    case = ctx.case
    df = case.observed
    onset = case.onset_hours
    post = df.loc[df.index >= onset]
    keys = [k for k in df.columns if (v := lookup(k)) is None or v.kind == "measurement"]

    stopped = _record_stops(post, keys)
    flags = []
    for k in keys:
        # Judge each sensor on the stretch before the plant stopped, if it did.
        seg = post.loc[post.index < stopped["from_hours"], k] if stopped else post[k]
        flags.extend(_check(k, seg.to_numpy(float), case.baseline[k].to_numpy(float)))
    return {
        "window_hours": [round(float(post.index[0]), 3), round(float(post.index[-1]), 3)] if len(post) else [],
        "sensors_checked": len(keys),
        "healthy": not flags,
        "flags": flags,
        "record_stops": stopped,
        "note": ("Instrument health only. It does not rule any cause in or out: a biased sensor passes "
                 "all of these checks, and a noisier reading can mean a noisier process."),
    }


def _check(key: str, post: np.ndarray, base: np.ndarray) -> list[dict]:
    if len(post) < 2 * MIN_FROZEN_SAMPLES or len(base) < 2 * MIN_FROZEN_SAMPLES:
        return []
    out = []

    def flag(problem: str, detail: str) -> None:
        out.append({"variable": key, "description": describe(key), "problem": problem, "detail": detail})

    base_run, post_run = _longest_repeat(base), _longest_repeat(post)
    frozen = post_run >= max(MIN_FROZEN_SAMPLES, 2 * base_run + 1)
    if frozen:
        flag("frozen", f"the same value {post_run} samples in a row; normal operation never "
                       f"repeats one more than {base_run}")

    base_sd, post_sd = float(np.std(base)), float(np.std(post))
    if not frozen and base_sd > 0 and post_sd < FLAT_RATIO * base_sd:
        flag("flatlined", f"spread {post_sd:.3g} against {base_sd:.3g} in normal operation: a dead "
                          "transmitter, or a flow that has really stopped")

    base_noise, post_noise = _noise(base), _noise(post)
    if base_noise > 0 and post_noise > NOISY_RATIO * base_noise:
        flag("too noisy", f"sample-to-sample scatter {post_noise / base_noise:.1f}x normal: a failing "
                          "transmitter, or a process that has genuinely become more variable")

    lo, hi = _physical_bounds(key)
    margin = RANGE_NOISE_MARGIN * base_noise
    # Never flag what normal operation itself does (TEP's D-in-product analyser
    # reads slightly below zero in fault-free runs).
    lo = None if lo is None else min(lo, float(base.min()))
    hi = None if hi is None else max(hi, float(base.max()))
    if lo is not None and post.min() < lo - margin:
        flag("out of range", f"reads {post.min():.4g}, below the physical minimum {lo:g}")
    if hi is not None and post.max() > hi + margin:
        flag("out of range", f"reads {post.max():.4g}, above the physical maximum {hi:g}")
    return out


def _record_stops(post, keys) -> dict | None:
    """When many readings stop changing on the same sample and stay that way."""
    starts: dict[float, list[str]] = {}
    for k in keys:
        x = post[k].to_numpy(float)
        moving = np.flatnonzero(np.diff(x) != 0)
        tail = len(x) - 1 - (moving[-1] + 1 if moving.size else 0)
        if moving.size and tail >= MIN_FROZEN_SAMPLES:
            starts.setdefault(float(post.index[moving[-1] + 1]), []).append(k)
    if not starts:
        return None
    t, frozen = max(starts.items(), key=lambda kv: len(kv[1]))
    if len(frozen) < COMMON_FREEZE:
        return None
    return {"from_hours": round(t, 3), "readings": len(frozen), "variables": frozen,
            "meaning": ("These readings all stop changing on the same sample and never move again. "
                        "Independent instruments do not fail in step: the plant, or the recording of it, "
                        "stopped here. Nothing after this time is evidence about the cause.")}


def _longest_repeat(x: np.ndarray) -> int:
    """Length of the longest run of exactly equal consecutive values."""
    if len(x) == 0:
        return 0
    change = np.flatnonzero(np.diff(x) != 0)
    edges = np.concatenate(([-1], change, [len(x) - 1]))
    return int(np.diff(edges).max())


def _noise(x: np.ndarray) -> float:
    """Measurement scatter from first differences, which slow process moves barely touch."""
    return float(np.std(np.diff(x)) / np.sqrt(2.0)) if len(x) > 2 else 0.0


def _physical_bounds(key: str) -> tuple[float | None, float | None]:
    var = lookup(key)
    if var is None:
        return None, None
    if var.unit in _BOUNDS:
        return _BOUNDS[var.unit]
    if var.unit in _FLOWS:
        return 0.0, None
    return None, None

