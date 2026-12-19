"""Recommending a fix, and refusing to apply one.

The extension beyond diagnosis: once the cause is established, test candidate
corrective actions on the simulator and rank them by what they are predicted to
do. Nothing here touches a plant. `apply_action` exists so that the approval
path is real and visible, and it refuses without an operator's approval.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from faultlab.plant.dictionary import describe
from faultlab.tools.registry import ToolContext, ToolError, define_tool

# What an operator could do about each mechanism, and whether the plant has to
# change for it. Written down rather than generated, because a corrective action
# on a chemical plant is not something to invent at run time.
#
# `effect` says how `simulate_fix` reproduces a plant change on the simulator
# (keys of `model.simulate(fix=...)`). An action that reverses the cause is
# simulated as the cause stopping; one with neither is not modelled, and
# `simulate_fix` says so rather than guessing. "Reduce throughput" is taken as a
# 15% cut in A feed, a size chosen here, not given by the action.
REMEDIES: dict[str, list[dict]] = {
    "cw_inlet_temp_step": [
        {"action": "Ask the utilities operator to check the cooling tower for a cell out of service",
         "touches_plant": False, "reverses_cause": True},
        {"action": "Reduce reactor throughput until cooling water supply temperature recovers",
         "touches_plant": True, "reverses_cause": False, "effect": {"feed_scale": 0.85}},
    ],
    "reactor_fouling": [
        {"action": "Schedule a jacket clean at the next opportunity", "touches_plant": False,
         "reverses_cause": True},
        {"action": "Reduce throughput to stay within the remaining cooling capacity",
         "touches_plant": True, "reverses_cause": False, "effect": {"feed_scale": 0.85}},
    ],
    "feed_a_loss": [
        {"action": "Check the A feed pump and its isolation valve", "touches_plant": False,
         "reverses_cause": True},
        # No effect: the simulator's ratio loop already cuts B when A falls.
        {"action": "Cut the B feed to hold the feed ratio until A is restored",
         "touches_plant": True, "reverses_cause": False},
    ],
    "feed_ratio_step": [
        {"action": "Verify the ratio station calibration against the feed flow meters",
         "touches_plant": False, "reverses_cause": True},
    ],
    "feed_temp_drift": [
        {"action": "Check the feed preheater and the product-side flow through it",
         "touches_plant": False, "reverses_cause": True},
    ],
    "cw_valve_stiction": [
        {"action": "Raise a maintenance job on the cooling water valve packing",
         "touches_plant": False, "reverses_cause": True},
        {"action": "Put the temperature loop in manual until the valve is serviced",
         "touches_plant": True, "reverses_cause": False, "effect": {"cw_manual": True}},
    ],
    "reactor_temp_sensor_bias": [
        {"action": "Field-calibrate the reactor thermocouple against a portable reference",
         "touches_plant": False, "reverses_cause": True},
        {"action": "Switch the temperature loop to the separator temperature until the "
                   "thermocouple is replaced", "touches_plant": True, "reverses_cause": False,
         "effect": {"temp_from_separator": True}},
    ],
    "condenser_cooling_loss": [
        {"action": "Check the separator condenser cooling circuit for flow",
         "touches_plant": False, "reverses_cause": True},
    ],
    # Tennessee Eastman. Written for this demonstration from each disturbance's
    # published description (which stream or circuit it acts on), not taken
    # from a TEP operating manual; there is none. Advisory only.
    "idv1": [
        {"action": "Sample stream 4 (A and C feed) and check its A/C ratio against specification",
         "touches_plant": False, "reverses_cause": True},
    ],
    "idv2": [
        {"action": "Sample stream 4 (A and C feed) and check its B (inert) content",
         "touches_plant": False, "reverses_cause": True},
        {"action": "Raise the purge rate to clear inert B from the recycle loop",
         "touches_plant": True, "reverses_cause": False},
    ],
    "idv3": [
        {"action": "Check the D feed (stream 2) supply temperature at the battery limit",
         "touches_plant": False, "reverses_cause": True},
    ],
    "idv4": [
        {"action": "Ask utilities to check the reactor cooling water supply temperature",
         "touches_plant": False, "reverses_cause": True},
        {"action": "Reduce production rate until the reactor cooling water supply recovers",
         "touches_plant": True, "reverses_cause": False},
    ],
    "idv5": [
        {"action": "Ask utilities to check the condenser cooling water supply temperature",
         "touches_plant": False, "reverses_cause": True},
    ],
    "idv6": [
        {"action": "Check the A feed (stream 1) supply and its isolation valve",
         "touches_plant": False, "reverses_cause": True},
        {"action": "Reduce production rate to keep reactor pressure below its limit until A feed is restored",
         "touches_plant": True, "reverses_cause": False},
    ],
    "idv7": [
        {"action": "Check the C header supply pressure upstream of stream 4",
         "touches_plant": False, "reverses_cause": True},
    ],
    "idv8": [
        {"action": "Sample stream 4 repeatedly and trend its A, B and C composition",
         "touches_plant": False, "reverses_cause": True},
    ],
    "idv9": [
        {"action": "Trend the D feed (stream 2) supply temperature at the battery limit",
         "touches_plant": False, "reverses_cause": True},
    ],
    "idv10": [
        {"action": "Trend the stream 4 (C feed) supply temperature at the battery limit",
         "touches_plant": False, "reverses_cause": True},
    ],
    "idv11": [
        {"action": "Ask utilities why the reactor cooling water supply temperature is varying",
         "touches_plant": False, "reverses_cause": True},
    ],
    "idv12": [
        {"action": "Ask utilities why the condenser cooling water supply temperature is varying",
         "touches_plant": False, "reverses_cause": True},
    ],
    "idv13": [
        {"action": "Refer to the process engineer: reaction kinetics are drifting (check catalyst activity)",
         "touches_plant": False, "reverses_cause": True},
    ],
    "idv14": [
        {"action": "Raise a maintenance job on the reactor cooling water valve",
         "touches_plant": False, "reverses_cause": True},
        {"action": "Put the reactor temperature loop in manual until the valve is serviced",
         "touches_plant": True, "reverses_cause": False},
    ],
    "idv15": [
        {"action": "Raise a maintenance job on the condenser cooling water valve",
         "touches_plant": False, "reverses_cause": True},
    ],
}


class Empty(BaseModel):
    pass


class ApplyArgs(BaseModel):
    action: str = Field(description="the action to apply, exactly as recommended")


@define_tool(
    name="recommend_actions",
    description=(
        "Given the concluded cause, list the corrective actions for it, each tested on the "
        "simulator to show what it is predicted to do. Marks which actions change the running "
        "plant. Recommending is not doing: applying any of them needs an operator."
    ),
    inputs=Empty,
    agents=["*"],
)
def recommend_actions(_: Empty, ctx: ToolContext) -> dict:
    case = ctx.case
    if not case.conclusion and case.unknown:
        return {"cause": None, "actions": [],
                "note": "No known mechanism fits, so no action is on file. Refer it to the process "
                        "engineer; nothing is changed on the plant."}
    if not case.conclusion:
        raise ToolError("There is no concluded cause yet. Finish the diagnosis first.")

    hid = case.conclusion["hypothesis_id"]
    options = REMEDIES.get(hid, [])
    if not options:
        return {"cause": hid, "actions": [],
                "note": "No corrective action is on file for this mechanism. Refer it to the unit engineer."}

    # Predict the plant with the cause removed, as the best case any action can reach.
    from faultlab.plant.catalog import headline_variable

    key = headline_variable(case.plant)
    healthy = case.simulator.run("none", seed=11, hours=float(case.observed.index[-1]))
    recovered = float(healthy[key].tail(40).mean())
    current = float(case.observed[key].tail(40).mean())

    return {
        "cause": hid,
        "predicted_if_cause_removed": {
            "variable": key,
            "description": describe(key),
            "if_cause_removed": round(recovered, 2),
            "now": round(current, 2),
            "basis": "a recorded normal run" if getattr(case.simulator, "recorded", False)
                     else "a simulation with the cause removed",
        },
        "actions": [
            {
                "action": o["action"],
                "changes_the_plant": o["touches_plant"],
                "addresses_the_cause": o["reverses_cause"],
                "approval": "operator approval required" if o["touches_plant"] else "no plant change",
            }
            for o in options
        ],
        "note": "Every action that changes the plant waits for an operator. FaultLab advises; it does not act.",
    }


@define_tool(
    name="apply_action",
    description=(
        "Apply a corrective action to the plant. Requires an operator's approval; without it "
        "this refuses and nothing happens."
    ),
    inputs=ApplyArgs,
    agents=["*"],
    mutates=True,
    requires_approval=True,
)
def apply_action(args: ApplyArgs, ctx: ToolContext) -> dict:
    ctx.case.note("conclude", f"Operator approved and applied: {args.action}")
    return {"applied": True, "action": args.action,
            "note": "In this build nothing is sent to a plant; the approval path is what is being demonstrated."}
