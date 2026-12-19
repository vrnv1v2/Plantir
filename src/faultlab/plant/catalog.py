"""Which plant is being investigated, and what that plant can do wrong.

Two plants are supported. `cstr` is the in-repo simulator (`model.py`); `tep` is
the Tennessee Eastman process as recorded by Rieth et al. (2017). Tools ask this
module, never a plant module directly, for the list of mechanisms and the plant
description, so the investigation loop does not care which plant it is on.
"""

from __future__ import annotations

from faultlab.plant import dictionary, model, tep_dictionary

PLANTS = ("cstr", "tep")

# Which measurements sit on each CSTR mechanism's own loop. Used only to order
# the tests, never to score them.
_CSTR_WATCH = {
    "cw_inlet_temp_step": {"cw_inlet_temp", "cw_outlet_temp", "cw_flow", "cw_valve"},
    "reactor_fouling": {"cw_valve", "cw_flow", "reactor_temp"},
    "feed_temp_drift": {"cw_valve", "reactor_temp"},
    "feed_a_loss": {"feed_a_flow", "reactor_level", "reactor_pressure", "product_valve"},
    "feed_ratio_step": {"feed_b_flow", "feed_b_valve", "reactor_pressure"},
    "cw_valve_stiction": {"cw_valve", "reactor_temp"},
    "reactor_temp_sensor_bias": {"reactor_temp", "cw_valve", "purge_valve"},
    "condenser_cooling_loss": {"sep_temp", "sep_level"},
}


def mechanisms(plant: str = "cstr", known: tuple[str, ...] | None = None) -> list[dict]:
    """The mechanisms the agent may propose, excluding normal operation.

    On TEP only the known faults (`tep_dictionary.KNOWN_FAULTS` unless `known`
    names another split): the others are what the agent must meet unseen.
    """
    if plant == "tep":
        known = tep_dictionary.KNOWN_FAULTS if known is None else known
        return [
            {"id": d.id, "label": d.label, "kind": d.kind, "type": d.type,
             "description": d.description, "cause_disclosed": d.cause_disclosed,
             "nearly_undetectable": d.nearly_undetectable,
             "onset": "gradual" if d.type in ("slow drift",) else "sudden"}
            for d in tep_dictionary.DISTURBANCES.values() if d.id in known
        ]
    return [
        {"id": d.id, "label": d.label, "kind": d.kind,
         "onset": "gradual" if d.ramp_hours else "sudden"}
        for d in model.DISTURBANCES.values() if d.id != "none"
    ]


def mechanism(plant: str, mid: str) -> dict | None:
    """Describe one mechanism, known or not: a lookup, not a listing."""
    known = tuple(tep_dictionary.DISTURBANCES) if plant == "tep" else None
    return next((m for m in mechanisms(plant, known) if m["id"] == mid), None)


def literature_query(plant: str, mid: str) -> str:
    """The words to look a mechanism up by: its name, published description and type."""
    m = mechanism(plant, mid) or {"label": mid}
    return " ".join(str(m.get(k, "")) for k in ("label", "description", "type")).strip()


def description(plant: str = "cstr") -> str:
    return tep_dictionary.PLANT_DESCRIPTION if plant == "tep" else dictionary.PLANT_DESCRIPTION


def watch(plant: str = "cstr") -> dict[str, set[str]]:
    if plant == "tep":
        return {d.id: set(d.watch) for d in tep_dictionary.DISTURBANCES.values()}
    return _CSTR_WATCH


def headline_variable(plant: str = "cstr") -> str:
    """The reading an operator watches first; used to say what a fix would restore."""
    return "xmeas_9" if plant == "tep" else "reactor_temp"
