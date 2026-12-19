"""What each measurement means, in words, and which unit of the plant it belongs to.

The agent never sees a raw column name. Everything it reads about the plant is
assembled from this dictionary, so a reading in the evidence always arrives as
"Cooling water outlet temperature (reactor jacket, degC)" rather than
`cw_outlet_temp`. Keep it in step with `model.COLUMNS`.
"""

from __future__ import annotations

from dataclasses import dataclass


# The CSTR is this repo's own plant, so it has no published operating limits.
# These are design values chosen for it: wide enough that normal operation
# (and the noise on it) never reaches them, close enough that the larger faults
# do. Valve limits are simply the ends of travel.
_CSTR_LIMIT = "design value for this simulated plant, not from a published source"
_TRAVEL = "end of valve travel"


@dataclass(frozen=True)
class Variable:
    key: str
    label: str
    unit: str
    unit_of_plant: str      # reactor | jacket | separator | feed | recycle
    kind: str               # measurement | manipulated
    note: str = ""
    # Operating limits, if any are on file, and where they come from. None
    # means no limit is known on that side, not that the reading is unbounded.
    low: float | None = None
    high: float | None = None
    limit_source: str = ""


VARIABLES: dict[str, Variable] = {
    v.key: v
    for v in [
        Variable("feed_a_flow", "A feed flow", "kmol/h", "feed", "measurement"),
        Variable("feed_b_flow", "B feed flow", "kmol/h", "feed", "measurement"),
        Variable("reactor_temp", "Reactor temperature", "degC", "reactor", "measurement",
                 "Controlled at 94 degC by the cooling water valve.",
                 high=110.0, limit_source=_CSTR_LIMIT),
        Variable("reactor_pressure", "Reactor pressure", "kPa", "reactor", "measurement",
                 "Controlled at 2700 kPa by the purge valve. Rises when unreacted A accumulates.",
                 low=2000.0, high=2900.0, limit_source=_CSTR_LIMIT),
        Variable("reactor_level", "Reactor level", "%", "reactor", "measurement",
                 "Controlled at 65% by the product valve.",
                 low=30.0, high=90.0, limit_source=_CSTR_LIMIT),
        Variable("cw_inlet_temp", "Cooling water inlet temperature", "degC", "jacket", "measurement",
                 "Supply side. Set by the utility system, not by this unit."),
        Variable("cw_outlet_temp", "Cooling water outlet temperature", "degC", "jacket", "measurement",
                 "With inlet temperature and flow, gives the heat actually removed."),
        Variable("cw_flow", "Cooling water flow", "m3/h", "jacket", "measurement"),
        Variable("product_flow", "Product flow", "kmol/h", "separator", "measurement"),
        Variable("product_purity", "Product purity", "mol frac C", "separator", "measurement"),
        Variable("sep_temp", "Separator temperature", "degC", "separator", "measurement",
                 high=85.0, limit_source=_CSTR_LIMIT),
        Variable("sep_level", "Separator level", "%", "separator", "measurement",
                 low=25.0, high=90.0, limit_source=_CSTR_LIMIT),
        Variable("purge_flow", "Purge flow", "kmol/h", "reactor", "measurement"),
        Variable("recycle_flow", "Recycle flow", "kmol/h", "recycle", "measurement"),
        Variable("reactor_conc_a", "Unreacted A in the reactor", "mol frac", "reactor", "measurement"),
        Variable("cw_valve", "Cooling water valve", "%", "jacket", "manipulated",
                 "Opens to remove more heat. A large sustained move means the loop is fighting something.",
                 low=0.0, high=100.0, limit_source=_TRAVEL),
        *[Variable(k, label, "%", unit, "manipulated", low=0.0, high=100.0, limit_source=_TRAVEL)
          for k, label, unit in [("product_valve", "Product valve", "separator"),
                                 ("purge_valve", "Purge valve", "reactor"),
                                 ("feed_b_valve", "B feed valve", "feed")]],
    ]
}

PLANT_DESCRIPTION = """\
The unit is a cooled continuous stirred-tank reactor feeding a flash separator.

Two feeds enter the reactor: an A feed and a B feed, both at about 80 degC. The
reaction A + B -> C is exothermic. Heat is removed by cooling water through a
jacket; the cooling water supply arrives at about 25 degC from the site utility
system. Liquid leaves the reactor to a separator, which produces the product
stream. Vapour is purged to hold pressure, and the rest returns as recycle.

Four control loops hold the plant steady:
  - Reactor temperature at 94 degC, by moving the cooling water valve.
  - Reactor level at 65%, by moving the product valve.
  - Reactor pressure at 2700 kPa, by moving the purge valve.
  - B-to-A feed ratio at 1.0, by moving the B feed valve.

Because the loops act, a disturbance usually shows up first as a controller
working harder, and only then as the controlled variable moving. A valve sitting
far from its usual position is evidence about the cause, not a cause itself.

There is no feed temperature instrument. A change in feed enthalpy has to be
inferred from the energy balance around the reactor and jacket.
"""


def describe(key: str) -> str:
    v = VARIABLES.get(key)
    if v is None:
        # Not a CSTR column: try the Tennessee Eastman names. The keys do not
        # collide, so one lookup serves both plants.
        from faultlab.plant import tep_dictionary
        return tep_dictionary.describe(key) or key
    return f"{v.label} ({v.unit_of_plant}, {v.unit})"


def lookup(key: str) -> Variable | None:
    """The Variable for a column of either plant, or None."""
    from faultlab.plant import tep_dictionary
    return VARIABLES.get(key) or tep_dictionary.VARIABLES.get(key)
