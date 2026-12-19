"""What each Tennessee Eastman measurement means, and what each IDV disturbance is.

The companion of `dictionary.py` for the TEP plant. Names, units and disturbance
descriptions follow the tables in Downs and Vogel (1993), "A plant-wide industrial
process control problem", Computers & Chemical Engineering 17(3):245-255, as
reproduced in the Rieth et al. (2017) dataset documentation. Column keys are the
ones in that dataset: xmeas_1..xmeas_41 and xmv_1..xmv_11 (xmv_12, agitator
speed, is held constant and not recorded).

Where a name is commonly given two ways in the literature, the comment says so
rather than picking silently.
"""

from __future__ import annotations

from dataclasses import dataclass

from faultlab.plant.dictionary import Variable

_C = "mol %"

# Normal operating limits from Downs and Vogel (1993), Table 6 "Process operating
# constraints", checked against the paper's PDF (users.abo.fi/khaggblo/RS/Downs.pdf)
# and the copy of the table in Jamsa (2018, Aalto University thesis). Table 6 also
# gives shutdown limits (3000 kPa, 175 degC, and level limits in m3); the normal
# ones are used because they are the ones an operator is asked to stay inside.
_DV = "Downs and Vogel (1993), Table 6, normal operating limit"
_TRAVEL = "end of valve travel"

VARIABLES: dict[str, Variable] = {
    v.key: v
    for v in [
        Variable("xmeas_1", "A feed flow (stream 1)", "kscmh", "feed", "measurement"),
        Variable("xmeas_2", "D feed flow (stream 2)", "kg/h", "feed", "measurement"),
        Variable("xmeas_3", "E feed flow (stream 3)", "kg/h", "feed", "measurement"),
        Variable("xmeas_4", "A and C feed flow (stream 4)", "kscmh", "feed", "measurement",
                 "Stream 4 enters the stripper, not the reactor directly."),
        Variable("xmeas_5", "Recycle flow (stream 8)", "kscmh", "compressor", "measurement"),
        Variable("xmeas_6", "Reactor feed rate (stream 6)", "kscmh", "reactor", "measurement"),
        Variable("xmeas_7", "Reactor pressure", "kPa gauge", "reactor", "measurement",
                 "Normal operating limit 2895 kPa; shutdown limit 3000 kPa.",
                 high=2895.0, limit_source=_DV),
        Variable("xmeas_8", "Reactor level", "%", "reactor", "measurement",
                 low=50.0, high=100.0, limit_source=_DV),
        Variable("xmeas_9", "Reactor temperature", "degC", "reactor", "measurement",
                 "Held by the reactor cooling water flow. Normal operating limit 150 degC; shutdown 175 degC.",
                 high=150.0, limit_source=_DV),
        # Purge leaves the vapour recycle loop downstream of the separator.
        Variable("xmeas_10", "Purge rate (stream 9)", "kscmh", "separator", "measurement"),
        Variable("xmeas_11", "Product separator temperature", "degC", "separator", "measurement"),
        Variable("xmeas_12", "Product separator level", "%", "separator", "measurement",
                 low=30.0, high=100.0, limit_source=_DV),
        Variable("xmeas_13", "Product separator pressure", "kPa gauge", "separator", "measurement"),
        Variable("xmeas_14", "Product separator underflow (stream 10)", "m3/h", "separator", "measurement"),
        Variable("xmeas_15", "Stripper level", "%", "stripper", "measurement",
                 low=30.0, high=100.0, limit_source=_DV),
        Variable("xmeas_16", "Stripper pressure", "kPa gauge", "stripper", "measurement"),
        Variable("xmeas_17", "Stripper underflow (stream 11)", "m3/h", "stripper", "measurement",
                 "The product leaving the plant."),
        Variable("xmeas_18", "Stripper temperature", "degC", "stripper", "measurement"),
        Variable("xmeas_19", "Stripper steam flow", "kg/h", "stripper", "measurement"),
        Variable("xmeas_20", "Compressor work", "kW", "compressor", "measurement"),
        Variable("xmeas_21", "Reactor cooling water outlet temperature", "degC", "reactor", "measurement",
                 "With the cooling water valve, shows how hard the reactor cooling is working."),
        # Downs and Vogel call this the "separator cooling water outlet temperature";
        # the cooling water in question is the condenser's, so many later papers
        # call it the condenser cooling water outlet temperature. Same instrument.
        Variable("xmeas_22", "Condenser cooling water outlet temperature", "degC", "condenser", "measurement",
                 "Listed by Downs and Vogel as the separator cooling water outlet temperature."),
        # Analysers. Reactor feed (stream 6) and purge gas (stream 9) are sampled
        # every 0.1 h, product (stream 11) every 0.25 h, each with a dead time.
        *[Variable(f"xmeas_{22 + i}", f"Component {c} in reactor feed (stream 6)", _C, "feed", "measurement",
                   "Analyser: sampled, not continuous.")
          for i, c in enumerate("ABCDEF", start=1)],
        *[Variable(f"xmeas_{28 + i}", f"Component {c} in purge gas (stream 9)", _C, "separator", "measurement",
                   "Analyser: sampled, not continuous.")
          for i, c in enumerate("ABCDEFGH", start=1)],
        *[Variable(f"xmeas_{36 + i}", f"Component {c} in product (stream 11)", _C, "stripper", "measurement",
                   "Analyser: sampled, not continuous.")
          for i, c in enumerate("DEFGH", start=1)],
        Variable("xmv_1", "D feed flow valve (stream 2)", "%", "feed", "manipulated", low=0.0, high=100.0, limit_source=_TRAVEL),
        Variable("xmv_2", "E feed flow valve (stream 3)", "%", "feed", "manipulated", low=0.0, high=100.0, limit_source=_TRAVEL),
        Variable("xmv_3", "A feed flow valve (stream 1)", "%", "feed", "manipulated", low=0.0, high=100.0, limit_source=_TRAVEL),
        Variable("xmv_4", "A and C feed flow valve (stream 4)", "%", "feed", "manipulated", low=0.0, high=100.0, limit_source=_TRAVEL),
        Variable("xmv_5", "Compressor recycle valve", "%", "compressor", "manipulated", low=0.0, high=100.0, limit_source=_TRAVEL),
        Variable("xmv_6", "Purge valve (stream 9)", "%", "separator", "manipulated", low=0.0, high=100.0, limit_source=_TRAVEL),
        Variable("xmv_7", "Separator pot liquid flow valve (stream 10)", "%", "separator", "manipulated", low=0.0, high=100.0, limit_source=_TRAVEL),
        Variable("xmv_8", "Stripper liquid product flow valve (stream 11)", "%", "stripper", "manipulated", low=0.0, high=100.0, limit_source=_TRAVEL),
        Variable("xmv_9", "Stripper steam valve", "%", "stripper", "manipulated", low=0.0, high=100.0, limit_source=_TRAVEL),
        Variable("xmv_10", "Reactor cooling water flow valve", "%", "reactor", "manipulated",
                 "Opens to remove more heat from the reactor.", low=0.0, high=100.0, limit_source=_TRAVEL),
        Variable("xmv_11", "Condenser cooling water flow valve", "%", "condenser", "manipulated", low=0.0, high=100.0, limit_source=_TRAVEL),
    ]
}


@dataclass(frozen=True)
class Disturbance:
    id: str               # idv1 .. idv20, the folder name in data/tep
    idv: int
    label: str            # plain English, for screens
    description: str      # as published (Downs and Vogel 1993, Table 8)
    type: str             # step | random variation | slow drift | sticking | unknown
    kind: str             # process | actuator | unknown, for the hypothesis
    cause_disclosed: bool = True
    nearly_undetectable: bool = False
    # Measurements that sit on the disturbed stream or loop, read off the
    # description. Used only to decide which hypothesis to test first, never to
    # score one. A judgement from the process flowsheet, not a published list.
    watch: tuple[str, ...] = ()


_D = [
    Disturbance("idv1", 1, "A/C feed ratio step",
                "A/C feed ratio, B composition constant (stream 4)", "step", "process",
                watch=("xmeas_1", "xmeas_4", "xmv_3", "xmv_4", "xmeas_23", "xmeas_25")),
    Disturbance("idv2", 2, "B composition step",
                "B composition, A/C ratio constant (stream 4)", "step", "process",
                watch=("xmeas_24", "xmeas_30", "xmeas_10", "xmv_6")),
    Disturbance("idv3", 3, "D feed temperature step",
                "D feed temperature (stream 2)", "step", "process",
                nearly_undetectable=True, watch=("xmeas_9", "xmeas_21", "xmv_10")),
    Disturbance("idv4", 4, "Reactor cooling water inlet temperature step",
                "Reactor cooling water inlet temperature", "step", "process",
                watch=("xmv_10", "xmeas_9", "xmeas_21")),
    Disturbance("idv5", 5, "Condenser cooling water inlet temperature step",
                "Condenser cooling water inlet temperature", "step", "process",
                watch=("xmv_11", "xmeas_22", "xmeas_11", "xmeas_13")),
    Disturbance("idv6", 6, "A feed loss",
                "A feed loss (stream 1)", "step", "process",
                watch=("xmeas_1", "xmv_3", "xmeas_7", "xmeas_23")),
    Disturbance("idv7", 7, "C header pressure loss",
                "C header pressure loss - reduced availability (stream 4)", "step", "process",
                watch=("xmeas_4", "xmv_4", "xmeas_25")),
    Disturbance("idv8", 8, "A, B, C feed composition varies",
                "A, B, C feed composition (stream 4)", "random variation", "process",
                watch=("xmeas_23", "xmeas_24", "xmeas_25", "xmeas_29", "xmeas_30", "xmeas_31")),
    Disturbance("idv9", 9, "D feed temperature varies",
                "D feed temperature (stream 2)", "random variation", "process",
                nearly_undetectable=True, watch=("xmeas_9", "xmeas_21", "xmv_10")),
    Disturbance("idv10", 10, "C feed temperature varies",
                "C feed temperature (stream 4)", "random variation", "process",
                watch=("xmeas_18", "xmeas_19", "xmv_9", "xmeas_16")),
    Disturbance("idv11", 11, "Reactor cooling water inlet temperature varies",
                "Reactor cooling water inlet temperature", "random variation", "process",
                watch=("xmv_10", "xmeas_9", "xmeas_21")),
    Disturbance("idv12", 12, "Condenser cooling water inlet temperature varies",
                "Condenser cooling water inlet temperature", "random variation", "process",
                watch=("xmv_11", "xmeas_22", "xmeas_11")),
    Disturbance("idv13", 13, "Reaction kinetics drift",
                "Reaction kinetics", "slow drift", "process",
                watch=("xmeas_7", "xmeas_9", "xmeas_21", "xmv_10", "xmeas_13", "xmeas_16")),
    Disturbance("idv14", 14, "Reactor cooling water valve sticking",
                "Reactor cooling water valve", "sticking", "actuator",
                watch=("xmv_10", "xmeas_9", "xmeas_21")),
    Disturbance("idv15", 15, "Condenser cooling water valve sticking",
                "Condenser cooling water valve", "sticking", "actuator",
                nearly_undetectable=True, watch=("xmv_11", "xmeas_22", "xmeas_11")),
    *[Disturbance(f"idv{k}", k, f"Unknown disturbance {k}", "Unknown", "unknown", "unknown",
                  cause_disclosed=False) for k in range(16, 21)],
]

DISTURBANCES: dict[str, Disturbance] = {d.id: d for d in _D}

SCORED = [d.id for d in _D if d.cause_disclosed]                       # idv1-15
UNDETECTABLE = [d.id for d in _D if d.nearly_undetectable]             # idv3, 9, 15
UNDISCLOSED = [d.id for d in _D if not d.cause_disclosed]              # idv16-20

# Which faults the agent may know about. The single place the split is set:
# the catalogue, the recorded library, the abstain calibration, the evaluation
# and the web page all read it. A fault outside the active split is never
# proposed, and its training runs are never opened, so its testing runs are
# genuinely unseen and the honest answer to them is "nothing known fits".
#   even  the default: IDV 2, 4, 6, 8, 10, 12, 14 known; 1, 5, 7, 11, 13 hidden.
#   all   every detectable disclosed fault known, the evaluation before the split.
SPLITS: dict[str, tuple[str, ...]] = {
    "even": ("idv2", "idv4", "idv6", "idv8", "idv10", "idv12", "idv14"),
    "all": tuple(f for f in SCORED if f not in UNDETECTABLE),
}
DEFAULT_SPLIT = "even"
KNOWN_FAULTS: tuple[str, ...] = SPLITS[DEFAULT_SPLIT]
UNKNOWN_FAULTS: tuple[str, ...] = ("idv1", "idv5", "idv7", "idv11", "idv13")
EXCLUDED: tuple[str, ...] = tuple(UNDETECTABLE)                        # idv3, 9, 15


def known_faults(split: str | None = None) -> tuple[str, ...]:
    return SPLITS[split or DEFAULT_SPLIT]

PLANT_DESCRIPTION = """\
The Tennessee Eastman process (Downs and Vogel, 1993) is a model of a real
chemical plant with five major units: a reactor, a product condenser, a
vapour-liquid separator, a recycle compressor and a product stripper.

Gaseous reactants A, C, D and E and an inert B are fed to the reactor, where
they form liquid products G and H, and a by-product F. The reactions are
exothermic; the reactor has an internal cooling bundle supplied with cooling
water. The reactor product leaves as vapour, is cooled in the condenser (which
has its own cooling water) and is split in the separator. Uncondensed vapour
returns to the reactor through the compressor, with a purge to remove inerts
and by-product. Condensed liquid goes to the stripper, where stream 4 (A and C)
strips out remaining reactants and the product G and H leaves at the bottom.

There are 41 measurements and 11 manipulated valves in this record. The plant
runs under closed-loop control, so a disturbance often appears first as a valve
moving, then as the controlled measurement drifting. Twenty disturbances (IDV 1
to 20) are defined; the causes of IDV 16 to 20 were never disclosed.
"""


def describe(key: str) -> str | None:
    v = VARIABLES.get(key)
    if v is None:
        return None
    return f"{v.label} ({v.unit_of_plant}, {v.unit})"
