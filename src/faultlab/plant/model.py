"""A small chemical plant, simulated from first principles.

This is FaultLab's laboratory. It is deliberately simple enough to read in one
sitting and physically honest enough that mass and energy balances hold, which
is what the physics checks in `faultlab.science.physics` rely on.

The unit is a cooled CSTR feeding a flash separator:

    A feed ---+
              |--> [ REACTOR ] --> [ SEPARATOR ] --+--> product
    B feed ---+        ^                           |
                       |                           +--> purge
                  cooling water                    |
                                                   +--> recycle to reactor

Reaction:  A + B -> C   (exothermic, Arrhenius kinetics)

Four PI loops hold the plant at its setpoints, so a disturbance shows up both in
the measurements and in how hard the controllers are working. That is what makes
diagnosis non-trivial: the controller hides the cause and spreads the effect.

Swap this for the real Tennessee Eastman simulator by implementing the same
`Simulator` protocol in `faultlab/plant/backends.py`. Nothing above this layer
knows which plant it is talking to.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Measured variables. `plant.py` carries the human-readable dictionary; keep the
# order here stable because the detector indexes columns positionally.
# --------------------------------------------------------------------------- #
MEASUREMENTS = [
    "feed_a_flow",        # kmol/h   A feed into the reactor
    "feed_b_flow",        # kmol/h   B feed into the reactor
    "reactor_temp",       # degC     reactor contents
    "reactor_pressure",   # kPa      reactor headspace
    "reactor_level",      # %        reactor liquid level
    "cw_inlet_temp",      # degC     cooling water entering the jacket
    "cw_outlet_temp",     # degC     cooling water leaving the jacket
    "cw_flow",            # m3/h     cooling water through the jacket
    "product_flow",       # kmol/h   liquid leaving the separator
    "product_purity",     # mol frac C in the product stream
    "sep_temp",           # degC     separator
    "sep_level",          # %        separator liquid level
    "purge_flow",         # kmol/h   vapour purge
    "recycle_flow",       # kmol/h   recycle back to the reactor
    "reactor_conc_a",     # mol frac unreacted A in the reactor
]

MANIPULATED = [
    "cw_valve",           # %        cooling water valve (reactor temp loop)
    "product_valve",      # %        product valve (reactor level loop)
    "purge_valve",        # %        purge valve (pressure loop)
    "feed_b_valve",       # %        B feed valve (feed ratio loop)
]

COLUMNS = MEASUREMENTS + MANIPULATED

SAMPLE_MINUTES = 3.0  # same sampling interval as the Tennessee Eastman benchmark


# --------------------------------------------------------------------------- #
# Disturbance catalogue. Each entry is a physical mechanism a process engineer
# would recognise; `knowledge/corpus` describes them in words for the agent.
#
# `kind` matters for the physics checks:
#   process  - the plant really is in a different state
#   sensor   - the plant is fine, an instrument is lying
#   actuator - the controller's hands are tied
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Disturbance:
    id: str
    label: str
    kind: str            # process | sensor | actuator
    magnitude: float = 1.0
    ramp_hours: float = 0.0  # 0 = step, >0 = linear ramp over this many hours


DISTURBANCES: dict[str, Disturbance] = {
    d.id: d
    for d in [
        Disturbance("none", "Normal operation", "process", 0.0),
        Disturbance("cw_inlet_temp_step", "Cooling water supply temperature step", "process", 1.0),
        Disturbance("feed_a_loss", "Loss of A feed", "process", 1.0),
        Disturbance("feed_ratio_step", "A/B feed ratio step", "process", 1.0),
        Disturbance("reactor_fouling", "Reactor heat-transfer fouling", "process", 1.0, ramp_hours=6.0),
        Disturbance("feed_temp_drift", "Feed temperature drift", "process", 1.0, ramp_hours=4.0),
        Disturbance("cw_valve_stiction", "Cooling water valve sticking", "actuator", 1.0),
        Disturbance("reactor_temp_sensor_bias", "Reactor temperature sensor bias", "sensor", 1.0),
        Disturbance("condenser_cooling_loss", "Separator condenser cooling loss", "process", 1.0),
    ]
}


# --------------------------------------------------------------------------- #
# Plant parameters and nominal steady state
# --------------------------------------------------------------------------- #
@dataclass
class PlantParams:
    # kinetics: r = k0 * exp(-Ea/(R*T)) * Ca * Cb
    # k0 is calibrated so the nominal point below is a true steady state.
    k0: float = 9.0e8           # 1/h
    ea_over_r: float = 7200.0   # K
    dH: float = -62.0e6         # J/kmol, exothermic
    cp_molar: float = 75_000.0  # J/(kmol K) feed

    # holdups and transport
    volume: float = 36.0        # m3 reactor liquid
    rho_cp: float = 2.4e6       # J/(m3 K) liquid
    ua_nominal: float = 2.48e6  # J/(h K) reactor-to-jacket heat transfer
    cw_rho_cp: float = 4.18e6   # J/(m3 K) cooling water
    cw_nominal: float = 12.0    # m3/h at 50% valve

    # feeds
    feed_a_nominal: float = 100.0   # kmol/h
    feed_b_nominal: float = 100.0   # kmol/h
    feed_a_frac: float = 0.30       # mol frac A in the A feed
    feed_b_frac: float = 0.28       # mol frac B in the B feed
    feed_temp: float = 80.0         # degC
    cw_inlet_temp: float = 25.0     # degC
    product_nominal: float = 100.0  # kmol/h at 50% valve
    purge_nominal: float = 12.0     # kmol/h at 40% valve

    # setpoints
    sp_reactor_temp: float = 94.0   # degC
    sp_reactor_level: float = 65.0  # %
    sp_pressure: float = 2700.0     # kPa
    sp_feed_ratio: float = 1.0      # B/A

    # controller gains (PI, acting on valve %)
    k_temp: float = 2.6
    ti_temp: float = 0.55
    k_level: float = 1.4
    ti_level: float = 1.6
    k_press: float = 0.9
    ti_press: float = 1.1
    k_ratio: float = 3.0
    ti_ratio: float = 0.6

    noise: float = 2.5          # multiplier on measurement noise


NOISE_SD = {
    "feed_a_flow": 0.45, "feed_b_flow": 0.45, "reactor_temp": 0.09,
    "reactor_pressure": 6.0, "reactor_level": 0.30, "cw_inlet_temp": 0.07,
    "cw_outlet_temp": 0.10, "cw_flow": 0.18, "product_flow": 0.45,
    "product_purity": 0.0016, "sep_temp": 0.11, "sep_level": 0.34,
    "purge_flow": 0.14, "recycle_flow": 0.38, "reactor_conc_a": 0.0022,
    "cw_valve": 0.16, "product_valve": 0.16, "purge_valve": 0.16, "feed_b_valve": 0.16,
}


@dataclass
class _State:
    t_reactor: float
    c_a: float
    c_b: float
    level: float
    pressure: float
    sep_level: float
    t_sep: float
    # controller integrators
    i_temp: float = 0.0
    i_level: float = 0.0
    i_press: float = 0.0
    i_ratio: float = 0.0
    # valve positions
    cw_valve: float = 50.0
    product_valve: float = 50.0
    purge_valve: float = 40.0
    feed_b_valve: float = 50.0
    # actuator fault memory
    stuck_at: float | None = None
    # where the cooling water valve was frozen when its loop went to manual
    manual_cw: float | None = None


def _nominal_state(p: PlantParams) -> _State:
    return _State(
        t_reactor=p.sp_reactor_temp, c_a=0.26, c_b=0.24,
        level=p.sp_reactor_level, pressure=p.sp_pressure,
        sep_level=50.0, t_sep=68.0,
    )


def _clip(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(min(hi, max(lo, x)))


# --------------------------------------------------------------------------- #
# The simulation itself
# --------------------------------------------------------------------------- #
def simulate(
    disturbance: str = "none",
    *,
    hours: float = 24.0,
    onset_hours: float | None = 8.0,
    seed: int = 0,
    params: PlantParams | None = None,
    magnitude: float = 1.0,
    fix: dict | None = None,
) -> pd.DataFrame:
    """Run the plant and return one sampled trajectory.

    Args:
        disturbance: key from DISTURBANCES.
        hours: length of the run.
        onset_hours: when the disturbance starts; None keeps the plant normal.
        seed: measurement-noise seed. Same seed, same noise.
        magnitude: scales the disturbance (1.0 = catalogue size).
        fix: a corrective action applied from `fix["at_hours"]` on, for
            predicting what it would do. Keys, all optional:
              remove_cause         the disturbance stops (amp -> 0)
              feed_scale           multiply the A feed; B follows by ratio
              cw_manual            freeze the cooling water valve where it is
              temp_from_separator  control reactor temperature on the
                                   separator temperature instead of its own
                                   thermocouple

    Returns:
        DataFrame indexed by `hours_elapsed`, one column per entry in COLUMNS.
    """
    if disturbance not in DISTURBANCES:
        raise KeyError(f"unknown disturbance {disturbance!r}; known: {sorted(DISTURBANCES)}")

    p = params or PlantParams()
    rng = np.random.default_rng(seed)
    s = _nominal_state(p)

    dt = SAMPLE_MINUTES / 60.0        # hours per sample
    sub = 6                            # integration sub-steps per sample
    h = dt / sub
    n = int(round(hours / dt))
    rows: list[dict[str, float]] = []

    for k in range(n):
        t_now = k * dt
        active = onset_hours is not None and t_now >= onset_hours and disturbance != "none"
        # ramp disturbances come on gradually
        spec = DISTURBANCES[disturbance]
        if active and spec.ramp_hours > 0:
            frac = min(1.0, (t_now - onset_hours) / spec.ramp_hours)
        else:
            frac = 1.0
        amp = magnitude * frac if active else 0.0
        fixing = fix if fix is not None and t_now >= fix.get("at_hours", 0.0) else None
        if fixing and fixing.get("remove_cause"):
            amp = 0.0

        for _ in range(sub):
            s = _step(s, p, disturbance, amp, h, rng, fixing)

        rows.append(_measure(s, p, disturbance, amp, rng))

    df = pd.DataFrame(rows, columns=COLUMNS)
    df.index = np.round(np.arange(n) * dt, 6)
    df.index.name = "hours_elapsed"
    df.attrs["disturbance"] = disturbance
    df.attrs["onset_hours"] = onset_hours
    df.attrs["seed"] = seed
    if fix is not None:
        df.attrs["fix"] = dict(fix)
    return df


def _step(s: _State, p: PlantParams, dist: str, amp: float, h: float, rng,
          fix: dict | None = None) -> _State:
    """One integration sub-step. Plain explicit Euler; the dynamics are mild."""
    s = replace(s)

    # ---- disturbance effects on the plant's inputs ----------------------- #
    cw_inlet = p.cw_inlet_temp + (8.0 * amp if dist == "cw_inlet_temp_step" else 0.0)
    feed_temp = p.feed_temp + (10.0 * amp if dist == "feed_temp_drift" else 0.0)
    ua = p.ua_nominal * (1.0 - 0.30 * amp if dist == "reactor_fouling" else 1.0)
    feed_a = p.feed_a_nominal * (1.0 - 0.45 * amp if dist == "feed_a_loss" else 1.0)
    if fix:
        feed_a *= float(fix.get("feed_scale", 1.0))
    ratio_sp = p.sp_feed_ratio * (1.0 + 0.18 * amp if dist == "feed_ratio_step" else 1.0)
    sep_cooling = 1.0 - 0.40 * amp if dist == "condenser_cooling_loss" else 1.0

    # ---- controllers ------------------------------------------------------ #
    # Reactor temperature -> cooling water valve. The sensor bias fault makes the
    # controller act on a reading that is wrong, which is the whole point of it.
    t_measured = s.t_reactor + (4.0 * amp if dist == "reactor_temp_sensor_bias" else 0.0)
    if fix and fix.get("temp_from_separator"):
        # The separator settles 26 degC below the reactor (see its balance
        # below), so it stands in for a thermocouple that cannot be trusted.
        t_measured = s.t_sep + 26.0
    e_temp = t_measured - p.sp_reactor_temp          # too hot -> open the valve
    s.i_temp += e_temp * h / p.ti_temp
    s.i_temp = _clip(s.i_temp, -40, 40)
    cw_cmd = _clip(50.0 + p.k_temp * (e_temp + s.i_temp))

    # A sticking valve ignores small commands, then slips past when the
    # controller finally pushes hard enough. The result is a limit cycle: the
    # giveaway signature of stiction, and nothing like a process upset.
    if fix and fix.get("cw_manual"):
        # Loop in manual: the valve stays where the operator left it.
        if s.manual_cw is None:
            s.manual_cw = s.cw_valve
        cw_cmd = s.manual_cw
    elif dist == "cw_valve_stiction" and amp > 0:
        band = 7.0 * amp
        if s.stuck_at is None:
            # The valve jams a little away from where the loop wants it, so the
            # integrator winds up, breaks free, overshoots, and cycles.
            s.stuck_at = _clip(s.cw_valve - 6.0 * amp)
        if abs(cw_cmd - s.stuck_at) < band:
            cw_cmd = s.stuck_at              # stuck
        else:
            slip = band * 0.8 * np.sign(cw_cmd - s.stuck_at)
            cw_cmd = _clip(cw_cmd + slip)    # slips past the target
            s.stuck_at = cw_cmd
    s.cw_valve = cw_cmd

    e_level = s.level - p.sp_reactor_level
    s.i_level += e_level * h / p.ti_level
    s.i_level = _clip(s.i_level, -40, 40)
    s.product_valve = _clip(50.0 + p.k_level * (e_level + s.i_level))

    e_press = s.pressure - p.sp_pressure
    s.i_press += e_press * h / (p.ti_press * 100.0)
    s.i_press = _clip(s.i_press, -40, 40)
    s.purge_valve = _clip(40.0 + p.k_press * (e_press / 25.0 + s.i_press))

    feed_b_target = ratio_sp * feed_a
    e_ratio = feed_b_target - (s.feed_b_valve / 50.0) * p.feed_b_nominal
    s.i_ratio += e_ratio * h / p.ti_ratio
    s.i_ratio = _clip(s.i_ratio, -60, 60)
    s.feed_b_valve = _clip(50.0 + p.k_ratio * 0.05 * (e_ratio + s.i_ratio))
    feed_b = (s.feed_b_valve / 50.0) * p.feed_b_nominal

    # ---- flows ------------------------------------------------------------ #
    cw_flow = p.cw_nominal * (s.cw_valve / 50.0)             # m3/h
    product_flow = p.product_nominal * (s.product_valve / 50.0)  # kmol/h
    purge_flow = p.purge_nominal * (s.purge_valve / 40.0)    # kmol/h
    recycle_flow = max(0.0, 42.0 - 0.8 * purge_flow)

    # ---- reaction --------------------------------------------------------- #
    temp_k = s.t_reactor + 273.15
    rate = p.k0 * np.exp(-p.ea_over_r / temp_k) * max(s.c_a, 0.0) * max(s.c_b, 0.0)  # kmol/(m3 h)
    consumed = rate * p.volume                        # kmol/h

    # ---- balances --------------------------------------------------------- #
    # Liquid level in deviation form, so the nominal point is a true steady
    # state and every departure traces back to a flow that moved.
    net_in = (
        (feed_a - p.feed_a_nominal)
        + (feed_b - p.feed_b_nominal)
        - (product_flow - p.product_nominal)
        - (purge_flow - p.purge_nominal)
    )
    s.level = _clip(s.level + net_in * 0.052 * h, 2.0, 98.0)

    holdup = p.volume * max(s.level / 100.0, 0.05)
    s.c_a += h * ((feed_a * p.feed_a_frac - product_flow * s.c_a) / holdup - rate)
    s.c_b += h * ((feed_b * p.feed_b_frac - product_flow * s.c_b) / holdup - rate)
    s.c_a = max(s.c_a, 1e-4)
    s.c_b = max(s.c_b, 1e-4)

    # energy: reaction heat + feed enthalpy - jacket duty
    q_react = -p.dH * consumed                        # J/h released
    lmtd = max(s.t_reactor - cw_inlet, 1.0)
    q_removed = ua * (cw_flow / p.cw_nominal) * lmtd  # J/h
    q_feed = (feed_a + feed_b) * p.cp_molar * (feed_temp - s.t_reactor)
    dT = (q_react + q_feed - q_removed) / (p.rho_cp * holdup)
    s.t_reactor += dT * h

    # jacket outlet from the duty actually removed
    cw_rise = q_removed / max(p.cw_rho_cp * cw_flow, 1e3)
    s._cw_outlet = cw_inlet + cw_rise                 # type: ignore[attr-defined]
    s._cw_inlet = cw_inlet                            # type: ignore[attr-defined]
    s._cw_flow = cw_flow                              # type: ignore[attr-defined]
    s._feed_a = feed_a                                # type: ignore[attr-defined]
    s._feed_b = feed_b                                # type: ignore[attr-defined]
    s._product_flow = product_flow                    # type: ignore[attr-defined]
    s._purge_flow = purge_flow                        # type: ignore[attr-defined]
    s._recycle_flow = recycle_flow                    # type: ignore[attr-defined]
    s._consumed = consumed                            # type: ignore[attr-defined]

    # pressure rises with unreacted light material and falls with purge
    s.pressure += h * (26.0 * (s.c_a - 0.26) * 100.0 + 1.9 * (12.0 - purge_flow)) * 6.0
    s.pressure = float(np.clip(s.pressure, 1800.0, 3600.0))

    # separator
    s.t_sep += h * ((s.t_reactor - 26.0 - s.t_sep) * 2.0 + (1.0 - sep_cooling) * 30.0)
    s.sep_level = _clip(s.sep_level + (product_flow - 100.0) * 0.03 * h, 2.0, 98.0)

    return s


def _measure(s: _State, p: PlantParams, dist: str, amp: float, rng) -> dict[str, float]:
    """Read the instruments. Sensor faults are applied here, not in the dynamics."""
    conv = getattr(s, "_consumed", 6.15) / max(getattr(s, "_feed_a", 100.0), 1e-6)
    raw = {
        "feed_a_flow": getattr(s, "_feed_a", p.feed_a_nominal),
        "feed_b_flow": getattr(s, "_feed_b", p.feed_b_nominal),
        "reactor_temp": s.t_reactor + (4.0 * amp if dist == "reactor_temp_sensor_bias" else 0.0),
        "reactor_pressure": s.pressure,
        "reactor_level": s.level,
        "cw_inlet_temp": getattr(s, "_cw_inlet", p.cw_inlet_temp),
        "cw_outlet_temp": getattr(s, "_cw_outlet", 38.0),
        "cw_flow": getattr(s, "_cw_flow", 36.0),
        "product_flow": getattr(s, "_product_flow", 100.0),
        "product_purity": float(np.clip(0.62 + 2.0 * (conv - 0.0615), 0.05, 0.99)),
        "sep_temp": s.t_sep,
        "sep_level": s.sep_level,
        "purge_flow": getattr(s, "_purge_flow", 12.0),
        "recycle_flow": getattr(s, "_recycle_flow", 32.0),
        "reactor_conc_a": s.c_a,
        "cw_valve": s.cw_valve,
        "product_valve": s.product_valve,
        "purge_valve": s.purge_valve,
        "feed_b_valve": s.feed_b_valve,
    }
    return {k: v + rng.normal(0.0, NOISE_SD[k] * p.noise) for k, v in raw.items()}


def normal_runs(n: int = 40, hours: float = 24.0, seed0: int = 1000) -> list[pd.DataFrame]:
    """Reference runs with no disturbance. Used to fit the detector."""
    return [simulate("none", hours=hours, onset_hours=None, seed=seed0 + i) for i in range(n)]
