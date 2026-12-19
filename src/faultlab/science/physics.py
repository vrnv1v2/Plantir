"""Physics checks: the part of FaultLab a language model is never allowed to do.

Mass and energy do not negotiate. Each check below reduces the measurements to a
quantity that has a known value when the plant is healthy, and reports how far
reality has drifted from it. The checks are ordinary arithmetic over measured
signals, so their verdicts are reproducible and auditable, and an explanation
that contradicts one is rejected before anybody reads it.

This is the lesson from Saathi, applied to a plant instead of a child: anything
that can cause harm is enforced in code, not left to the model's judgement.

Each check reports `status`:
    consistent     the plant agrees with the healthy value
    inconsistent   it does not, and by how much
    inconclusive   the check cannot be trusted here (see `reason`)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from faultlab.plant.model import PlantParams

P = PlantParams()

# Healthy values, from the plant description rather than from the data.
NOMINAL_UA = P.ua_nominal          # J/(h K)
NOMINAL_FEED_TEMP = P.feed_temp    # degC
SEPARATOR_OFFSET = 26.0            # degC below the reactor, by design


@dataclass
class CheckResult:
    name: str
    status: str                      # consistent | inconsistent | inconclusive
    value: float | None
    expected: float | None
    deviation_sigma: float | None
    message: str
    reason: str = ""
    implicates: tuple[str, ...] = ()   # hypothesis kinds this result supports
    exonerates: tuple[str, ...] = ()   # hypothesis ids this result argues against

    @property
    def failed(self) -> bool:
        return self.status == "inconsistent"


def _tail(df: pd.DataFrame, onset_hours: float, span: float = 6.0) -> pd.DataFrame:
    seg = df.loc[df.index >= onset_hours]
    return seg.loc[seg.index < onset_hours + span] if span else seg


def _pre(df: pd.DataFrame, onset_hours: float, span: float = 4.0) -> pd.DataFrame:
    return df.loc[(df.index >= max(0.0, onset_hours - span)) & (df.index < onset_hours)]


# --------------------------------------------------------------------------- #
# 1. Jacket heat transfer: is the exchanger still moving heat as well as it did?
# --------------------------------------------------------------------------- #
def check_jacket_heat_transfer(df: pd.DataFrame, onset_hours: float) -> CheckResult:
    seg = _tail(df, onset_hours)
    if seg.empty:
        return CheckResult("jacket_heat_transfer", "inconclusive", None, None, None,
                           "No data after the alarm.", reason="empty window")

    valve = seg["cw_valve"].mean()
    if not 8.0 < valve < 96.0:
        return CheckResult(
            "jacket_heat_transfer", "inconclusive", None, NOMINAL_UA, None,
            f"The cooling water valve is at {valve:.0f}%, against its travel limit, "
            "so the heat-transfer estimate is unreliable.",
            reason="valve saturated")

    duty = P.cw_rho_cp * seg["cw_flow"] * (seg["cw_outlet_temp"] - seg["cw_inlet_temp"])
    driving = (seg["reactor_temp"] - seg["cw_inlet_temp"]) * (seg["cw_flow"] / P.cw_nominal)
    ua = float((duty / driving.replace(0, np.nan)).mean())

    ratio = ua / NOMINAL_UA
    spread = float((duty / driving.replace(0, np.nan)).std()) or 1.0
    sigma = abs(ua - NOMINAL_UA) / max(spread, 1e-9)

    if ratio < 0.85:
        return CheckResult(
            "jacket_heat_transfer", "inconsistent", ua, NOMINAL_UA, sigma,
            f"The jacket is moving heat at {ratio:.0%} of its design rate. The exchanger "
            "itself has lost capacity; the reactor is not simply making more heat.",
            implicates=("process",), exonerates=("feed_temp_drift", "reactor_temp_sensor_bias"))
    return CheckResult(
        "jacket_heat_transfer", "consistent", ua, NOMINAL_UA, sigma,
        f"The jacket is moving heat at {ratio:.0%} of its design rate, which is normal. "
        "Whatever is wrong, the exchanger surface is not fouled.",
        exonerates=("reactor_fouling",))


# --------------------------------------------------------------------------- #
# 2. Reactor energy balance: solve for the one thing we cannot measure.
#    There is no feed temperature instrument, so close the balance and see what
#    feed temperature the plant's own behaviour implies.
# --------------------------------------------------------------------------- #
def check_reactor_energy_balance(df: pd.DataFrame, onset_hours: float) -> CheckResult:
    seg = _tail(df, onset_hours)
    if seg.empty:
        return CheckResult("reactor_energy_balance", "inconclusive", None, None, None,
                           "No data after the alarm.", reason="empty window")

    # A consumed by reaction, from the steady-state A balance on measurements.
    # The balance is per unit of liquid holdup, so scale by the reactor level.
    level_factor = 100.0 / seg["reactor_level"].clip(lower=5.0)
    consumed = (
        (seg["feed_a_flow"] * P.feed_a_frac - seg["product_flow"] * seg["reactor_conc_a"]) * level_factor
    ).clip(lower=0.0)
    q_react = -P.dH * consumed
    q_removed = P.cw_rho_cp * seg["cw_flow"] * (seg["cw_outlet_temp"] - seg["cw_inlet_temp"])
    feed_total = (seg["feed_a_flow"] + seg["feed_b_flow"]).clip(lower=1.0)

    implied = seg["reactor_temp"] + (q_removed - q_react) / (feed_total * P.cp_molar)
    value = float(implied.mean())
    spread = float(implied.std()) or 1.0
    sigma = abs(value - NOMINAL_FEED_TEMP) / max(spread, 1e-9)

    if abs(value - NOMINAL_FEED_TEMP) > 4.0:
        direction = "hotter" if value > NOMINAL_FEED_TEMP else "colder"
        return CheckResult(
            "reactor_energy_balance", "inconsistent", value, NOMINAL_FEED_TEMP, sigma,
            f"Closing the energy balance implies the feed is arriving at {value:.0f} degC "
            f"against a normal {NOMINAL_FEED_TEMP:.0f} degC, that is {direction} by "
            f"{abs(value - NOMINAL_FEED_TEMP):.0f} degC. Energy is entering the reactor "
            "that the feed flows alone do not account for.",
            implicates=("process", "sensor"))
    return CheckResult(
        "reactor_energy_balance", "consistent", value, NOMINAL_FEED_TEMP, sigma,
        f"The energy balance closes with the feed at {value:.0f} degC, as normal. "
        "No unexplained heat is entering or leaving the reactor.",
        exonerates=("feed_temp_drift",))


# --------------------------------------------------------------------------- #
# 3. Temperature cross-check: two instruments that cannot both be right.
#    The separator runs a fixed distance below the reactor. If the reactor
#    thermometer disagrees with what the separator implies, one of them is lying,
#    and the separator is downstream of the control loop.
# --------------------------------------------------------------------------- #
def check_temperature_cross_check(df: pd.DataFrame, onset_hours: float) -> CheckResult:
    seg = _tail(df, onset_hours)
    pre = _pre(df, onset_hours)
    if seg.empty or pre.empty:
        return CheckResult("temperature_cross_check", "inconclusive", None, None, None,
                           "Not enough data either side of the alarm.", reason="empty window")

    # Calibrate the offset on the plant's own quiet period rather than trusting
    # the design figure, so a slow drift does not raise a false flag.
    offset = float((pre["reactor_temp"] - pre["sep_temp"]).mean())
    if not np.isfinite(offset):
        offset = SEPARATOR_OFFSET
    implied = seg["sep_temp"] + offset
    gap = float((seg["reactor_temp"] - implied).mean())
    spread = float((seg["reactor_temp"] - implied).std()) or 1.0
    sigma = abs(gap) / max(spread, 1e-9)

    if gap > 2.0 and sigma > 3.0:
        # The reactor reads hotter than the separator can account for. The
        # separator sits downstream of the temperature loop, so it reflects the
        # reactor's real state: the reactor instrument is the one that moved.
        return CheckResult(
            "temperature_cross_check", "inconsistent", gap, 0.0, sigma,
            f"The reactor thermometer reads {gap:+.1f} degC hotter than the separator "
            "temperature can account for. The separator is downstream of the temperature "
            "loop and still sits where it always has, so the reactor instrument is the "
            "one that moved, not the reactor.",
            implicates=("sensor",),
            exonerates=("reactor_fouling", "cw_inlet_temp_step", "feed_a_loss", "condenser_cooling_loss"))
    if gap < -2.0 and sigma > 3.0:
        # The separator is hot for a reason of its own.
        return CheckResult(
            "temperature_cross_check", "inconsistent", gap, 0.0, sigma,
            f"The separator is running {abs(gap):.1f} degC hotter than the reactor "
            "temperature accounts for. The extra heat is appearing downstream of the "
            "reactor, in the separator itself.",
            implicates=("process",),
            exonerates=("reactor_temp_sensor_bias", "reactor_fouling", "cw_valve_stiction"))
    return CheckResult(
        "temperature_cross_check", "consistent", gap, 0.0, sigma,
        f"The reactor and separator thermometers still agree to {abs(gap):.1f} degC. "
        "The reactor temperature reading can be trusted.",
        exonerates=("reactor_temp_sensor_bias",))


# --------------------------------------------------------------------------- #
# 4. Liquid mass balance: does the level move the way the flows say it should?
# --------------------------------------------------------------------------- #
def check_liquid_mass_balance(df: pd.DataFrame, onset_hours: float) -> CheckResult:
    seg = _tail(df, onset_hours)
    if len(seg) < 10:
        return CheckResult("liquid_mass_balance", "inconclusive", None, None, None,
                           "Not enough data after the alarm.", reason="short window")

    hours = float(seg.index[-1] - seg.index[0]) or 1.0
    observed_rate = float(seg["reactor_level"].iloc[-1] - seg["reactor_level"].iloc[0]) / hours
    net = (
        (seg["feed_a_flow"] - P.feed_a_nominal)
        + (seg["feed_b_flow"] - P.feed_b_nominal)
        - (seg["product_flow"] - P.product_nominal)
        - (seg["purge_flow"] - P.purge_nominal)
    ).mean()
    predicted_rate = float(net) * 0.052
    gap = observed_rate - predicted_rate
    spread = max(float(seg["reactor_level"].std()), 0.3)
    sigma = abs(gap) / spread

    if sigma > 6.0:
        return CheckResult(
            "liquid_mass_balance", "inconsistent", observed_rate, predicted_rate, sigma,
            f"The level is moving at {observed_rate:+.2f} %/h while the measured flows "
            f"account for only {predicted_rate:+.2f} %/h. Liquid is going somewhere the "
            "instruments do not show.",
            implicates=("process", "sensor"))
    return CheckResult(
        "liquid_mass_balance", "consistent", observed_rate, predicted_rate, sigma,
        "The level moves as the measured flows predict; the liquid inventory is accounted for.")


# --------------------------------------------------------------------------- #
# 5. Actuator behaviour: a valve that cycles is a valve, not a process.
# --------------------------------------------------------------------------- #
def check_actuator_cycling(df: pd.DataFrame, onset_hours: float) -> CheckResult:
    seg = _tail(df, onset_hours, span=0.0)
    pre = _pre(df, onset_hours)
    if len(seg) < 20 or pre.empty:
        return CheckResult("actuator_cycling", "inconclusive", None, None, None,
                           "Not enough data either side of the alarm.", reason="short window")

    amplitude, crossings = _oscillation(seg["cw_valve"])

    # A valve fighting its own friction swings well clear of the noise and keeps
    # recrossing its own average. A process upset drives the valve somewhere and
    # leaves it there: large amplitude, almost no recrossings. Measurement noise
    # recrosses constantly but never leaves the noise band. Only a limit cycle
    # does both, so both conditions have to hold.
    if amplitude > 1.5 and crossings >= 6:
        return CheckResult(
            "actuator_cycling", "inconsistent", amplitude, 0.0, float(crossings),
            f"The cooling water valve is swinging about {amplitude:.1f}% and recrossing its "
            f"own average {crossings} times since the alarm, with no net move. That is a "
            "valve sticking and slipping against its controller, not a process upset.",
            implicates=("actuator",),
            exonerates=("reactor_fouling", "feed_temp_drift", "cw_inlet_temp_step"))
    return CheckResult(
        "actuator_cycling", "consistent", amplitude, 0.0, float(crossings),
        f"The cooling water valve is moving smoothly (swing {amplitude:.1f}%, "
        f"{crossings} recrossings); it is tracking its controller.",
        exonerates=("cw_valve_stiction",))


def _oscillation(series: pd.Series, window: int = 11) -> tuple[float, int]:
    """Amplitude and recrossing count of a signal, with noise and trend removed."""
    smooth = series.rolling(window, center=True).mean().dropna().to_numpy()
    if len(smooth) < 10:
        return 0.0, 0
    x = np.arange(len(smooth))
    detrended = smooth - np.polyval(np.polyfit(x, smooth, 1), x)
    return float(detrended.std()), int((np.diff(np.sign(detrended)) != 0).sum())


# --------------------------------------------------------------------------- #
# Tennessee Eastman checks.
#
# TEP records neither cooling-water inlet temperatures nor cooling-water flows
# (only valve positions), so the CSTR balances above cannot be closed on it and
# must not be run on its columns. What the published process description does
# support is structural: the reactor and the condenser each have their own
# cooling-water circuit, and a disturbance on a circuit (its inlet temperature,
# IDV 4/5 and 11/12, or its valve, IDV 14/15) acts through that circuit's valve
# and outlet temperature, because that is the only way it can reach the
# process. So if a circuit's valve and outlet temperature both stayed exactly as
# they were, that circuit's disturbances did not happen.
#
# The converse is not claimed: a busy circuit is consistent with many causes,
# since the reactor temperature loop answers to everything upstream of it. And
# disturbances the literature calls nearly undetectable (IDV 3, 9, 15) are never
# exonerated: a quiet loop is exactly what they look like.
# --------------------------------------------------------------------------- #
QUIET_SHIFT = 1.0      # mean shift, in pre-alarm standard deviations
QUIET_SPREAD = 1.3     # post / pre standard deviation
BUSY_SHIFT = 2.0
BUSY_SPREAD = 1.6


def _loop_activity(df: pd.DataFrame, onset_hours: float, columns: list[str]) -> dict | None:
    pre = _pre(df, onset_hours)
    post = _tail(df, onset_hours)
    if len(pre) < 20 or len(post) < 20:
        return None
    out = {}
    for c in columns:
        sd = float(pre[c].std()) or 1e-9
        out[c] = (abs(float(post[c].mean() - pre[c].mean())) / sd, float(post[c].std()) / sd)
    return out


def _cooling_loop_check(name: str, df: pd.DataFrame, onset_hours: float, valve: str, outlet: str,
                        circuit: str, exonerates: tuple[str, ...]) -> CheckResult:
    from faultlab.plant.dictionary import describe

    act = _loop_activity(df, onset_hours, [valve, outlet])
    if act is None:
        return CheckResult(name, "inconclusive", None, None, None,
                           "Not enough data either side of the alarm.", reason="short window")
    shift = max(v[0] for v in act.values())
    spread = max(v[1] for v in act.values())
    if shift < QUIET_SHIFT and spread < QUIET_SPREAD:
        return CheckResult(
            name, "consistent", shift, 0.0, shift,
            f"The {circuit} cooling water circuit is undisturbed: its valve and outlet temperature "
            f"moved by at most {shift:.1f} standard deviations and are no noisier than before "
            f"({spread:.1f}x). A fault in that circuit would have to show here.",
            exonerates=exonerates)
    if shift > BUSY_SHIFT or spread > BUSY_SPREAD:
        return CheckResult(
            name, "inconsistent", shift, 0.0, shift,
            f"The {circuit} cooling water circuit is working differently since the alarm "
            f"({describe(valve)} and {describe(outlet)} moved by up to {shift:.1f} standard "
            f"deviations, {spread:.1f}x their usual spread). That rules nothing out: the loop "
            "answers to many causes.",
            implicates=("process", "actuator"))
    return CheckResult(name, "inconclusive", shift, 0.0, shift,
                       f"The {circuit} cooling water circuit moved a little ({shift:.1f} standard "
                       "deviations); too little to call either way.", reason="borderline")


def check_tep_reactor_cooling(df: pd.DataFrame, onset_hours: float) -> CheckResult:
    return _cooling_loop_check("reactor_cooling_circuit", df, onset_hours, "xmv_10", "xmeas_21",
                               "reactor", exonerates=("idv4", "idv11", "idv14"))


def check_tep_condenser_cooling(df: pd.DataFrame, onset_hours: float) -> CheckResult:
    return _cooling_loop_check("condenser_cooling_circuit", df, onset_hours, "xmv_11", "xmeas_22",
                               "condenser", exonerates=("idv5", "idv12"))


# A step in the reactor cooling water inlet temperature (IDV 4) is absorbed by one
# move of the cooling valve: the temperature loop finds the new valve position and
# holds it, so once that transient is over the valve is no noisier than before.
# Only something that keeps changing can keep the valve moving. The limit sits at
# almost twice the largest ratio seen on any IDV 4 training run (1.36), and was
# set from those runs alone.
STEP_SETTLE_HOURS = 1.0
STEP_SPREAD_LIMIT = 2.5


def check_tep_reactor_cooling_step(df: pd.DataFrame, onset_hours: float) -> CheckResult:
    name = "reactor_cooling_step_settles"
    pre = _pre(df, onset_hours)
    post = df.loc[(df.index >= onset_hours + STEP_SETTLE_HOURS) & (df.index < onset_hours + 6.0)]
    if len(pre) < 20 or len(post) < 40:
        return CheckResult(name, "inconclusive", None, None, None,
                           "Not enough data after the alarm to see whether the valve settled.",
                           reason="short window")
    x = post["xmv_10"].to_numpy()
    t = np.arange(len(x))
    # A slow drift is still one move, so it is detrended before the spread is taken.
    resid = x - np.polyval(np.polyfit(t, x, 1), t)
    ratio = float(resid.std() / (float(pre["xmv_10"].std()) or 1e-9))
    if ratio > STEP_SPREAD_LIMIT:
        return CheckResult(
            name, "inconsistent", ratio, 1.0, ratio,
            f"The reactor cooling water valve has not settled: from {STEP_SETTLE_HOURS:.0f} h "
            f"after the alarm it is still moving {ratio:.1f}x as much as before it. A single step "
            "in the cooling water temperature is absorbed by one move of the valve, so the "
            "disturbance is still changing.",
            implicates=("process", "actuator"), exonerates=("idv4",))
    return CheckResult(
        name, "consistent", ratio, 1.0, ratio,
        f"The reactor cooling water valve settled after the alarm ({ratio:.1f}x its usual "
        "movement), as it would after a single step.")


CHECKS = [
    check_jacket_heat_transfer,
    check_reactor_energy_balance,
    check_temperature_cross_check,
    check_liquid_mass_balance,
    check_actuator_cycling,
]

TEP_CHECKS = [
    check_tep_reactor_cooling,
    check_tep_condenser_cooling,
    check_tep_reactor_cooling_step,
]

CHECKS_BY_PLANT = {"cstr": CHECKS, "tep": TEP_CHECKS}


def run_checks(df: pd.DataFrame, onset_hours: float, plant: str = "cstr") -> list[CheckResult]:
    """Run the checks that belong to this plant, and only those.

    A check written for one plant's columns says nothing true about another's;
    an unknown plant gets no checks at all rather than borrowed ones.
    """
    results = []
    for fn in CHECKS_BY_PLANT.get(plant, []):
        try:
            results.append(fn(df, onset_hours))
        except Exception as exc:  # a broken check must never stop an investigation
            results.append(CheckResult(fn.__name__, "inconclusive", None, None, None,
                                       f"Check failed to run: {exc}", reason="exception"))
    return results


def screen(hypotheses: list[str], checks: list[CheckResult]) -> dict[str, str]:
    """Hypotheses the physics rules out, with the reason.

    Only `consistent` and `inconsistent` verdicts carry weight; an inconclusive
    check never rejects anything.
    """
    rejected: dict[str, str] = {}
    for check in checks:
        if check.status == "inconclusive":
            continue
        for h in check.exonerates:
            if h in hypotheses and h not in rejected:
                rejected[h] = f"{check.name}: {check.message}"
    return rejected
