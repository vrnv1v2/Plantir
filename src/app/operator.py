"""FaultLab for the operator: one screen from alarm to recommended action.

    streamlit run app/operator.py

Runs offline with no API key: the scripted investigator drives the same tools
the evaluation measures. Every tool call goes through the registry, including
the one an operator approves here, so the approval gate in
`tools/registry.execute_tool` stays the only way anything reaches the plant.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from faultlab.knowledge.corpus import Corpus  # noqa: E402
from faultlab.orchestrator import investigate  # noqa: E402
from faultlab.plant import catalog, model, tep_dictionary  # noqa: E402
from faultlab.plant.backends import LocalPlantSimulator, make_simulator  # noqa: E402
from faultlab.plant.dictionary import lookup  # noqa: E402
from faultlab.science.abstain import CSTR_ABSTAIN_SIGMA, calibrate_recorded  # noqa: E402
from faultlab.science.design import separation  # noqa: E402
from faultlab.science.detect import PCAMonitor, recorded_monitor  # noqa: E402
from faultlab.tools.registry import ToolContext, execute_tool  # noqa: E402

PLANTS = {"Local simulator (small reactor unit)": "cstr", "Tennessee Eastman (recorded data)": "tep"}

st.set_page_config(page_title="FaultLab: operator view", layout="wide")


# --------------------------------------------------------------------------- #
# Cached: what normal operation looks like, and the recorded library.
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Learning normal operation...")
def plant_resources(plant: str):
    if plant == "tep":
        sim = make_simulator("tep")
        return (sim, *recorded_monitor(sim))
    runs = model.normal_runs(30, hours=24.0)
    monitor = PCAMonitor().fit(runs)
    baseline = pd.concat([r.iloc[60:] for r in runs], ignore_index=True)
    return None, monitor, baseline


@st.cache_resource(show_spinner="Calibrating how close a true cause usually fits...")
def abstain_threshold(plant: str) -> float:
    if plant != "tep":
        return CSTR_ABSTAIN_SIGMA
    # The evaluation's own calibration, on training runs only.
    sim, monitor, baseline = plant_resources(plant)
    return calibrate_recorded(sim, monitor, baseline, list(sim.known))


@st.cache_resource
def corpus_for(plant: str) -> Corpus:
    return Corpus(plant=plant)


def label(plant: str, mid: str) -> str:
    m = catalog.mechanism(plant, mid)
    return m["label"] if m else mid


def name(key: str) -> str:
    v = lookup(key)
    return v.label if v else key


def unit(key: str) -> str:
    v = lookup(key)
    return v.unit if v else ""


# --------------------------------------------------------------------------- #
# Sidebar: which plant, which case.
# --------------------------------------------------------------------------- #
st.sidebar.title("FaultLab")
plant = PLANTS[st.sidebar.radio("Plant", list(PLANTS))]
mode = st.sidebar.radio("Case", ["Pick a fault", "Random unknown case (answer hidden)"])

# Cases may be any testing run; only the agent's catalogue is limited to known faults.
faults = ([d for d in tep_dictionary.DISTURBANCES if d not in tep_dictionary.EXCLUDED] if plant == "tep"
          else [m["id"] for m in catalog.mechanisms(plant)])
if mode == "Pick a fault":
    fault = st.sidebar.selectbox("Fault to investigate", faults, format_func=lambda f: label(plant, f))
    if plant == "tep":
        run = st.sidebar.selectbox("Recorded run", list(range(1, 11)))
    else:
        run = st.sidebar.number_input("Noise seed", min_value=0, max_value=9999, value=99)
else:
    fault, run = None, None

if st.sidebar.button("Run investigation", type="primary"):
    if mode != "Pick a fault":
        rng = random.Random()
        fault = rng.choice(faults)
        run = rng.randint(1, 10) if plant == "tep" else rng.randint(0, 9999)
    st.session_state.request = {"plant": plant, "fault": fault, "run": run,
                                "hidden": mode != "Pick a fault"}
    st.session_state.pop("result", None)


# --------------------------------------------------------------------------- #
# Header: data source and backend, always visible.
# --------------------------------------------------------------------------- #
st.title("Abnormal situation investigation")
if plant == "tep":
    st.info("**Data:** Tennessee Eastman process, recorded runs (Rieth et al. 2017).  \n"
            "**Backend: recorded.** Each experiment compares what happened with recorded runs "
            "of that fault. Nothing is re-simulated.")
else:
    st.info("**Data:** local reactor unit simulator.  \n"
            "**Backend: simulated.** Each experiment is a fresh simulation of the suspected cause.")

req = st.session_state.get("request")
if not req or req["plant"] != plant:
    st.write("Choose a plant and a case in the sidebar, then press **Run investigation**.")
    st.stop()


# --------------------------------------------------------------------------- #
# Run the investigation once per request; reruns (button clicks) reuse it.
# --------------------------------------------------------------------------- #
def run_case(req) -> dict:
    sim, monitor, baseline = plant_resources(req["plant"])
    if req["plant"] == "tep":
        observed = sim.load_case(req["fault"], req["run"])
        simulator = sim
    else:
        observed = model.simulate(req["fault"], seed=int(req["run"]), hours=24.0, onset_hours=8.0)
        simulator = LocalPlantSimulator(hours=24.0, onset_hours=8.0)

    st.subheader("Investigating")
    live = st.empty()

    def on_step(tool: str, result: dict, case) -> None:
        if tool != "run_experiment" or not case.belief.probabilities:
            return
        with live.container():
            st.caption(f"{case.experiments_run} experiment(s) so far")
            for hid, p in case.belief.ranked()[:5]:
                st.progress(min(max(p, 0.0), 1.0), text=f"{label(req['plant'], hid)}: {p:.0%}")

    case = investigate(observed, monitor, baseline, mode="scripted", simulator=simulator,
                       corpus=corpus_for(req["plant"]), on_step=on_step)
    live.empty()
    # The operator's own context: anything they approve goes through the registry.
    ctx = ToolContext(case=case, actor="operator:console", audit_log=list(case.audit_log))
    actions = execute_tool("recommend_actions", {}, ctx) if case.conclusion else None
    return {"case": case, "ctx": ctx, "actions": actions, "applied": []}


if "result" not in st.session_state:
    st.session_state.result = run_case(req)
res = st.session_state.result
case, ctx = res["case"], res["ctx"]
alarm = case.alarm
onset = case.onset_hours

if req["hidden"]:
    st.caption("Random case: the true cause is hidden until you reveal it at the bottom.")
else:
    st.caption(f"Case: {label(plant, req['fault'])}, "
               f"{'recorded run' if plant == 'tep' else 'noise seed'} {req['run']}")


# --------------------------------------------------------------------------- #
# Alarm and trends
# --------------------------------------------------------------------------- #
st.header("1. Alarm")
if alarm and alarm.fired:
    st.error(f"The plant left normal operation **{alarm.onset_hours:.1f} hours** into this record.")
    tops = alarm.top_variables(6)
    st.table(pd.DataFrame({
        "Reading": [name(k) for k, _ in tops],
        "Plant area": [lookup(k).unit_of_plant if lookup(k) else "" for k, _ in tops],
        "Share of the alarm": [f"{v:.0%}" for _, v in tops],
    }))
else:
    st.warning("No alarm fired: the readings stayed inside normal operation. FaultLab investigated "
               f"anyway from {onset:.1f} h, but an operator would normally see nothing here.")
    tops = []

st.header("2. Trends")
trend_keys = [k for k, _ in tops[:6]] or list(case.observed.columns[:4])
cols = st.columns(min(3, len(trend_keys)))
rule = alt.Chart(pd.DataFrame({"t": [onset]})).mark_rule(color="red", strokeDash=[4, 3]).encode(x="t:Q")
for i, k in enumerate(trend_keys):
    df = pd.DataFrame({"hours": case.observed.index, "value": case.observed[k].to_numpy()})
    line = alt.Chart(df).mark_line(strokeWidth=1).encode(
        x=alt.X("hours:Q", title="hours"), y=alt.Y("value:Q", title=unit(k), scale=alt.Scale(zero=False)))
    cols[i % len(cols)].altair_chart((line + rule).properties(title=name(k), height=170),
                                     width="stretch")
st.caption("Red dashed line: when the alarm fired.")


# --------------------------------------------------------------------------- #
# Physics checks
# --------------------------------------------------------------------------- #
st.header("3. Physics checks")
if not case.checks:
    st.write("No physics checks are defined for this plant, so none could rule anything out.")
for c in case.checks:
    mark = {"consistent": "✅ pass", "inconsistent": "❌ fail", "inconclusive": "➖ not applicable"}[c.status]
    st.markdown(f"**{mark}: {c.name.replace('_', ' ')}**  \n{c.message}")


# --------------------------------------------------------------------------- #
# Hypotheses
# --------------------------------------------------------------------------- #
st.header("4. Possible causes")
corpus = corpus_for(plant)
threshold = abstain_threshold(plant)
for h in sorted(case.hypotheses.values(), key=lambda h: -case.belief.probabilities.get(h.id, 0.0)):
    doc = corpus.get(h.citations[0].source_id) if h.citations else None
    src = f"[{doc.title}]({doc.url})" if doc and doc.url else (doc.title if doc else "")
    fit = case.fits.get(h.id)
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**{label(plant, h.id)}**  \nSource: {src}  \n"
                    f"Support in the literature for these readings: {h.prior:.2f}")
    with right:
        if h.id in case.belief.rejected:
            st.markdown("🚫 **Ruled out by physics**")
            st.caption(case.belief.rejected[h.id].split(": ", 1)[-1])
        elif fit is None:
            st.markdown("Not tested (lower literature support; the experiment budget ran out)")
        else:
            p = case.belief.probabilities.get(h.id, 0.0)
            st.progress(min(max(p, 0.0), 1.0), text=f"Probability {p:.0%}")
            st.caption(f"Best match is {fit.rmse_sigma:.1f}x normal noise away from what happened"
                       + (" (a good match)" if fit.rmse_sigma <= threshold else " (a poor match)"))


# --------------------------------------------------------------------------- #
# Evidence: observed against the best matches, where they differ most
# --------------------------------------------------------------------------- #
st.header("5. Evidence")
leaders = [h for h, _ in case.belief.ranked() if h in case.simulations][:3]
if leaders:
    kind = "recorded run" if getattr(case.simulator, "recorded", False) else "simulation"
    if len(leaders) >= 2:
        a, b = (case.simulations[h].loc[case.simulations[h].index >= onset] for h in leaders[:2])
        keys = list(separation(a, b, case.sigma).index[:3])
        st.write(f"The readings that best tell the leading causes apart, as change since before the "
                 f"alarm. Each coloured line is the best-matching {kind} for that cause.")
    else:
        keys = trend_keys[:3]
    window = (onset - 2.0, onset + 8.0)

    def shifted(df: pd.DataFrame, key: str) -> pd.Series:
        pre = df.loc[(df.index >= onset - 2.0) & (df.index < onset), key].mean()
        seg = df.loc[(df.index >= window[0]) & (df.index <= window[1]), key]
        return seg - pre

    cols = st.columns(len(keys))
    for col, k in zip(cols, keys):
        frames = [pd.DataFrame({"hours": s.index, "change": s.to_numpy(), "series": "What happened"})
                  for s in [shifted(case.observed, k)]]
        for h in leaders:
            s = shifted(case.simulations[h], k)
            frames.append(pd.DataFrame({"hours": s.index, "change": s.to_numpy(),
                                        "series": f"{label(plant, h)} ({kind})"}))
        df = pd.concat(frames)
        chart = alt.Chart(df).mark_line(strokeWidth=1.2).encode(
            x=alt.X("hours:Q"), y=alt.Y("change:Q", title=f"change, {unit(k)}"),
            color=alt.Color("series:N", legend=alt.Legend(orient="bottom", title=None, columns=1)))
        col.altair_chart((chart + rule).properties(title=name(k), height=260), width="stretch")
else:
    st.write("No cause was tested.")


# --------------------------------------------------------------------------- #
# Conclusion
# --------------------------------------------------------------------------- #
st.header("6. Conclusion")
c = case.conclusion
if c is None:
    st.warning("No conclusion: the evidence does not settle this.")
else:
    fit = case.fits.get(c["hypothesis_id"])
    if fit is not None and fit.rmse_sigma > threshold:
        st.warning(f"**No known cause fits well.** The closest is {label(plant, c['hypothesis_id'])}, "
                   f"but even its best match is {fit.rmse_sigma:.1f}x normal noise away "
                   f"(a true cause usually matches within {threshold:.1f}x). Treat this as a new "
                   "problem and call the process engineer.")
    else:
        st.success(f"**Most likely cause: {label(plant, c['hypothesis_id'])}**")
    st.markdown(f"**Confidence:** {c['confidence']} ({c['probability']:.0%}), after "
                f"{c['experiments_run']} experiment(s)"
                + (", each a comparison with recorded runs" if getattr(case.simulator, "recorded", False)
                   else ", each a fresh simulation"))
    st.markdown(f"**Reasoning:** {c['reasoning']}")
    st.markdown("**Sources**")
    for cit in c["citations"]:
        doc = corpus.get(cit["source_id"])
        link = f"[{doc.title}]({doc.url})" if doc and doc.url else cit["source_id"]
        st.markdown(f"- {link}: \u201c{cit['quote'][:160]}\u2026\u201d")


# --------------------------------------------------------------------------- #
# Recommended actions: plant changes go through the approval gate, one at a time
# --------------------------------------------------------------------------- #
st.header("7. Recommended actions")
acts = res["actions"]
if not acts or not acts.get("ok"):
    st.write("No actions: there is no concluded cause.")
else:
    data = acts["data"]
    if not data["actions"]:
        st.write(data.get("note", "No corrective action is on file for this cause."))
    for i, a in enumerate(data["actions"]):
        box = st.container(border=True)
        tag = "needs operator approval" if a["changes_the_plant"] else "no plant change"
        box.markdown(f"**{a['action']}**  \n`{tag}`")
        if a["changes_the_plant"]:
            done = a["action"] in res["applied"]
            if box.button("Approve" if not done else "Approved", key=f"approve-{i}", disabled=done):
                # Grant this one call, make it through the registry, take the grant back.
                ctx.grant("apply_action")
                out = execute_tool("apply_action", {"action": a["action"]}, ctx)
                ctx.revoke("apply_action")
                if out["ok"]:
                    res["applied"].append(a["action"])
                    st.rerun()
                else:
                    box.error(out["error"]["message"])
            if done:
                box.caption("Approved and passed to the plant interface (in this build nothing is sent "
                            "to a real plant).")
    st.caption(data.get("note", ""))


# --------------------------------------------------------------------------- #
# Audit log and the answer
# --------------------------------------------------------------------------- #
with st.expander("Audit log: every tool call", expanded=False):
    st.code("\n".join(r.line() for r in ctx.audit_log) or "(empty)", language=None)

if req["hidden"]:
    if st.button("Reveal the true cause"):
        st.info(f"The true cause was **{label(plant, req['fault'])}**"
                + (f", recorded run {req['run']}." if plant == "tep" else "."))
