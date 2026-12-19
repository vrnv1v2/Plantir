"""The investigation loop.

Two ways to drive the same tools:

    scripted   a fixed procedure, no model involved. Reproducible, free, and the
               control condition the evaluation compares against.
    agent      a model chooses the next tool each step, inside the registry's
               enforcement. Falls back to scripted if the model is unavailable.

Both produce the same `Investigation`, so the report, the evaluation and the UI
do not care which one ran. That is the point: the model is a component you can
remove and measure, not the thing holding the system together.
"""

from __future__ import annotations

import json
import time

import pandas as pd

from faultlab.agents import AGENTS
from faultlab.case import Investigation
from faultlab.knowledge.corpus import Corpus
from faultlab.llm.provider import Provider, make_provider
from faultlab.plant.backends import Simulator, make_simulator
from faultlab.science.detect import PCAMonitor
from faultlab.tools.registry import ToolContext, execute_tool, load_tools, tool_schemas

def new_investigation(
    observed: pd.DataFrame,
    monitor: PCAMonitor,
    baseline: pd.DataFrame,
    *,
    simulator: Simulator | None = None,
    corpus: Corpus | None = None,
    truth: str | None = None,
) -> Investigation:
    load_tools()
    simulator = simulator or make_simulator("local")
    plant = getattr(simulator, "plant", "cstr")
    case = Investigation(
        observed=observed,
        monitor=monitor,
        baseline=baseline,
        corpus=corpus or Corpus(plant=plant),
        simulator=simulator,
        truth=truth,
        plant=plant,
    )
    case.alarm = monitor.detect(observed)
    case.note("detect", case.alarm.summary(),
              onset_hours=case.alarm.onset_hours, fired=case.alarm.fired)
    return case


# --------------------------------------------------------------------------- #
# Scripted investigator: the procedure a careful engineer would follow.
# --------------------------------------------------------------------------- #
def investigate_scripted(case: Investigation, ctx: ToolContext,
                         max_experiments: int = 5, on_step=None) -> Investigation:
    def call(name, **kw):
        result = execute_tool(name, kw, ctx)
        if on_step is not None:
            on_step(name, result, case)
        return result

    call("run_physics_checks")
    # Before any diagnosis: how long the operator has. It changes nothing in
    # the case, so it cannot steer the conclusion.
    call("time_to_limit")
    # Which readings to trust. Advice only: it rules nothing in or out (see
    # tools/health.py for why it is not a physics check).
    call("check_sensor_health")

    # Propose every mechanism the corpus can support. Without a model this is
    # retrieval plus the catalogue, which is a fair control: it has the same
    # information the agent gets, and none of the judgement.
    mechanisms = call("list_mechanisms")["data"]["mechanisms"]
    for m in mechanisms:
        hits = case.corpus.search(f"{m['label']} {m['kind']}", k=3)
        if not hits:
            continue
        passage = hits[0]
        call(
            "propose_hypothesis",
            id=m["id"],
            mechanism=m["label"],
            prediction=f"The measurements should match a simulation of {m['label'].lower()}.",
            kind=m["kind"],
            source_id=passage.doc_id,
            quote=passage.text[:150],
        )

    call("screen_hypotheses")

    # Test the survivors, cheapest ranking first: how much the hypothesis's
    # own variables moved in the observation.
    for hid in _order_by_promise(case):
        if case.experiments_run >= max_experiments:
            break
        call("run_experiment", hypothesis_id=hid)

    # If the top two are close, look for an experiment that separates them.
    # A recorded backend cannot run a new experiment, so there the design step
    # only reports which readings separate the leaders; nothing is re-run.
    if case.belief.margin() < 0.25 and not getattr(case.simulator, "recorded", False):
        plan = call("design_discriminating_experiment")
        if plan.get("ok") and plan["data"].get("available"):
            extra = plan["data"].get("experiment") == "observe_longer"
            for hid in case.belief.contenders(2):
                call("run_experiment", hypothesis_id=hid, extra_hours=2.0 if extra else 0.0)

    _verdict(case, call)

    # What each recommended action is predicted to do, tried on the simulator
    # only. Applying one stays the operator's decision, behind apply_action.
    if case.conclusion:
        rec = call("recommend_actions")
        if rec.get("ok"):
            for action in rec["data"]["actions"]:
                call("simulate_fix", action=action["action"])
    return case


def _verdict(case: Investigation, call) -> None:
    """Conclude the most probable tested cause that fits within the cutoff, or, when
    every tested cause fails, declare that no known mechanism fits."""
    from faultlab.science.abstain import cutoff

    if case.conclusion or case.unknown or not case.belief.top():
        return
    cut = cutoff(case)
    passing = [(h, p) for h, p in case.belief.ranked() if h in case.fits and case.fits[h].rmse_sigma <= cut]
    if passing:
        hid, p = passing[0]
        confidence = "high" if p > 0.7 else "moderate" if p > 0.4 else "low"
        call("conclude", hypothesis_id=hid, confidence=confidence, reasoning=_explain(case, hid))
    else:
        nearest = min(case.fits, key=lambda h: case.fits[h].rmse_sigma)
        call("declare_unknown", reasoning=f"Every tested known fault is past the {cut:.2f} sigma cutoff; "
                                          f"the nearest, {nearest}, is {case.fits[nearest].rmse_sigma:.2f} sigma away.")


def _order_by_promise(case: Investigation) -> list[str]:
    """Test the causes the literature supports best first.

    The prior comes from the corpus (`tools/knowledge.literature_prior`). Ties,
    common when two disturbances share a description, are broken by how many
    of the alarm's readings sit on that mechanism's own loop.
    """
    from faultlab.plant.catalog import watch

    alarm = case.alarm
    blamed = set(dict(alarm.top_variables(6)).keys()) if alarm else set()
    units = watch(case.plant)
    live = case.live_hypotheses()
    return sorted(live, key=lambda h: (-round(case.hypotheses[h].prior, 6),
                                       -len(blamed & units.get(h, set()))))


def _explain(case: Investigation, hid: str) -> str:
    h = case.hypotheses.get(hid)
    fit = case.fits.get(hid)
    bits = []
    if h:
        bits.append(h.mechanism.rstrip(". ") + ".")
    if fit and getattr(case.simulator, "recorded", False):
        bits.append(f"Its closest recorded run matches the observation to {fit.rmse_sigma:.2f} sigma "
                    "(a comparison with recorded data, not a new simulation).")
    elif fit:
        bits.append(f"Its simulation reproduces the observation to {fit.rmse_sigma:.2f} sigma.")
    failed = [c for c in case.checks if c.failed]
    if failed:
        bits.append(failed[0].message)
    if case.belief.rejected:
        bits.append(f"{len(case.belief.rejected)} other mechanisms were ruled out by the physics checks.")
    return " ".join(bits)


# --------------------------------------------------------------------------- #
# Agent investigator: a model picks the tools, code runs and judges every one.
# --------------------------------------------------------------------------- #
MAX_TOOL_CALLS = 14
# The last call is reserved for recommend_actions, made by the loop once a
# verdict is reached; from DEADLINE calls used, the model is told to reach one.
DEADLINE = MAX_TOOL_CALLS - 2
DEADLINE_NOTE = ("You have used {used} of {total} tool calls. Reach a verdict now: conclude a tested fault "
                 "that passes the cutoff, or call declare_unknown (then propose_new_cause and "
                 "test_predictions if calls remain). The last call is reserved for recommend_actions, "
                 "which the system makes.")
# Reasoning models spend part of this budget before the visible reply; at 600 the
# longest call (propose_new_cause with its predictions) was cut off mid-JSON.
MAX_TOKENS_PER_CALL = 2000
RESULT_CHARS = 1500           # how much of each tool result the model is shown


def investigate_with_agent(case: Investigation, ctx: ToolContext, provider: Provider,
                           max_calls: int = MAX_TOOL_CALLS, on_step=None, on_think=None) -> Investigation:
    """The model chooses the next tool and says why; the registry runs it.

    Every number that decides anything comes from a tool: the fit, the cutoff,
    whether a prediction held. The model only chooses what to look at next and
    explains. It never sees the physics tools: the loop runs the checks before
    the first turn and screens each accepted hypothesis, so the conservation
    checks always apply. A model error, a timeout or a reply that is not one
    tool call hands the case to the scripted investigator, from where it is,
    and the report says so.

    on_think(call, max_calls) fires just before each model call, so a screen can
    show that the model is thinking; each step records the call's latency,
    tokens, raw reply and where the reply came from (live or cache).
    """
    from faultlab.agents import AGENTS, REPLY_FORMAT

    spec = AGENTS["investigator"]
    if not (case.alarm and case.alarm.fired):
        case.note("detect", "No alarm: the plant is operating normally. Nothing to investigate.")
        return case

    ctx.allowed = set(spec["tools"])
    from faultlab.llm.provider import model_label
    case.model = model_label(provider)

    def code_call(name: str, **kw) -> dict:
        # Calls the loop makes itself, outside the model's tool list.
        allowed, ctx.allowed = ctx.allowed, None
        try:
            result = execute_tool(name, kw, ctx)
        finally:
            ctx.allowed = allowed
        if on_step is not None:
            on_step(name, result, case)
        return result

    code_call("run_physics_checks")
    schemas = [s for s in tool_schemas("investigator") if s["name"] in ctx.allowed]
    catalogue = "\n".join(
        f"- {s['name']}: {s['description']}\n  input: {json.dumps(s['input_schema'].get('properties', {}))}"
        for s in schemas)
    history: list[str] = []
    calls = 0

    model_calls = max_calls - 1          # the last one is recommend_actions, made below
    while calls < model_calls:
        deadline = (DEADLINE_NOTE.format(used=calls, total=max_calls) + "\n\n"
                    if calls >= max_calls - 2 else "")
        prompt = (f"Tools:\n{catalogue}\n\nTool calls used: {calls} of {max_calls}.\n\n" + deadline +
                  "What has happened so far:\n" + ("\n\n".join(history) or "(nothing yet)") +
                  f"\n\n{REPLY_FORMAT}")
        if on_think is not None:
            on_think(calls + 1, max_calls)
        started = time.perf_counter()
        reply = provider.complete(prompt, system=spec["system"], max_tokens=MAX_TOKENS_PER_CALL,
                                  temperature=0.0)
        latency = round(time.perf_counter() - started, 2)
        case.tokens += int(reply.tokens or 0)
        if reply.error or not reply.text.strip():
            return _hand_over(case, ctx, f"model error: {reply.error or 'empty reply'}", on_step)
        origin = getattr(reply, "origin", "live")
        case.replies[origin] = case.replies.get(origin, 0) + 1
        payload = reply.json()
        if not (isinstance(payload, dict) and isinstance(payload.get("tool"), str)
                and isinstance(payload.get("input", {}), dict)):
            return _hand_over(case, ctx, "invalid model output: not one JSON tool call", on_step)

        name = payload["tool"]
        args = payload.get("input") or {}
        reason = str(payload.get("reason") or payload.get("why") or "").strip()[:400]
        result = execute_tool(name, args, ctx)
        calls += 1
        ok = bool(result.get("ok"))
        shown = json.dumps(result.get("data") if ok else result.get("error"), default=str)[:RESULT_CHARS]
        case.agent_steps.append({"call": calls, "tool": name, "input": args, "reason": reason,
                                 "ok": ok, "result": shown, "by": "model", "latency_s": latency,
                                 "tokens": int(reply.tokens or 0), "origin": origin,
                                 "live_error": getattr(reply, "live_error", None),
                                 "raw": reply.text[:4000]})
        case.note("agent", f"{name}: {reason}", tool=name, ok=ok, result=shown[:300])
        if on_step is not None:
            on_step(name, result, case)
        history.append(f"Call {calls}: {name} {json.dumps(args, default=str)[:300]}\n"
                       f"Your reason: {reason}\n"
                       f"{'Result' if ok else 'REFUSED'}: {shown}")

        if ok and name == "propose_hypothesis" and result["data"].get("accepted"):
            screened = code_call("screen_hypotheses")
            out = screened.get("data", {}).get("ruled_out", []) if screened.get("ok") else []
            if out:
                history.append("Physics checks (run by the system): ruled out "
                               + "; ".join(f"{r['id']}: {r['reason']}" for r in out))
        if ok and name == "recommend_actions":
            break
        if case.conclusion or (case.unknown and case.new_cause and case.new_cause.get("test")):
            break

    if not (case.conclusion or case.unknown):
        why = (f"the model used {calls} tool calls without reaching a verdict"
               if calls >= model_calls else "the model stopped without reaching a verdict")
        return _hand_over(case, ctx, why, on_step)

    _reserved_last_call(case, ctx, calls, code_call)
    case.note("agent", f"The model used {case.tokens} tokens over {calls} tool calls.", tokens=case.tokens)
    return case


def _reserved_last_call(case: Investigation, ctx: ToolContext, calls: int, code_call) -> None:
    """recommend_actions, once the verdict is in: the call the budget keeps back for it."""
    if any(st["tool"] == "recommend_actions" and st["ok"] for st in case.agent_steps):
        return
    result = code_call("recommend_actions")
    ok = bool(result.get("ok"))
    shown = json.dumps(result.get("data") if ok else result.get("error"), default=str)[:RESULT_CHARS]
    case.agent_steps.append({"call": calls + 1, "tool": "recommend_actions", "input": {}, "ok": ok,
                             "reason": "Reserved last call: the system asks for the recommended actions "
                                       "once a verdict is reached.",
                             "result": shown, "by": "code"})


def _hand_over(case: Investigation, ctx: ToolContext, why: str, on_step) -> Investigation:
    """Finish with the scripted investigator from the current state, and say so."""
    case.fallback = why
    case.note("agent", f"{why}. Finishing with the scripted investigator from the current state.")
    ctx.allowed = None
    ctx.actor = "agent:scripted"
    investigate_scripted(case, ctx, on_step=on_step)
    # The scripted investigator recommends only after a conclusion; an unknown
    # verdict still gets its safe, non-plant-changing steps.
    if case.unknown and not any(r.tool == "recommend_actions" and r.outcome == "ok" for r in ctx.audit_log):
        result = execute_tool("recommend_actions", {}, ctx)
        if on_step is not None:
            on_step("recommend_actions", result, case)
    case.note("agent", f"The model used {case.tokens} tokens before the hand-over.", tokens=case.tokens)
    return case


# --------------------------------------------------------------------------- #
def investigate(
    observed: pd.DataFrame,
    monitor: PCAMonitor,
    baseline: pd.DataFrame,
    *,
    mode: str = "auto",
    provider: Provider | None = None,
    simulator: Simulator | None = None,
    corpus: Corpus | None = None,
    truth: str | None = None,
    approvals: set[str] | None = None,
    on_step=None,
    on_think=None,
) -> Investigation:
    """Investigate one anomaly.

    mode: "scripted" (no model), "agent" (model drives), or "auto" (agent when a
    provider is configured, scripted otherwise).
    on_step: optional callback(tool_name, result, case) after every tool call,
    so a screen can show the belief moving. It observes; it cannot change a call.
    """
    case = new_investigation(observed, monitor, baseline,
                             simulator=simulator, corpus=corpus, truth=truth)
    ctx = ToolContext(case=case, actor="agent:investigator", approvals=set(approvals or ()))

    provider = provider or make_provider()
    use_agent = mode == "agent" or (mode == "auto" and getattr(provider, "name", "offline") != "offline")

    if use_agent:
        investigate_with_agent(case, ctx, provider, on_step=on_step, on_think=on_think)
    else:
        investigate_scripted(case, ctx, on_step=on_step)
    case.audit_log = ctx.audit_log  # type: ignore[attr-defined]
    return case
