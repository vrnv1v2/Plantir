"""The investigation loop.

Two ways to drive the same tools:

    scripted   a fixed procedure, no model involved. Reproducible, free, and the
               control condition the evaluation compares against.
    agent      plan-then-test: the model proposes five hypotheses in one call,
               code ranks them and tests the top three, code decides; the model
               may then propose a new cause and writes the report. At most three
               model calls.
    stepwise   a model chooses the next tool each step, inside the registry's
               enforcement.
    Both model-driven modes fall back to scripted if the model is unavailable.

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
# longest call (propose_new_cause with its predictions) was cut off mid-JSON, and at
# 2000 gemini-4-hydrogen spent ~1600 tokens thinking and cut off the five-hypothesis
# plan. It is a ceiling, not a target: a model that thinks less is not charged for it.
MAX_TOKENS_PER_CALL = 16000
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
# Plan-then-test agent: the model proposes, code ranks, tests and decides.
# --------------------------------------------------------------------------- #
TOP_K = 3                     # hypotheses tested in the sandbox
N_HYPOTHESES = 5              # hypotheses the model is asked for
SECOND_ROUND = False          # if all TOP_K fail, also test the rest of the five before deciding
PLAN_CALLS = 3                # generate, new cause (only if nothing fits), report
# The order in which the five are tested. Each component is scaled to 0-1:
#   model       (6 - the model's rank) / 5; 0 for a fault code added to make up the five
#   classifier  the xgboost probability for the fault (tools/classify.py)
#   literature  the literature prior (tools/knowledge.literature_prior) over the largest of the five
#   watch       share of the alarm's top 6 readings on the fault's watch list (catalog.watch)
# They decide only what is tested first. The verdict is the fit against the
# cutoff (_verdict), whatever the order said.
PLAN_WEIGHTS = {"model": 0.40, "classifier": 0.30, "literature": 0.15, "watch": 0.15}


# The code's tool calls kept in case.agent_steps (by "code") in plan-then-test runs.
_PLAN_TRACED = {"get_alarm", "classify", "search_literature", "propose_hypothesis", "screen_hypotheses",
                "run_experiment", "conclude", "declare_unknown", "propose_new_cause", "test_predictions"}


class _ModelFailed(Exception):
    """A plan call failed: the reason, worded for the report."""


def investigate_plan_then_test(case: Investigation, ctx: ToolContext, provider: Provider, *,
                               top_k: int = TOP_K, second_round: bool = SECOND_ROUND,
                               on_step=None, on_think=None) -> Investigation:
    """At most three model calls; code ranks, tests and decides.

    1. Code reads the alarm, runs the physics checks, the classifier and a
       literature search. The model proposes five known faults, each with a
       reason and a quote. Code drops unknown ids and duplicates and makes up
       the five from the classifier's ranking.
    2. Code proposes all five (verified quotes; a model quote that fails falls
       back to the best retrieved passage, and says so), screens them with the
       physics checks, ranks them by PLAN_WEIGHTS and tests the top `top_k`
       testable ones. A fault ruled out by physics is never tested.
    3. Code decides (_verdict). If nothing fits, the model proposes a new cause
       and code tests its predictions. The model writes the report from the
       tool results; code calls recommend_actions.

    Any model error or unusable reply before the verdict hands the case to the
    scripted investigator; after it, the verdict stands and only the model's
    remaining steps are skipped. Either way the report says so.
    """
    from faultlab.agents import PLAN_GENERATE, PLAN_NEW_CAUSE, PLAN_REPORT, PLAN_SYSTEM
    from faultlab.llm.provider import model_label

    if not (case.alarm and case.alarm.fired):
        case.note("detect", "No alarm: the plant is operating normally. Nothing to investigate.")
        return case
    ctx.allowed = None                    # the model calls no tools here; code does
    case.model = model_label(provider)
    calls = {"n": 0}

    def code_call(name: str, **kw) -> dict:
        result = execute_tool(name, kw, ctx)
        if name in _PLAN_TRACED:
            # The code's own steps sit in the record beside the model's, so a report,
            # a trace and the replay show the whole investigation, not only the model's part.
            ok = bool(result.get("ok"))
            case.agent_steps.append({"call": calls["n"], "tool": name, "input": kw, "ok": ok, "by": "code",
                                     "reason": "", "result": json.dumps(result.get("data") if ok else
                                                                        result.get("error"), default=str)[:RESULT_CHARS]})
        if on_step is not None:
            on_step(name, result, case)
        return result

    def ask(tool: str, prompt: str) -> tuple[dict, dict]:
        calls["n"] += 1
        n = calls["n"]
        if on_think is not None:
            on_think(n, PLAN_CALLS)
        started = time.perf_counter()
        reply = provider.complete(prompt, system=PLAN_SYSTEM, max_tokens=MAX_TOKENS_PER_CALL, temperature=0.0)
        latency = round(time.perf_counter() - started, 2)
        case.tokens += int(reply.tokens or 0)
        if reply.error or not reply.text.strip():
            raise _ModelFailed(f"model error at call {n} ({tool}): {reply.error or 'empty reply'}")
        origin = getattr(reply, "origin", "live")
        case.replies[origin] = case.replies.get(origin, 0) + 1
        payload = reply.json()
        step = {"call": n, "tool": tool, "input": {}, "reason": "", "ok": isinstance(payload, dict),
                "result": "", "by": "model", "latency_s": latency, "tokens": int(reply.tokens or 0),
                "origin": origin, "live_error": getattr(reply, "live_error", None), "raw": reply.text[:4000]}
        case.agent_steps.append(step)
        if not isinstance(payload, dict):
            why = f"invalid model output at call {n} ({tool}): not one JSON object"
            step["result"] = why
            if on_step is not None:
                on_step(tool, {"ok": False, "error": {"message": why}}, case)
            raise _ModelFailed(why)
        return payload, step

    def emit(step: dict, data: dict, reason: str) -> None:
        step["reason"] = reason[:400]
        step["result"] = json.dumps(data, default=str)[:RESULT_CHARS]
        case.note("agent", f"{step['tool']}: {reason}", tool=step["tool"], ok=step["ok"])
        if on_step is not None:
            on_step(step["tool"], {"ok": True, "data": data} if step["ok"]
                    else {"ok": False, "error": {"message": reason}}, case)

    # ---- a. what code reads before the model says anything -------------------
    code_call("run_physics_checks")
    alarm = code_call("get_alarm").get("data") or {}
    cls = code_call("classify")
    ranking = cls["data"]["ranking"] if cls.get("ok") and cls["data"].get("available") else []
    query = " ".join(r["name"] for r in alarm.get("top_readings", [])[:4])
    lit = code_call("search_literature", query=query, k=8)
    passages = lit["data"]["passages"] if lit.get("ok") else []
    listed = code_call("list_mechanisms")
    mechs = {m["id"]: m for m in (listed.get("data") or {}).get("mechanisms", [])}

    # ---- b. model call 1: five hypotheses ------------------------------------
    try:
        payload, step = ask("plan:generate", PLAN_GENERATE.format(
            alarm=_alarm_text(alarm), physics=_physics_text(case), classifier=_classifier_text(ranking),
            passages=_passages_text(passages), faults=_faults_text(mechs.values())))
        items = payload.get("hypotheses")
        if not isinstance(items, list):
            step["ok"] = False
            emit(step, {}, "The reply had no list of hypotheses.")
            raise _ModelFailed("invalid model output at call 1 (plan:generate): no list of hypotheses")
    except _ModelFailed as exc:
        return _hand_over(case, ctx, str(exc), on_step)
    hyps, dropped = _clean_hypotheses(case, items, mechs, ranking)
    emit(step, {"hypotheses": hyps, "dropped": dropped},
         "Proposed " + ", ".join(h["id"] for h in hyps if h["added"] == "model")
         + (f"; dropped {', '.join(map(str, dropped))}" if dropped else ""))

    # ---- c. code proposes all five, screens them, ranks them -----------------
    for h in hyps:
        _propose(case, h, mechs[h["id"]], code_call)
    code_call("screen_hypotheses")
    case.plan = _rank(case, hyps, ranking, alarm)
    will_test = [h["id"] for h in case.plan if h["testable"]][:top_k]
    case.agent_steps.append({"call": calls["n"], "tool": "plan:rank", "input": {}, "ok": True, "by": "code",
                             "reason": f"Ranked the five by {_weights_text(case.plan)}; testing "
                                       f"{', '.join(will_test) or 'none'}.",
                             "result": json.dumps([{k: h[k] for k in ("id", "score")} for h in case.plan])})
    if on_step is not None:
        on_step("plan:rank", {"ok": True, "data": {"ranked": case.plan, "weights": PLAN_WEIGHTS,
                                                    "will_test": will_test}}, case)

    # ---- d. code tests the top k ---------------------------------------------
    from faultlab.science.abstain import cutoff

    def test(h: dict) -> None:
        r = code_call("run_experiment", hypothesis_id=h["id"])
        fit = case.fits.get(h["id"])
        h["status"] = "tested" if r.get("ok") and fit else "test refused"
        if fit:
            h["fit"] = round(fit.rmse_sigma, 3)

    for h in [h for h in case.plan if h["testable"]][:top_k]:
        test(h)
    cut = cutoff(case)
    if second_round and case.fits and all(f.rmse_sigma > cut for f in case.fits.values()):
        for h in case.plan:
            if h["testable"] and h["status"] == "proposed, not tested":
                h["second_round"] = True
                test(h)
    for h in case.plan:
        if "fit" in h:
            h["passes"] = h["fit"] <= cut
    if not case.fits:
        return _hand_over(case, ctx, "no proposed hypothesis could be tested", on_step)

    # ---- e. code decides -----------------------------------------------------
    _verdict(case, code_call)
    if not (case.conclusion or case.unknown):
        return _hand_over(case, ctx, "code could not reach a verdict from the tests", on_step)

    try:
        # ---- f. model call 2: a new cause, only if nothing known fits ---------
        if case.unknown and not case.conclusion:
            payload, step = ask("plan:new_cause", PLAN_NEW_CAUSE.format(
                alarm=_alarm_text(alarm), physics=_physics_text(case), cutoff=cut,
                tested=_tested_text(case), readings=_readings_text(case), areas=", ".join(_areas())))
            args = {k: payload.get(k) for k in ("plant_area", "cause", "reasoning", "predictions")}
            res = code_call("propose_new_cause", **args)
            if not res.get("ok"):
                step["ok"] = False
                why = (res.get("error") or {}).get("message", "refused")
                emit(step, {}, f"The proposed new cause was refused: {why[:200]}")
                raise _ModelFailed(f"invalid model output at call 2 (plan:new_cause): {why[:200]}")
            emit(step, {"plant_area": args["plant_area"], "cause": args["cause"],
                        "predictions": args["predictions"]}, str(args.get("reasoning") or ""))
            code_call("test_predictions")

        # ---- g. model call 3: the operator report, from the tool results -----
        payload, step = ask("plan:report", PLAN_REPORT.format(results=_results_text(case, cut)))
        text = payload.get("report")
        if not isinstance(text, str) or not text.strip():
            step["ok"] = False
            emit(step, {}, "The reply had no report text.")
            raise _ModelFailed(f"invalid model output at call {calls['n']} (plan:report): no report text")
        case.model_report = text.strip()[:2000]
        emit(step, {"report": case.model_report}, "Wrote the operator report from the tool results.")
    except _ModelFailed as exc:
        return _finish_after_verdict(case, str(exc), code_call)

    _recommend(case, code_call)
    case.note("agent", f"The model used {case.tokens} tokens over {calls['n']} calls.", tokens=case.tokens)
    return case


def _finish_after_verdict(case: Investigation, why: str, code_call) -> Investigation:
    """A model call failed after code had decided: the verdict stands, the model's
    remaining steps are skipped, and what is left for code (the actions) is done."""
    case.fallback = why
    case.note("agent", f"{why}. The verdict, decided by code, stands; the model's remaining steps "
                       "were skipped and the scripted investigator finished the case.")
    _recommend(case, code_call)
    return case


def _recommend(case: Investigation, code_call) -> None:
    result = code_call("recommend_actions")
    ok = bool(result.get("ok"))
    case.agent_steps.append({"call": len([s for s in case.agent_steps if s.get("by") == "model"]),
                             "tool": "recommend_actions", "input": {}, "ok": ok, "by": "code",
                             "reason": "Code asks for the recommended actions once the verdict is in.",
                             "result": json.dumps(result.get("data") if ok else result.get("error"),
                                                  default=str)[:RESULT_CHARS]})


def _clean_hypotheses(case: Investigation, items: list, mechs: dict, ranking: list) -> tuple[list[dict], list]:
    """The model's proposals, valid ids only, no repeats, made up to five by code."""
    from faultlab.tools.knowledge import literature_prior

    def rank_of(i_item):
        i, it = i_item
        r = it.get("rank") if isinstance(it, dict) else None
        return (r if isinstance(r, int) else 99, i)

    hyps, dropped, seen = [], [], set()
    for _, it in sorted(enumerate(items), key=rank_of):
        hid = it.get("id") if isinstance(it, dict) else None
        if hid not in mechs or hid in seen or len(hyps) >= N_HYPOTHESES:
            dropped.append(hid if isinstance(hid, str) else str(it)[:40])
            continue
        seen.add(hid)
        hyps.append({"id": hid, "model_rank": len(hyps) + 1, "added": "model",
                     "reason": str(it.get("reason") or "")[:400],
                     "source_id": str(it.get("source_id") or ""), "quote": str(it.get("quote") or "")})
    by_literature = sorted(mechs, key=lambda m: -literature_prior(case, m)[0])
    for hid in [r["fault"] for r in ranking if r["fault"] in mechs] + by_literature:
        if len(hyps) >= N_HYPOTHESES:
            break
        if hid in seen:
            continue
        seen.add(hid)
        hyps.append({"id": hid, "model_rank": None, "added": "code", "source_id": "", "quote": "",
                     "reason": "Added by code to make up five: next in the classifier's ranking"
                               + ("" if any(r["fault"] == hid for r in ranking) else " (or the literature's)")
                               + "."})
    return hyps, dropped


def _propose(case: Investigation, h: dict, mech: dict, code_call) -> None:
    """propose_hypothesis with the model's quote, else the best retrieved passage that verifies."""
    from faultlab.plant.catalog import literature_query

    base = {"id": h["id"], "mechanism": mech["label"], "kind": mech.get("kind", "process"),
            "prediction": f"The evidence window should match recorded or simulated runs of "
                          f"{mech['label'].lower()}."}
    if h["source_id"] and h["quote"]:
        r = code_call("propose_hypothesis", **base, source_id=h["source_id"], quote=h["quote"])
        if r.get("ok"):
            h["quote_source"] = "model"
            return
        h["quote_problem"] = (r.get("error") or {}).get("message", "refused")[:200]
    for hit in case.corpus.search(literature_query(case.plant, h["id"]), k=3):
        r = code_call("propose_hypothesis", **base, source_id=hit.doc_id, quote=hit.text[:150])
        if r.get("ok"):
            h.update(quote_source="retrieved", source_id=hit.doc_id, quote=hit.text[:150])
            return
    h["quote_source"] = None
    h["skipped_reason"] = "no quote that verifies: the hypothesis could not be proposed"


def _rank(case: Investigation, hyps: list[dict], ranking: list, alarm: dict) -> list[dict]:
    """Score each of the five on PLAN_WEIGHTS; ruled out or unproposed faults go last, untested."""
    from faultlab.plant.catalog import watch
    from faultlab.tools.knowledge import literature_prior

    probs = {r["fault"]: float(r["probability"]) for r in ranking}
    weights = dict(PLAN_WEIGHTS)
    if not ranking:                      # no classifier: its weight is shared out in proportion
        weights.pop("classifier")
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}
    priors = {h["id"]: (case.hypotheses[h["id"]].prior if h["id"] in case.hypotheses
                        else literature_prior(case, h["id"])[0]) for h in hyps}
    top_prior = max(priors.values()) or 1.0
    blamed = set(dict(case.alarm.top_variables(6)).keys()) if case.alarm else set()
    units = watch(case.plant)
    out = []
    for h in hyps:
        comps = {"model": (6 - h["model_rank"]) / 5 if h["model_rank"] else 0.0,
                 "classifier": probs.get(h["id"], 0.0),
                 "literature": priors[h["id"]] / top_prior,
                 "watch": len(blamed & units.get(h["id"], set())) / len(blamed) if blamed else 0.0}
        ruled = case.belief.rejected.get(h["id"])
        proposed = h["id"] in case.hypotheses
        out.append({**h, "components": {k: round(v, 3) for k, v in comps.items()},
                    "weights": {k: round(v, 3) for k, v in weights.items()},
                    "score": round(sum(weights[k] * comps[k] for k in weights), 4),
                    "ruled_out": ruled.split(": ", 1)[-1] if ruled else None,
                    "testable": proposed and not ruled,
                    "status": ("ruled out by physics" if ruled else
                               "could not be proposed" if not proposed else "proposed, not tested")})
    out.sort(key=lambda h: (not h["testable"], -h["score"]))
    for i, h in enumerate(out, 1):
        h["order"] = i
    return out


def _weights_text(plan: list[dict]) -> str:
    w = plan[0]["weights"] if plan else PLAN_WEIGHTS
    return " + ".join(f"{v:.2f} {k}" for k, v in w.items())


def _alarm_text(alarm: dict) -> str:
    lines = [f"Alarm at {alarm.get('alarm_hours', 0):.2f} h. The readings that moved most (at the alarm "
             "moment: direction and size in sigma of normal; over the one-hour evidence window: mean in "
             "sigma, spread as a multiple of normal):"]
    for r in alarm.get("top_readings", []):
        mean = r.get("window_mean_sigma")
        spread = r.get("window_spread_ratio")
        lines.append(f"- {r['variable']} ({r['name']}, {r.get('unit', '')}): {r['direction']} "
                     f"{r['size_sigma']:.1f} sigma at the alarm"
                     + (f"; window mean {mean:+.1f}" if mean is not None else "")
                     + (f", spread {spread:.1f}x" if spread is not None else ""))
    return "\n".join(lines)


def _physics_text(case: Investigation) -> str:
    return "\n".join(f"- {c.name.replace('_', ' ')}: {c.status}. {c.message}" for c in case.checks) or "(none)"


def _classifier_text(ranking: list) -> str:
    return "\n".join(f"- {r['fault']} ({r['label']}): {r['probability']:.2f}" for r in ranking[:7]) \
        or "(not available)"


def _passages_text(passages: list) -> str:
    # source_id on a line of its own: run together with the title, models copied both as the id.
    return "\n".join(f"- source_id: {p['source_id']}\n  title: {p['title']}\n  text: {p['text']}"
                     for p in passages) or "(none found)"


def _faults_text(mechs) -> str:
    return "\n".join(f"- {m['id']}: {m['label']}" + (f" ({m['type']})" if m.get("type") else "")
                     + (f". {m['description']}" if m.get("description") else "") for m in mechs)


def _tested_text(case: Investigation) -> str:
    lines = [f"- {h['id']} ({case.hypotheses[h['id']].mechanism}): fit {h['fit']:.2f} sigma"
             for h in case.plan if "fit" in h]
    lines += [f"- {h['id']}: ruled out by physics ({h['ruled_out']})" for h in case.plan if h["ruled_out"]]
    return "\n".join(lines)


def _readings_text(case: Investigation) -> str:
    from faultlab.plant.dictionary import describe

    return "\n".join(f"- {k}: {describe(k)}" for k in case.observed.columns)


def _areas() -> list[str]:
    import typing

    from faultlab.tools.unknown import NewCauseArgs

    return list(typing.get_args(NewCauseArgs.model_fields["plant_area"].annotation))


def _results_text(case: Investigation, cut: float) -> str:
    if case.conclusion:
        verdict = f"Verdict (code): {case.conclusion['hypothesis_id']} - tested and within the cutoff."
    else:
        verdict = "Verdict (code): no known mechanism fits - every tested known fault is past the cutoff."
    lines = [verdict, f"Cutoff: {cut:.2f} sigma.", "Tested:", _tested_text(case), "Physics checks:",
             _physics_text(case)]
    for h in case.plan:
        if h["status"] == "proposed, not tested":
            lines.append(f"Proposed, not tested: {h['id']}.")
    nc = case.new_cause or {}
    if nc.get("test"):
        rows = nc["test"]["predictions"]
        lines.append(f"Proposed new cause ({nc['plant_area']}): {nc['cause']}. "
                     f"{sum(r['held'] for r in rows)} of {len(rows)} predictions held:")
        lines += [f"- {r['variable']} {r['direction']}: {'held' if r['held'] else 'did not hold'}" for r in rows]
    return "\n".join(lines)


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
    second_round: bool = SECOND_ROUND,
) -> Investigation:
    """Investigate one anomaly.

    mode: "scripted" (no model); "agent" (plan-then-test: the model proposes five
    hypotheses, code ranks them and tests the top three); "stepwise" (the model
    picks each tool, up to MAX_TOOL_CALLS); "auto" (agent when a provider is
    configured, scripted otherwise).
    on_step: optional callback(tool_name, result, case) after every tool call,
    so a screen can show the belief moving. It observes; it cannot change a call.
    """
    case = new_investigation(observed, monitor, baseline,
                             simulator=simulator, corpus=corpus, truth=truth)
    ctx = ToolContext(case=case, actor="agent:investigator", approvals=set(approvals or ()))

    provider = provider or make_provider()
    use_agent = mode == "agent" or (mode == "auto" and getattr(provider, "name", "offline") != "offline")

    if mode == "stepwise":
        investigate_with_agent(case, ctx, provider, on_step=on_step, on_think=on_think)
    elif use_agent:
        investigate_plan_then_test(case, ctx, provider, second_round=second_round,
                                   on_step=on_step, on_think=on_think)
    else:
        investigate_scripted(case, ctx, on_step=on_step)
    case.audit_log = ctx.audit_log  # type: ignore[attr-defined]
    return case
