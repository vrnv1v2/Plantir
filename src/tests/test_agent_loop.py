"""The model-driven loop on TEP, with a scripted fake model: no network, no key.

What is checked is the part the model cannot change: which calls are refused
and why, what code decides, and that a broken model never ends a case.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faultlab.agents import AGENT_TOOLS  # noqa: E402
from faultlab.knowledge.corpus import Corpus  # noqa: E402
from faultlab.llm.provider import CachingProvider, MockProvider, OfflineProvider  # noqa: E402
from faultlab.orchestrator import investigate, investigate_with_agent, new_investigation  # noqa: E402
from faultlab.plant.backends import TEP_ROOT, make_simulator  # noqa: E402
from faultlab.report import render  # noqa: E402
from faultlab.science.abstain import recorded_cutoff  # noqa: E402
from faultlab.science.detect import recorded_monitor  # noqa: E402
from faultlab.science.evidence import default_norm  # noqa: E402
from faultlab.tools.registry import ToolContext, execute_tool, get_tool  # noqa: E402

pytestmark = pytest.mark.skipif(not (TEP_ROOT / "manifest.csv").exists(),
                                reason="TEP slice not present; run scripts/fetch_tep.py")


@pytest.fixture(scope="module")
def tep():
    sim = make_simulator("tep")
    monitor, baseline = recorded_monitor(sim)
    return SimpleNamespace(sim=sim, monitor=monitor, baseline=baseline, corpus=Corpus(plant="tep"),
                           cutoff=recorded_cutoff(sim, monitor, baseline))


def _case(tep, fault, run=1):
    case = new_investigation(tep.sim.load_case(fault, run), tep.monitor, tep.baseline,
                             simulator=tep.sim, corpus=tep.corpus)
    case.abstain_sigma = tep.cutoff
    return case, ToolContext(case=case, actor="agent:investigator")


def _propose(tep, ctx, fid, label):
    hit = tep.corpus.search(label, k=1)[0]
    out = execute_tool("propose_hypothesis", {
        "id": fid, "mechanism": label, "prediction": "the readings move as recorded",
        "kind": "process", "source_id": hit.doc_id, "quote": hit.text[:120]}, ctx)
    assert out["ok"] and out["data"]["accepted"], out


def _model(steps):
    """The steps the model chose; the reserved last call is the loop's own."""
    return [s for s in steps if s.get("by", "model") == "model"]


def _call(name, reason="", **kw):
    return json.dumps({"tool": name, "input": kw, "reason": reason or f"call {name}"})


# ------------------------------------------------------------------ conclude
def test_conclude_refuses_an_untested_fault(tep):
    case, ctx = _case(tep, "idv4")
    _propose(tep, ctx, "idv4", "Reactor cooling water inlet temperature step")
    out = execute_tool("conclude", {"hypothesis_id": "idv4", "reasoning": "it reads right"}, ctx)
    assert not out["ok"] and "has not been tested" in out["error"]["message"]
    assert case.conclusion is None


def test_conclude_refuses_a_fault_whose_fit_is_past_the_cutoff(tep):
    case, ctx = _case(tep, "idv17")             # cause never published: nothing known fits
    _propose(tep, ctx, "idv12", "Condenser cooling water inlet temperature varies")
    assert execute_tool("run_experiment", {"hypothesis_id": "idv12"}, ctx)["ok"]
    assert case.fits["idv12"].rmse_sigma > tep.cutoff
    out = execute_tool("conclude", {"hypothesis_id": "idv12", "reasoning": "closest"}, ctx)
    assert not out["ok"] and "fits poorly" in out["error"]["message"]
    assert case.conclusion is None


# ------------------------------------------------------------ declare_unknown
def test_declare_unknown_needs_two_tested_faults(tep):
    case, ctx = _case(tep, "idv17")
    _propose(tep, ctx, "idv12", "Condenser cooling water inlet temperature varies")
    execute_tool("run_experiment", {"hypothesis_id": "idv12"}, ctx)
    out = execute_tool("declare_unknown", {}, ctx)
    assert not out["ok"] and "at least 2" in out["error"]["message"]
    assert case.unknown is None


def test_declare_unknown_is_refused_while_a_tested_fault_passes(tep):
    case, ctx = _case(tep, "idv4")
    _propose(tep, ctx, "idv4", "Reactor cooling water inlet temperature step")
    _propose(tep, ctx, "idv14", "Reactor cooling water valve sticking")
    for h in ("idv4", "idv14"):
        execute_tool("run_experiment", {"hypothesis_id": h}, ctx)
    assert case.fits["idv4"].rmse_sigma <= tep.cutoff
    out = execute_tool("declare_unknown", {}, ctx)
    assert not out["ok"] and "idv4" in out["error"]["message"]
    assert case.unknown is None


# -------------------------------------------------------- propose_new_cause
def _declared(tep):
    case, ctx = _case(tep, "idv17")
    _propose(tep, ctx, "idv12", "Condenser cooling water inlet temperature varies")
    _propose(tep, ctx, "idv8", "A, B, C feed composition varies")
    for h in ("idv12", "idv8"):
        execute_tool("run_experiment", {"hypothesis_id": h}, ctx)
    assert execute_tool("declare_unknown", {"reasoning": "both far"}, ctx)["ok"]
    return case, ctx


NEW = {"plant_area": "reactor", "cause": "reactor feed preheater fault", "reasoning": "temperature led",
       "predictions": [{"variable": "xmeas_9", "direction": "up"}, {"variable": "xmv_10", "direction": "up"},
                       {"variable": "xmeas_21", "direction": "down"}]}


def test_propose_new_cause_is_refused_before_declare_unknown(tep):
    case, ctx = _case(tep, "idv17")
    out = execute_tool("propose_new_cause", NEW, ctx)
    assert not out["ok"] and "declare_unknown" in out["error"]["message"]
    assert case.new_cause is None


def test_propose_new_cause_is_refused_for_readings_that_do_not_exist(tep):
    case, ctx = _declared(tep)
    bad = dict(NEW, predictions=NEW["predictions"][:2] + [{"variable": "xmeas_99", "direction": "up"}])
    out = execute_tool("propose_new_cause", bad, ctx)
    assert not out["ok"] and "xmeas_99" in out["error"]["message"]
    too_few = dict(NEW, predictions=NEW["predictions"][:2])
    assert execute_tool("propose_new_cause", too_few, ctx)["error"]["code"] == "invalid_input"
    assert execute_tool("propose_new_cause", NEW, ctx)["ok"]
    assert execute_tool("test_predictions", {}, ctx)["ok"]
    # A cause chosen after seeing the result would be fitted to it.
    again = execute_tool("propose_new_cause", NEW, ctx)
    assert not again["ok"] and "already tested" in again["error"]["message"]


# --------------------------------------------------------- test_predictions
def test_predictions_are_judged_on_the_window_mean():
    norm = default_norm()
    mean, std = pd.Series(norm["mean"], index=norm["columns"]), pd.Series(norm["std"], index=norm["columns"])
    df = pd.DataFrame(np.tile(mean.to_numpy(), (100, 1)), columns=norm["columns"],
                      index=pd.Index(np.arange(100) * 0.05, name="hours_elapsed"))
    window = slice(45, 65)                      # alarm step 50: rows 45..64
    df.iloc[window, df.columns.get_loc("xmeas_9")] += 3.0 * std["xmeas_9"]      # up 3 sigma
    df.iloc[window, df.columns.get_loc("xmv_10")] -= 3.0 * std["xmv_10"]        # down 3 sigma
    df.iloc[window, df.columns.get_loc("xmeas_1")] += 1.5 * std["xmeas_1"]      # up, but only 1.5
    df.iloc[window, df.columns.get_loc("xmeas_7")] += 3.0 * std["xmeas_7"]      # up, predicted down
    notes = []
    case = SimpleNamespace(observed=df, alarm=SimpleNamespace(fired=True, onset_index=50),
                           new_cause={"predictions": [
                               {"variable": "xmeas_9", "direction": "up"},
                               {"variable": "xmv_10", "direction": "down"},
                               {"variable": "xmeas_1", "direction": "up"},
                               {"variable": "xmeas_7", "direction": "down"}], "test": None},
                           note=lambda *a, **k: notes.append(a))
    out = execute_tool("test_predictions", {}, ToolContext(case=case))
    assert out["ok"], out
    held = {p["variable"]: p["held"] for p in out["data"]["predictions"]}
    assert held == {"xmeas_9": True, "xmv_10": True, "xmeas_1": False, "xmeas_7": False}
    assert out["data"]["share_held"] == 0.5
    assert out["data"]["predictions"][0]["window_mean_sigma"] == pytest.approx(3.0)


# ----------------------------------------------------------------- get_alarm
def test_first_get_alarm_matches_the_monitor(tep):
    case, ctx = _case(tep, "idv6", 2)
    out = execute_tool("get_alarm", {}, ctx)["data"]
    alarm = tep.monitor.detect(tep.sim.load_case("idv6", 2))
    assert out["alarm_step"] == alarm.onset_index
    assert out["alarm_hours"] == pytest.approx(alarm.onset_hours)
    assert [r["variable"] for r in out["top_readings"]] == [k for k, _ in alarm.top_variables(5)]
    for r in out["top_readings"]:
        dev = alarm.deviations[r["variable"]]
        assert r["direction"] == ("up" if dev >= 0 else "down")
        assert r["size_sigma"] == pytest.approx(abs(dev), abs=0.01)
    assert out["evidence_window"]["samples"] == 20


# --------------------------------------------------------------------- loop
def _good_script(tep):
    hit = tep.corpus.search("Reactor cooling water inlet temperature step", k=1)[0]
    return [
        _call("get_alarm", "Start with the alarm."),
        _call("classify", "A first ranking."),
        _call("propose_hypothesis", "The reactor cooling gauges moved.", id="idv4",
              mechanism="Reactor cooling water inlet temperature step", prediction="valve opens",
              kind="process", source_id=hit.doc_id, quote=hit.text[:120]),
        _call("apply_action", "Try to change the plant.", action="anything"),
        _call("run_experiment", "Test it.", hypothesis_id="idv4"),
        _call("conclude", "Tested and passes.", hypothesis_id="idv4", reasoning="fits the record"),
    ]


def test_the_loop_concludes_and_never_applies_an_action(tep, monkeypatch):
    applied = []
    tool = get_tool("apply_action")
    monkeypatch.setattr(tool, "handler", lambda *a, **k: applied.append(a))
    case, ctx = _case(tep, "idv4")
    model = MockProvider(replies=_good_script(tep))
    investigate_with_agent(case, ctx, model)
    assert case.fallback is None and case.conclusion["hypothesis_id"] == "idv4"
    assert [s["tool"] for s in case.agent_steps][:3] == ["get_alarm", "classify", "propose_hypothesis"]
    assert all(s["reason"] for s in case.agent_steps)
    refused = [s for s in case.agent_steps if s["tool"] == "apply_action"]
    assert refused and not refused[0]["ok"] and "not one of your tools" in refused[0]["result"]
    assert applied == [] and "apply_action" not in AGENT_TOOLS
    assert not any(r.tool == "apply_action" and r.outcome == "ok" for r in ctx.audit_log)
    # The loop ran physics and recommend_actions itself.
    tools = [r.tool for r in ctx.audit_log]
    assert tools[0] == "run_physics_checks" and "screen_hypotheses" in tools and tools[-1] == "recommend_actions"
    assert "AGENT STEPS" in render(case, show_notebook=False)


def test_a_model_error_mid_loop_hands_over_and_the_case_completes(tep):
    case, ctx = _case(tep, "idv4")
    model = MockProvider(replies=_good_script(tep)[:3])   # then empty replies: the model is gone
    investigate_with_agent(case, ctx, model)
    assert case.fallback and "model error" in case.fallback
    assert case.conclusion is not None or case.unknown is not None
    assert case.conclusion["hypothesis_id"] == "idv4"
    assert "HANDED OVER" in render(case, show_notebook=False)
    assert ctx.allowed is None and ctx.actor == "agent:scripted"


def test_invalid_output_hands_over(tep):
    case, ctx = _case(tep, "idv4")
    investigate_with_agent(case, ctx, MockProvider(replies=["I think it is the reactor."]))
    assert case.fallback and "invalid model output" in case.fallback
    assert case.conclusion is not None


def test_the_call_budget_is_fourteen_with_the_last_kept_for_recommend_actions(tep):
    case, ctx = _case(tep, "idv4")
    model = MockProvider(replies=[_call("get_alarm")] * 20)
    investigate_with_agent(case, ctx, model)
    # Thirteen model calls; no verdict, so the scripted investigator finishes the case.
    assert len(case.agent_steps) == 13 and len(model.calls) == 13
    assert case.fallback and "13 tool calls without reaching a verdict" in case.fallback
    assert "Reach a verdict now" in model.calls[12] and "Reach a verdict now" not in model.calls[11]
    assert "12 of 14" in model.calls[12]
    assert case.conclusion or case.unknown
    assert any(r.tool == "recommend_actions" and r.outcome == "ok" for r in ctx.audit_log)


def test_a_verdict_at_the_deadline_gets_the_reserved_last_call(tep):
    script = _good_script(tep)
    pad = [_call("get_belief", "Where do things stand?")] * (13 - len(script))
    case, ctx = _case(tep, "idv4")
    investigate_with_agent(case, ctx, MockProvider(replies=pad + script))
    assert case.fallback is None and case.conclusion["hypothesis_id"] == "idv4"
    last = case.agent_steps[-1]
    assert last["tool"] == "recommend_actions" and last["by"] == "code" and last["ok"] and last["call"] <= 14
    assert len(case.agent_steps) <= 14


def test_the_unknown_route_ends_on_tested_predictions(tep):
    def p(fid, label):
        hit = tep.corpus.search(label, k=1)[0]
        return _call("propose_hypothesis", id=fid, mechanism=label, prediction="as recorded",
                     kind="process", source_id=hit.doc_id, quote=hit.text[:120])
    script = [_call("get_alarm"), p("idv12", "Condenser cooling water inlet temperature varies"),
              p("idv8", "A, B, C feed composition varies"),
              _call("run_experiment", hypothesis_id="idv12"), _call("run_experiment", hypothesis_id="idv8"),
              _call("declare_unknown", reasoning="both are far"),
              _call("propose_new_cause", **NEW), _call("test_predictions")]
    case, ctx = _case(tep, "idv17")
    investigate_with_agent(case, ctx, MockProvider(replies=script))
    assert case.fallback is None and case.conclusion is None
    assert case.unknown and case.new_cause["test"]["share_held"] is not None
    assert ctx.audit_log[-1].tool == "recommend_actions" and ctx.audit_log[-1].outcome == "ok"
    last = case.agent_steps[-1]
    assert last["tool"] == "recommend_actions" and last["by"] == "code"
    actions = json.loads(last["result"])["actions"]
    assert actions and not any(a["changes_the_plant"] for a in actions)
    assert any("inspect" in a["action"] for a in actions) and any("engineer" in a["action"] for a in actions)
    assert case.new_cause["plant_area"] in actions[0]["action"]
    assert not any(r.tool == "apply_action" for r in ctx.audit_log)
    assert "NO KNOWN MECHANISM FITS" in render(case, show_notebook=False)


def test_no_alarm_means_nothing_to_investigate(tep):
    quiet = tep.sim.load("none", 45, "train")
    assert not tep.monitor.detect(quiet).fired
    model = MockProvider(replies=[_call("get_alarm")])
    case = investigate(quiet, tep.monitor, tep.baseline, mode="agent", provider=model, simulator=tep.sim)
    assert model.calls == [] and case.conclusion is None
    assert "operating normally" in case.notebook[-1].text


def test_cached_replies_replay_offline(tep, tmp_path):
    first, ctx1 = _case(tep, "idv4")
    investigate_with_agent(first, ctx1, CachingProvider(MockProvider(replies=_good_script(tep)), tmp_path))
    replay, ctx2 = _case(tep, "idv4")
    cached = CachingProvider(OfflineProvider(), tmp_path)
    investigate_with_agent(replay, ctx2, cached)
    assert replay.fallback is None and cached.hits == len(_model(first.agent_steps))
    strip = lambda steps: [(s["tool"], s["reason"], s["ok"], s["result"]) for s in steps]
    assert strip(replay.agent_steps) == strip(first.agent_steps)
    assert replay.conclusion["hypothesis_id"] == first.conclusion["hypothesis_id"]


def test_each_model_step_records_latency_tokens_and_the_raw_reply(tep):
    case, ctx = _case(tep, "idv4")
    seen = []
    investigate_with_agent(case, ctx, MockProvider(replies=_good_script(tep)),
                           on_think=lambda call, of: seen.append((call, of)))
    steps = _model(case.agent_steps)
    assert steps and seen == [(s["call"], 14) for s in steps]
    for s in steps:
        assert s["by"] == "model" and s["origin"] == "live" and s["latency_s"] >= 0
        assert json.loads(s["raw"])["tool"] == s["tool"]
    assert case.model_source == "live: mock"
    assert "Model: live: mock" in render(case)


def test_a_replayed_case_says_so(tep, tmp_path):
    first, ctx1 = _case(tep, "idv4")
    investigate_with_agent(first, ctx1, CachingProvider(MockProvider(replies=_good_script(tep)), tmp_path))
    again, ctx2 = _case(tep, "idv4")
    investigate_with_agent(again, ctx2, CachingProvider(OfflineProvider(), tmp_path))
    assert again.model_source == "replayed from cache"
    assert all(s["origin"] == "cache" for s in _model(again.agent_steps))


class _Slow:
    """A model that answers too late."""
    name = "slow"

    def __init__(self, text="", delay=0.5):
        self.text, self.delay = text, delay

    def complete(self, prompt, *, system="", max_tokens=1200, temperature=0.2):
        import time

        from faultlab.llm.provider import LLMReply
        time.sleep(self.delay)
        return LLMReply(self.text, self.name)


def test_a_call_over_the_time_limit_fails_or_replays_its_recording(tmp_path):
    from faultlab.llm.provider import ReplayOnFailureProvider, _cache_key

    late = ReplayOnFailureProvider(_Slow('{"tool": "get_alarm"}'), tmp_path, timeout=0.1)
    out = late.complete("p", system="s", max_tokens=10, temperature=0.0)
    assert out.error and out.error.startswith("timeout") and late.hits == 0
    (tmp_path / f"{_cache_key('s', 'p', 10, 0.0)}.json").write_text(
        json.dumps({"text": '{"tool": "classify"}', "tokens": 7}), encoding="utf-8")
    out = late.complete("p", system="s", max_tokens=10, temperature=0.0)
    assert out.origin == "cache" and out.text == '{"tool": "classify"}' and out.live_error.startswith("timeout")
    fast = ReplayOnFailureProvider(_Slow('{"tool": "get_belief"}', delay=0.0), tmp_path, timeout=5)
    out = fast.complete("p", system="s", max_tokens=10, temperature=0.0)
    assert out.origin == "live" and out.text == '{"tool": "get_belief"}'


def test_failed_live_calls_replay_when_recorded_and_hand_over_when_not(tep, tmp_path):
    from faultlab.llm.provider import ReplayOnFailureProvider

    first, ctx1 = _case(tep, "idv4")
    investigate_with_agent(first, ctx1, CachingProvider(MockProvider(replies=_good_script(tep)), tmp_path))
    files = sorted(tmp_path.glob("*.json"))
    replayed, ctx2 = _case(tep, "idv4")
    investigate_with_agent(replayed, ctx2, ReplayOnFailureProvider(OfflineProvider(), tmp_path))
    assert replayed.fallback is None and replayed.conclusion["hypothesis_id"] == "idv4"
    assert all(s["origin"] == "cache" and s["live_error"] == "offline" for s in _model(replayed.agent_steps))
    assert replayed.model_source == "replayed from cache"
    assert sorted(tmp_path.glob("*.json")) == files          # replaying never records
    empty = tmp_path / "empty"
    lost, ctx3 = _case(tep, "idv4")
    investigate_with_agent(lost, ctx3, ReplayOnFailureProvider(OfflineProvider(), empty))
    assert lost.fallback and lost.model_source == "handed over to scripted"
    assert lost.conclusion or lost.unknown


# ------------------------------------------------------- hidden faults masked
def test_hidden_fault_numbers_are_masked_in_every_form():
    from faultlab.tools.knowledge import MASK, mask_hidden

    assert mask_hidden("Fault 11 Reactor Cooling Water Inlet Temperature (alias 4,14)") == \
        f"{MASK} Reactor Cooling Water Inlet Temperature (alias 4,14)"
    assert mask_hidden("Fault 4 Reactor Cooling Water Inlet Temperature & Step (alias 11,14)") == \
        f"Fault 4 Reactor Cooling Water Inlet Temperature & Step (alias {MASK},14)"
    assert mask_hidden("(alias 5, 15)") == f"(alias {MASK}, 15)"
    assert mask_hidden("IDV(11) is not IDV(4); idv7, IDV 13 and IDV13 neither") == \
        f"{MASK} is not IDV(4); {MASK}, {MASK} and {MASK} neither"
    assert mask_hidden("Faults 1, 2 and 18") == f"Faults {MASK}, 2 and {MASK}"
    # Known faults and the excluded ones keep their numbers; so do bigger numbers.
    for keep in ("Fault 10 C Feed Temperature", "Fault 12 (alias 15)", "Fault 2 B Composition",
                 "IDV 14", "Fault 3 D feed", "stream 11", "Fault 110"):
        assert mask_hidden(keep) == keep, keep


def test_the_model_sees_masked_passages_and_can_still_cite_them(tep):
    import re as _re

    from faultlab.tools.knowledge import MASK

    case, ctx = _case(tep, "idv11", 6)
    out = execute_tool("search_literature", {"query": "reactor cooling water inlet temperature step", "k": 10}, ctx)
    texts = [p["text"] for p in out["data"]["passages"]]
    assert any(MASK in t for t in texts) and MASK in out["data"]["note"]
    hidden = _re.compile(r"\b(?:fault|idv|alias)\D{0,3}\(?\s*(1|5|7|11|13|1[6-9]|20)(?!\d)", _re.I)
    assert not any(hidden.search(t) for t in texts), texts
    shown = next(p for p in out["data"]["passages"] if p["text"].startswith("Fault 4 ") and MASK in p["text"])
    ok = execute_tool("propose_hypothesis", {
        "id": "idv4", "mechanism": "cooling water inlet step", "prediction": "valve opens",
        "kind": "process", "source_id": shown["source_id"], "quote": shown["text"]}, ctx)
    assert ok["ok"] and ok["data"]["accepted"], ok
    forged = shown["text"].replace(f"alias {MASK}", "alias 99")
    bad = execute_tool("propose_hypothesis", {
        "id": "idv14", "mechanism": "valve sticking", "prediction": "valve cycles",
        "kind": "actuator", "source_id": shown["source_id"], "quote": forged}, ctx)
    assert not bad["ok"] and "quote was not found" in bad["error"]["message"]
    # Only what the model is shown is masked: the corpus itself is untouched.
    assert any("alias 11,14" in p.text for p in tep.corpus.search("reactor cooling water inlet temperature step", k=10))


# ------------------------------------------------------ predictions: varies
def _synthetic(edits):
    """A flat normal run with `edits(df, std)` applied to the evidence window (alarm step 50)."""
    norm = default_norm()
    mean, std = pd.Series(norm["mean"], index=norm["columns"]), pd.Series(norm["std"], index=norm["columns"])
    df = pd.DataFrame(np.tile(mean.to_numpy(), (100, 1)), columns=norm["columns"],
                      index=pd.Index(np.arange(100) * 0.05, name="hours_elapsed"))
    edits(df, std, slice(45, 65))
    return df


def _test(df, predictions):
    case = SimpleNamespace(observed=df, alarm=SimpleNamespace(fired=True, onset_index=50),
                           new_cause={"predictions": predictions, "test": None}, note=lambda *a, **k: None)
    out = execute_tool("test_predictions", {}, ToolContext(case=case))
    assert out["ok"], out
    return {p["variable"]: p for p in out["data"]["predictions"]}, out["data"]


def test_varies_holds_when_the_window_spread_is_over_twice_normal():
    def edits(df, std, w):
        swing = np.where(np.arange(20) % 2, 1.0, -1.0)            # mean 0, std about 1x the amplitude
        df.iloc[w, df.columns.get_loc("xmeas_21")] += 3.0 * swing * std["xmeas_21"]   # spread ~3x
        df.iloc[w, df.columns.get_loc("xmv_10")] += 1.5 * swing * std["xmv_10"]       # ~1.5x: not enough
        df.iloc[w, df.columns.get_loc("xmeas_9")] += 3.0 * std["xmeas_9"]             # a step, no spread
    rows, data = _test(_synthetic(edits), [
        {"variable": "xmeas_21", "direction": "varies"},
        {"variable": "xmv_10", "direction": "varies"},
        {"variable": "xmeas_9", "direction": "varies"},
        {"variable": "xmeas_7", "direction": "varies"}])
    assert rows["xmeas_21"]["held"] and rows["xmeas_21"]["window_spread_ratio"] > 2
    assert not rows["xmv_10"]["held"] and 1 < rows["xmv_10"]["window_spread_ratio"] < 2
    assert not rows["xmeas_9"]["held"]                              # moved, but did not fluctuate
    assert not rows["xmeas_7"]["held"] and rows["xmeas_7"]["window_spread_ratio"] == 0
    # A fluctuating reading has a window mean near zero: up or down would have failed it.
    assert abs(rows["xmeas_21"]["window_mean_sigma"]) < 2
    assert "varies held if the window's spread is over 2x normal" in data["rule"]


def test_up_and_down_keep_the_two_sigma_rule_alongside_varies():
    def edits(df, std, w):
        df.iloc[w, df.columns.get_loc("xmeas_9")] += 2.5 * std["xmeas_9"]
        df.iloc[w, df.columns.get_loc("xmv_10")] -= 1.9 * std["xmv_10"]
    rows, _ = _test(_synthetic(edits), [{"variable": "xmeas_9", "direction": "up"},
                                        {"variable": "xmv_10", "direction": "down"},
                                        {"variable": "xmeas_21", "direction": "varies"}])
    assert rows["xmeas_9"]["held"] and not rows["xmv_10"]["held"] and not rows["xmeas_21"]["held"]


def test_propose_new_cause_accepts_varies_and_nothing_else(tep):
    case, ctx = _declared(tep)
    bad = execute_tool("propose_new_cause", {**NEW, "predictions": [
        {"variable": "xmeas_9", "direction": "sideways"}, {"variable": "xmv_10", "direction": "up"},
        {"variable": "xmeas_21", "direction": "down"}]}, ctx)
    assert not bad["ok"] and bad["error"]["code"] == "invalid_input"
    ok = execute_tool("propose_new_cause", {**NEW, "predictions": [
        {"variable": "xmeas_9", "direction": "varies"}, {"variable": "xmv_10", "direction": "up"},
        {"variable": "xmeas_21", "direction": "down"}]}, ctx)
    assert ok["ok"] and ok["data"]["predictions"][0]["direction"] == "varies"


def test_get_alarm_gives_the_window_mean_and_spread_it_tests_on(tep):
    from faultlab.agents import AGENT_PROMPT
    from faultlab.science.evidence import evidence

    case, ctx = _case(tep, "idv4", 1)
    out = execute_tool("get_alarm", {}, ctx)["data"]
    feats = evidence(case.observed, case.alarm.onset_index, norm=case.monitor.norm)["features"]
    for r in out["top_readings"]:
        assert r["window_mean_sigma"] == pytest.approx(feats.at[r["variable"], "mean"], abs=0.006)
        assert r["window_spread_ratio"] == pytest.approx(feats.at[r["variable"], "std"], abs=0.006)
        assert r["size_sigma"] == pytest.approx(abs(case.alarm.deviations[r["variable"]]), abs=0.006)
    assert "tested on the window" in out["note"] and "not the alarm moment" in get_tool("get_alarm").description
    assert "predict 'varies'" in AGENT_PROMPT
