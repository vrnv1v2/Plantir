"""The plan-then-test agent: the model proposes, code ranks, tests and decides.

Mock model replies only; no network. The cases are recorded TEP testing runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faultlab.knowledge.corpus import Corpus  # noqa: E402
from faultlab.llm.provider import MockProvider  # noqa: E402
from faultlab.orchestrator import (  # noqa: E402
    PLAN_CALLS, PLAN_WEIGHTS, TOP_K, investigate, investigate_plan_then_test, new_investigation,
)
from faultlab.plant.backends import make_simulator  # noqa: E402
from faultlab.report import render  # noqa: E402
from faultlab.science.abstain import recorded_cutoff  # noqa: E402
from faultlab.science.detect import recorded_monitor  # noqa: E402
from faultlab.tools.registry import ToolContext  # noqa: E402


@pytest.fixture(scope="module")
def tep():
    sim = make_simulator("tep")
    monitor, baseline = recorded_monitor(sim)
    return SimpleNamespace(sim=sim, monitor=monitor, baseline=baseline, corpus=Corpus(plant="tep"),
                           cutoff=recorded_cutoff(sim, monitor, baseline))


def _run(tep, fault, run, replies, **kw):
    case = new_investigation(tep.sim.load_case(fault, run), tep.monitor, tep.baseline,
                             simulator=tep.sim, corpus=tep.corpus)
    case.abstain_sigma = tep.cutoff
    ctx = ToolContext(case=case, actor="test")
    model = MockProvider(replies=list(replies))
    investigate_plan_then_test(case, ctx, model, **kw)
    return case, ctx, model


def _five(*ids, quote="not in any document"):
    return json.dumps({"hypotheses": [{"id": h, "rank": i + 1, "reason": f"gauges point to {h}",
                                       "source_id": "nowhere", "quote": quote} for i, h in enumerate(ids)]})


NEW_CAUSE = json.dumps({"plant_area": "feeds", "cause": "a feed header pressure loss",
                        "reasoning": "feed flows moved together",
                        "predictions": [{"variable": "xmeas_1", "direction": "down"},
                                        {"variable": "xmeas_4", "direction": "varies"},
                                        {"variable": "xmeas_9", "direction": "up"}]})
REPORT = json.dumps({"report": "The verdict and the fits are as the tools report."})


def _experiments(ctx):
    return [r.inputs.get("hypothesis_id") for r in ctx.audit_log
            if r.tool == "run_experiment" and r.outcome == "ok"]


def test_five_valid_hypotheses_and_exactly_three_are_tested(tep):
    case, ctx, model = _run(tep, "idv4", 1, [_five("idv4", "idv14", "idv10", "idv2", "idv6"), REPORT])
    assert len(_experiments(ctx)) == TOP_K
    assert [h["id"] for h in case.plan if h["status"] == "tested"] == _experiments(ctx)
    assert sum(h["status"] == "proposed, not tested" for h in case.plan) == 2
    assert case.conclusion and case.conclusion["hypothesis_id"] == "idv4"
    assert len(model.calls) <= PLAN_CALLS and case.model_report and case.fallback is None
    # The model's quotes were not real, so each fell back to a retrieved passage that verifies.
    assert all(h["quote_source"] == "retrieved" for h in case.plan)
    assert any(r.tool == "recommend_actions" and r.outcome == "ok" for r in ctx.audit_log)


def test_invalid_ids_and_duplicates_are_dropped_and_filled_from_the_classifier(tep):
    case, _, _ = _run(tep, "idv4", 1, [_five("idv4", "idv4", "idv99", "idv11", "idv14"), REPORT])
    ids = [h["id"] for h in case.plan]
    assert len(ids) == 5 == len(set(ids)) and "idv99" not in ids and "idv11" not in ids
    added = [h for h in case.plan if h["added"] == "code"]
    assert len(added) == 3 and all(h["components"]["model"] == 0 for h in added)
    step = next(s for s in case.agent_steps if s["tool"] == "plan:generate")
    assert "idv99" in step["reason"] and "idv11" in step["reason"]


def test_a_fault_ruled_out_by_physics_is_never_tested(tep):
    # On IDV 4 run 1 the condenser cooling check rules out IDV 12; the model ranks it first.
    case, ctx, _ = _run(tep, "idv4", 1, [_five("idv12", "idv4", "idv14", "idv10", "idv2"), REPORT])
    idv12 = next(h for h in case.plan if h["id"] == "idv12")
    assert idv12["ruled_out"] and not idv12["testable"] and idv12["status"] == "ruled out by physics"
    assert "idv12" not in _experiments(ctx) and len(_experiments(ctx)) == TOP_K
    assert case.plan[-1]["id"] == "idv12"


def test_the_verdict_is_the_codes_not_the_models_order(tep):
    # The model ranks the true cause 3rd; code tests it and concludes it because it fits.
    case, ctx, _ = _run(tep, "idv4", 1, [_five("idv14", "idv10", "idv4", "idv2", "idv6"), REPORT])
    assert "idv4" in _experiments(ctx)
    assert case.conclusion["hypothesis_id"] == "idv4"
    # A hidden fault: nothing known fits, whatever the model ranked first.
    case, ctx, _ = _run(tep, "idv7", 2, [_five("idv4", "idv14", "idv10", "idv2", "idv6"), NEW_CAUSE, REPORT])
    assert case.unknown and not case.conclusion
    assert case.new_cause and case.new_cause.get("test")
    assert "NO KNOWN MECHANISM FITS" in render(case, show_notebook=False)


def test_score_components_follow_the_weights(tep):
    case, _, _ = _run(tep, "idv4", 1, [_five("idv4", "idv14", "idv10", "idv2", "idv6"), REPORT])
    assert abs(sum(PLAN_WEIGHTS.values()) - 1) < 1e-9
    for h in case.plan:
        assert set(h["components"]) == set(PLAN_WEIGHTS)
        assert all(0 <= v <= 1 for v in h["components"].values())
        assert h["score"] == pytest.approx(sum(h["weights"][k] * h["components"][k] for k in h["weights"]),
                                           abs=1e-3)
    testable = [h["score"] for h in case.plan if h["testable"]]
    assert testable == sorted(testable, reverse=True)


@pytest.mark.parametrize("fault,run,replies,call", [
    ("idv4", 1, [], 1),                                          # no reply to the generate call
    ("idv7", 2, [_five("idv4", "idv14", "idv10", "idv2", "idv6")], 2),   # none to the new cause
    ("idv7", 2, [_five("idv4", "idv14", "idv10", "idv2", "idv6"), NEW_CAUSE], 3),  # none to the report
])
def test_a_model_error_at_each_call_hands_over_cleanly(tep, fault, run, replies, call):
    case, ctx, model = _run(tep, fault, run, replies)
    assert case.fallback and f"call {call}" in case.fallback
    assert case.model_source == "handed over to scripted"
    assert case.conclusion or case.unknown
    expected = "idv4" if fault == "idv4" else None
    assert (case.conclusion or {}).get("hypothesis_id") == expected
    assert any(r.tool == "recommend_actions" and r.outcome == "ok" for r in ctx.audit_log)
    assert not any(r.tool == "apply_action" for r in ctx.audit_log)
    assert len(model.calls) == call


def test_invalid_json_hands_over(tep):
    case, _, _ = _run(tep, "idv4", 1, ["I think it is the reactor."])
    assert case.fallback and "invalid model output at call 1" in case.fallback
    assert case.conclusion["hypothesis_id"] == "idv4"


def test_second_round_tests_the_rest_only_when_all_three_fail(tep):
    gen = _five("idv4", "idv14", "idv10", "idv2", "idv6")
    _, ctx, _ = _run(tep, "idv7", 2, [gen, NEW_CAUSE, REPORT])
    assert len(_experiments(ctx)) == TOP_K
    case, ctx, _ = _run(tep, "idv7", 2, [gen, NEW_CAUSE, REPORT], second_round=True)
    assert len(_experiments(ctx)) > TOP_K and case.unknown
    assert any(h.get("second_round") for h in case.plan)
    # A case whose first three include a passing fault never goes to a second round.
    _, ctx, _ = _run(tep, "idv4", 1, [gen, REPORT], second_round=True)
    assert len(_experiments(ctx)) == TOP_K


def test_stepwise_mode_is_still_the_tool_by_tool_loop(tep):
    calls = [json.dumps({"tool": "get_alarm", "input": {}, "reason": "look first"})]
    case = investigate(tep.sim.load_case("idv4", 1), tep.monitor, tep.baseline, mode="stepwise",
                       provider=MockProvider(replies=calls), simulator=tep.sim, corpus=tep.corpus)
    assert case.agent_steps[0]["tool"] == "get_alarm" and not case.plan
    assert case.fallback          # the mock ran out of replies: handed over, as before


def test_agent_mode_is_plan_then_test(tep):
    case = investigate(tep.sim.load_case("idv4", 1), tep.monitor, tep.baseline, mode="agent",
                       provider=MockProvider(replies=[_five("idv4", "idv14", "idv10", "idv2", "idv6"), REPORT]),
                       simulator=tep.sim, corpus=tep.corpus)
    model = [s["tool"] for s in case.agent_steps if s["by"] == "model"]
    assert case.plan and model == ["plan:generate", "plan:report"]
    # The code's steps are in the record too: the sandbox tests sit between the model's calls.
    tools = [s["tool"] for s in case.agent_steps]
    assert tools.index("plan:generate") < tools.index("run_experiment") < tools.index("plan:report")


def test_the_generate_prompt_sets_each_source_id_apart(tep):
    # Run together with the title ("[id] title: text"), a model copied both as the source_id
    # and no quote verified. Each id now sits on its own line, as the document's own id.
    _, _, model = _run(tep, "idv4", 1, [_five("idv4", "idv14", "idv10", "idv2", "idv6"), REPORT])
    prompt = str(model.calls[0])
    ids = [line.split("source_id: ", 1)[1].strip() for line in prompt.splitlines() if "- source_id: " in line]
    assert ids and all(tep.corpus.get(i) for i in ids)
    assert "\nKnown faults" in prompt and "idv7" not in prompt.lower()
