"""The evaluation's agent row on TEP: what the model may see, and how it is scored.

A scripted fake model, so no key and no network. Checked: an unknown fault is
neither listed nor testable, a model that stops replying is flagged as handed
over, and the score is the agent's own conclusion.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals"))

import run as ev  # noqa: E402
from faultlab.llm.provider import MockProvider  # noqa: E402
from faultlab.plant.backends import TEP_ROOT  # noqa: E402

pytestmark = pytest.mark.skipif(not (TEP_ROOT / "manifest.csv").exists(),
                                reason="TEP slice not present; run scripts/fetch_tep.py")


@pytest.fixture(scope="module")
def suite():
    s = ev.Suite.build(plant="tep", split="even")
    return s, ev.calibrate_tep_abstain(s, runs_per_fault=2)


def _call(name, **kw):
    return json.dumps({"tool": name, "input": kw, "reason": f"call {name}"})


def _shown(provider, call_no: int, tool: str) -> str:
    """What the model was shown for one call (cut at RESULT_CHARS, so read as text)."""
    return provider.calls[call_no].split(f"Call {call_no}: {tool}")[1].split(f"Call {call_no + 1}")[0]


def test_agent_cannot_reach_an_unknown_fault(suite):
    s, threshold = suite
    observed = s.simulator.load_case("idv1", 1)
    hit = s.corpus.search("A/C feed ratio step", k=1)[0]
    provider = MockProvider(replies=[
        _call("get_alarm"),
        _call("list_mechanisms"),
        _call("propose_hypothesis", id="idv1", mechanism="A/C feed ratio step", prediction="p",
              kind="process", source_id=hit.doc_id, quote=hit.text[:100]),
    ])  # then silence: the loop must hand over, and the row must say so
    out = ev.method_agent_stepwise(s, observed, "idv1", s.candidates, provider, threshold)

    listed = _shown(provider, 2, "list_mechanisms")
    assert '"id": "idv2"' in listed and '"id": "idv1"' not in listed
    assert "REFUSED" in provider.calls[-1]
    assert out.extra["handed_over"] is True


def test_agent_score_is_its_own_conclusion(suite):
    s, threshold = suite
    observed = s.simulator.load_case("idv6", 1)
    hit = s.corpus.search("A feed loss", k=1)[0]
    provider = MockProvider(replies=[
        _call("get_alarm"),
        _call("propose_hypothesis", id="idv6", mechanism="A feed loss", prediction="p",
              kind="process", source_id=hit.doc_id, quote=hit.text[:100]),
        _call("run_experiment", hypothesis_id="idv6"),
        _call("conclude", hypothesis_id="idv6", reasoning="it fits"),
    ])
    out = ev.method_agent_stepwise(s, observed, "idv6", s.candidates, provider, threshold)
    assert out.predicted == "idv6" and out.extra["handed_over"] is False and out.experiments == 1



def test_the_agent_row_is_plan_then_test_and_scores_codes_verdict(suite):
    s, threshold = suite
    observed = s.simulator.load_case("idv6", 1)
    five = json.dumps({"hypotheses": [{"id": h, "rank": i + 1, "reason": "r", "source_id": "x", "quote": "y"}
                                      for i, h in enumerate(["idv6", "idv2", "idv4", "idv10", "idv14"])]})
    provider = MockProvider(replies=[five, json.dumps({"report": "As the tools report."})])
    out = ev.method_agent(s, observed, "idv6", s.candidates, provider, threshold)
    assert out.method == "agent" and out.predicted == "idv6"
    assert out.extra["handed_over"] is False and out.extra["calls"] == 2 and out.experiments == 3
