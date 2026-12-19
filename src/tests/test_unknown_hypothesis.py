"""The model's untested hypothesis for an unknown fault: validated, labelled, powerless.

A fake model stands in for the real one, so these run with no key and no network.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from faultlab.llm.provider import MockProvider, OfflineProvider  # noqa: E402
from faultlab.orchestrator import investigate  # noqa: E402
from faultlab.plant.backends import TEP_ROOT, make_simulator  # noqa: E402
from faultlab.science.abstain import no_known_fits  # noqa: E402
from faultlab.science.detect import PCAMonitor, recorded_monitor  # noqa: E402
from faultlab.tools import unknown  # noqa: E402
from faultlab.tools.registry import ToolContext, execute_tool, get_tool  # noqa: E402

pytestmark = pytest.mark.skipif(not (TEP_ROOT / "manifest.csv").exists(),
                                reason="TEP slice not present; run scripts/fetch_tep.py")

GOOD = {"plant_area": "reactor", "likely_cause": "reactor cooling water supply varying",
        "reasoning": "The cooling water valve and reactor temperature both swing more than usual.",
        "readings_cited": ["xmv_10", "xmeas_9"]}


@pytest.fixture(scope="module")
def case():
    # IDV 1 is not a known fault: on run 1 nothing known fits (see results/even_split.md).
    sim = make_simulator("tep")
    monitor, baseline = recorded_monitor(sim)
    return investigate(sim.load_case("idv1", 1), monitor, baseline, mode="scripted", simulator=sim)


def _ask(case, provider):
    ctx = ToolContext(case=case, actor="test", services={"provider": provider})
    out = execute_tool("suggest_unknown_cause", {}, ctx)
    assert out["ok"], out
    return out["data"], ctx


def test_a_valid_reply_is_shown_as_an_untested_hypothesis(case):
    model = MockProvider(replies=["Here you go:\n" + json.dumps(GOOD)])
    data, ctx = _ask(case, model)
    assert data["available"] and data["title"] == "Untested hypothesis for the engineer"
    assert data["hypothesis"] == GOOD
    # The prompt carries the alarm's top five readings and the plant's units.
    prompt = model.calls[0]
    assert len(data["readings"]) == 5
    for r in data["readings"]:
        assert r["key"] in prompt and r["direction"] in ("up", "down") and r["size_sigma"] >= 0
    assert all(u in prompt for u in ("feeds", "reactor", "condenser", "separator", "compressor", "stripper"))
    assert [a.tool for a in ctx.audit_log] == ["suggest_unknown_cause"]


@pytest.mark.parametrize("reply, problem", [
    (dict(GOOD, readings_cited=["xmeas_9", "xmeas_99"]), "do not exist: xmeas_99"),
    ({k: v for k, v in GOOD.items() if k != "reasoning"}, "missing reasoning"),
    (dict(GOOD, readings_cited=[]), "non-empty list"),
    ("I think it is the reactor.", "no JSON object"),
])
def test_an_unusable_reply_is_refused(case, reply, problem):
    text = reply if isinstance(reply, str) else json.dumps(reply)
    data, _ = _ask(case, MockProvider(replies=[text]))
    assert not data["available"] and "hypothesis" not in data
    assert problem in data["reason"]


def test_no_model_means_no_hypothesis(case, monkeypatch):
    data, _ = _ask(case, OfflineProvider())
    assert not data["available"] and data["reason"] == "connect a model for a hypothesis"
    # With nothing configured the tool builds the offline provider itself.
    for var in ("FAULTLAB_LLM", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    out = execute_tool("suggest_unknown_cause", {}, ToolContext(case=case, actor="test"))
    assert out["data"]["reason"] == "connect a model for a hypothesis"


def test_the_hypothesis_never_changes_the_verdict(case):
    before = (copy.deepcopy(case.conclusion), case.belief.ranked(), dict(case.belief.rejected),
              {k: f.rmse_sigma for k, f in case.fits.items()}, case.experiments_run, set(case.hypotheses))
    verdict = no_known_fits(case, 1.22)
    _ask(case, MockProvider(replies=[json.dumps(GOOD)]))
    after = (case.conclusion, case.belief.ranked(), dict(case.belief.rejected),
             {k: f.rmse_sigma for k, f in case.fits.items()}, case.experiments_run, set(case.hypotheses))
    assert after == before and no_known_fits(case, 1.22) == verdict
    tool = get_tool("suggest_unknown_cause")
    assert not tool.mutates and not tool.requires_approval
    assert "xmeas_99" not in unknown.tep_dictionary.VARIABLES
