"""The HTML interface: its server runs a case end to end, and Approve uses the gate."""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app" / "web"))

import server as web  # noqa: E402


@pytest.fixture(scope="module")
def base():
    server = web.serve(0)                       # any free port, 127.0.0.1 only
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _get(url):
    with urllib.request.urlopen(url, timeout=300) as r:
        return json.loads(r.read())


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _run(base, body):
    code, out = _post(f"{base}/api/run", body)
    assert code == 200, out
    job = out["job"]
    for _ in range(600):
        ev = _get(f"{base}/api/events?job={job}&since=0")
        if ev["status"] != "running":
            break
        time.sleep(0.25)
    assert ev["status"] == "done", ev
    return job, ev["events"], _get(f"{base}/api/result?job={job}")


def test_page_is_served(base):
    with urllib.request.urlopen(base + "/", timeout=30) as r:
        assert b"FaultLab" in r.read()


def test_local_case_timeline_and_approval(base):
    job, events, res = _run(base, {"plant": "cstr", "fault": "reactor_fouling", "run": 99})
    kinds = [e["kind"] for e in events]
    assert kinds[0] == "setup" and "alarm" in kinds and "experiment" in kinds and kinds[-1] == "done"
    assert res["conclusion"]["id"] == "reactor_fouling" and not res["recorded"]

    plant_change = [a for a in res["actions"] if a["changes_the_plant"]]
    assert plant_change
    # simulate_fix's prediction travels with each action, to sit beside its button.
    assert all(a["prediction"] is not None for a in res["actions"])
    assert plant_change[0]["prediction"]["available"]
    _, out = _post(f"{base}/api/approve", {"job": job, "action": plant_change[0]["action"]})
    assert out["result"]["ok"]
    assert any("apply_action" in line and "[ok" in line for line in out["state"]["audit"])
    assert "apply_action" not in web.JOBS[job].ctx.approvals     # one approval, one action

    # Only actions recommended for this case can be approved.
    _, out = _post(f"{base}/api/approve", {"job": job, "action": "open every valve"})
    assert not out["result"]["ok"]


def test_tep_case_says_recorded(base):
    _, events, res = _run(base, {"plant": "tep", "fault": "idv6", "run": 1})
    assert res["recorded"] and res["conclusion"]["id"] == "idv6"
    # The evidence window the page shades: one hour, starting 5 samples before the alarm.
    w = res["window"]
    assert w["end"] - w["start"] == pytest.approx(0.95) and w["start"] == pytest.approx(res["alarm"]["onset"] - 0.25, abs=0.01)
    exp = [e for e in events if e["kind"] == "experiment"]
    assert exp and all("no new simulation" in e["detail"] for e in exp)
    # time_to_limit feeds the banner: A feed loss drives the A feed valve to full open.
    limit = [e for e in events if e["kind"] == "limit"]
    assert limit and limit[0]["urgent"]["variable"] == "xmv_3"
    assert res["limits"]["most_urgent"]["variable"] == "xmv_3"
    assert all(a["prediction"]["reason"] == "not available for recorded data" for a in res["actions"])
    health = [e for e in events if e["kind"] == "health"]
    assert health and "stop changing together" in health[0]["detail"]


def test_bad_input_is_refused(base):
    assert _post(f"{base}/api/run", {"plant": "tep", "fault": "idv99"})[0] == 400
    assert _post(f"{base}/api/run", {"plant": "mars"})[0] == 400


def test_page_offers_tep_and_three_demos_without_naming_their_faults(base):
    opts = _get(f"{base}/api/options")
    assert [p["id"] for p in opts["plants"]] == ["tep"]
    assert [d["id"] for d in opts["demos"]] == ["known", "hidden", "lookalike"]
    # The look-alike's hint names IDV 4, which is known; the hidden faults stay unnamed.
    text = json.dumps(opts["demos"]).lower()
    assert "idv7" not in text and "idv11" not in text and "idv 7" not in text and "idv 11" not in text
    assert "header" not in text and "varies" not in text


def test_hidden_demo_keeps_its_fault_until_reveal(base):
    job, events, res = _run(base, {"demo": "hidden"})
    assert res["case"] is None and res["recorded"]
    # Nothing the page received names IDV 7 (it is not a known fault, so even
    # its catalogue label must not appear) until Reveal is clicked.
    seen = json.dumps([events, res]).lower()
    assert "idv7" not in seen and "c header pressure loss" not in seen
    revealed = _get(f"{base}/api/reveal?job={job}")
    assert revealed["fault"] == "C header pressure loss (IDV 7)" and revealed["run"] == 2


def test_lookalike_demo_rejects_idv4_and_says_nothing_known_fits(base, monkeypatch):
    for var in ("FAULTLAB_LLM", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    job, events, res = _run(base, {"demo": "lookalike"})
    assert res["conclusion"]["abstain"]
    assert any(h["id"] == "idv4" and h["ruled_out"] for h in res["hypotheses"])
    assert res["suggestion"]["reason"] == "connect a model for a hypothesis"
    assert _post(f"{base}/api/run", {"demo": "nope"})[0] == 400


# --------------------------------------------------------- agent mode, mock model
from faultlab.knowledge.corpus import Corpus  # noqa: E402
from faultlab.llm.provider import MockProvider  # noqa: E402

XGB = (Path(__file__).resolve().parents[1] / "models" / "xgb_even.json").exists()
try:
    import xgboost  # noqa: F401
except ImportError:
    XGB = False


def _call(tool, reason, **kw):
    return json.dumps({"tool": tool, "input": kw, "reason": reason})


def _propose(fid, label, reason):
    hit = Corpus(plant="tep").search(label, k=1)[0]
    return _call("propose_hypothesis", reason, id=fid, mechanism=label, prediction="as recorded",
                 kind="process", source_id=hit.doc_id, quote=hit.text[:120])


def _unknown_tail(area, preds):
    return [_call("declare_unknown", "Both tested faults are past the cutoff.", reasoning="both far"),
            _call("propose_new_cause", "The readings point here.", plant_area=area, cause="a new cause",
                  reasoning="what moved", predictions=[{"variable": v, "direction": d} for v, d in preds]),
            _call("test_predictions", "Check the predictions against the readings.")]


SCRIPTS = {
    "known": lambda: [
        _call("get_alarm", "Start with the alarm. Then look further."),
        _call("classify", "A first ranking."),
        _propose("idv4", "Reactor cooling water inlet temperature step", "The cooling gauges moved."),
        _call("apply_action", "Try to change the plant.", action="anything"),
        _call("run_experiment", "Test it.", hypothesis_id="idv4"),
        _call("conclude", "Tested and passes.", hypothesis_id="idv4", reasoning="fits the record")],
    "hidden": lambda: [
        _call("get_alarm", "Start with the alarm."),
        _call("classify", "A first ranking."),
        _propose("idv7", "C header pressure loss", "This looks like idv7, a C header pressure loss."),
        _propose("idv6", "A feed loss", "A feed loss is the nearest known fault."),
        _propose("idv8", "A, B, C feed composition varies", "The classifier's pick."),
        _call("run_experiment", "Test it.", hypothesis_id="idv6"),
        _call("run_experiment", "Test it.", hypothesis_id="idv8"),
        *_unknown_tail("feeds", [("xmeas_4", "down"), ("xmv_4", "up"), ("xmeas_16", "down")])],
    "lookalike": lambda: [
        _call("get_alarm", "Start with the alarm."),
        _call("classify", "A first ranking."),
        _propose("idv4", "Reactor cooling water inlet temperature step", "The classifier says IDV 4."),
        _propose("idv10", "C feed temperature varies", "Next nearest."),
        _propose("idv14", "Reactor cooling water valve sticking", "Same loop."),
        _call("run_experiment", "Test it.", hypothesis_id="idv10"),
        _call("run_experiment", "Test it.", hypothesis_id="idv14"),
        *_unknown_tail("reactor", [("xmv_10", "up"), ("xmeas_9", "up"), ("xmeas_21", "down")])],
}
EXPECT = {"known": "known", "hidden": "unknown", "lookalike": "unknown"}


@pytest.mark.parametrize("demo", ["known", "hidden", "lookalike"])
@pytest.mark.parametrize("mode", ["stepwise", "scripted"])
def test_demos_run_in_both_modes(base, monkeypatch, demo, mode):
    monkeypatch.setattr(web, "PROVIDER_FACTORY", lambda: MockProvider(replies=SCRIPTS[demo]()))
    job, events, res = _run(base, {"demo": demo, "mode": mode})
    assert res["mode"] == mode and res["fallback"] is None
    fl = res["faultlab"]
    assert fl["verdict"] == EXPECT[demo]
    if demo == "known":
        assert fl["cause"]["id"] == "idv4" and fl["cause"]["fit"] <= fl["cutoff"]
    else:
        assert fl["engineer"] and fl["moved"] and all(not t["passes"] for t in fl["tested"])
    if demo == "lookalike":
        idv4 = [t for t in fl["tested"] if t["id"] == "idv4"]
        assert idv4 and idv4[0]["ruled_out"] and "physics" in idv4[0]["why"]
    if mode == "stepwise":
        model_steps = [e for e in events if e.get("by") == "model"]
        assert model_steps and all(e["reason"] and e["tool"] for e in model_steps)
        assert any(e.get("by") == "code" and e["tool"] == "run_physics_checks" for e in events)
        if demo != "known":
            nc = fl["new_cause"]
            assert nc and nc["n"] == 3 and len(nc["predictions"]) == 3
            assert nc["weak"] == (nc["held"] < 1.5)
        if demo in ("known", "hidden"):
            refused = [e for e in events if e["kind"] == "refused"]
            assert refused and refused[0]["detail"].startswith("refused: ")
        if demo == "known":
            # The run_experiment step says, in words, how the fit compares with the cutoff.
            exp = [e for e in events if e["kind"] == "experiment"]
            assert exp and "passes the" in exp[0]["title"]
    # A hidden case's fault stays unnamed, even when the model names it.
    if demo != "known":
        fault = web.DEMOS[demo]["fault"]
        seen = json.dumps([events, res]).lower()
        assert f'"{fault}"' not in seen and f"{fault} " not in seen and f"{fault}," not in seen
        assert "c header pressure loss" not in seen
        assert "reactor cooling water inlet temperature varies" not in seen


@pytest.mark.skipif(not XGB, reason="xgboost or models/xgb_even.json missing")
@pytest.mark.parametrize("demo,xgb_right", [("known", True), ("hidden", False)])
def test_panel_shows_both_sides_and_reveal_marks_them(base, monkeypatch, demo, xgb_right):
    monkeypatch.setattr(web, "PROVIDER_FACTORY", lambda: MockProvider(replies=SCRIPTS[demo]()))
    job, _, res = _run(base, {"demo": demo, "mode": "stepwise"})
    assert res["classifier"]["fault"] and 0 < res["classifier"]["probability"] <= 1
    assert res["faultlab"]["verdict"] == EXPECT[demo]
    r = _get(f"{base}/api/reveal?job={job}")
    assert r["faultlab_correct"] is True and r["classifier_correct"] is xgb_right
    assert r["known"] is (demo == "known")


def test_page_has_the_mode_switch_and_both_panels(base):
    with urllib.request.urlopen(base + "/classic", timeout=30) as r:
        page = r.read().decode("utf-8")
    for text in ("Agent (LLM)", "Scripted", "Classifier (XGBoost)", "Hypothesis tested against the readings",
                 "Engineer: start here", 'id="vs"', "k-refused", "✗ wrong", "✓ right"):
        assert text in page, text


def test_the_animated_page_reads_everything_from_the_server(base):
    with urllib.request.urlopen(base + "/", timeout=30) as r:
        page = r.read().decode("utf-8")
    for text in ("/api/preview", "/api/run", "/api/events", "/api/result", "/api/reveal", "/api/approve",
                 "Show model reply", "Classifier (XGBoost)", 'href="/classic"'):
        assert text in page, text
    # No scripted case data: no fault rows, invented sensor values or a fixed cutoff in the page.
    for text in ("const ROWS", "const SENS", "const DOCS", "makeSeries", "THR =", "idv7", "idv11"):
        assert text not in page, text


def test_preview_is_the_recorded_run_and_names_no_hidden_fault(base):
    pre = _get(f"{base}/api/preview?demo=hidden")
    assert pre["alarm"]["fired"] and 8.0 <= pre["alarm"]["hours"] < 12.0
    assert len(pre["hours"]) == len(pre["series"][0]["z"]) and len(pre["columns"]) == 52
    assert len(pre["top"]) == 5 and all(r["key"] in pre["columns"] for r in pre["top"])
    text = json.dumps(pre).lower()
    assert "idv7" not in text and "idv 7" not in text and "header pressure" not in text
    with pytest.raises(urllib.error.HTTPError):
        _get(f"{base}/api/preview?demo=nope")


def test_options_default_to_scripted_without_a_model(base):
    opts = _get(f"{base}/api/options")
    assert opts["modes"]["default"] == "scripted" and not opts["modes"]["agent_available"]
    assert "scripted" in opts["modes"]["note"].lower()
    assert _post(f"{base}/api/run", {"demo": "known", "mode": "magic"})[0] == 400


def test_a_model_that_fails_mid_case_is_finished_by_the_scripted_investigator(base, monkeypatch):
    monkeypatch.setattr(web, "PROVIDER_FACTORY", lambda: MockProvider(replies=SCRIPTS["known"]()[:3]))
    _, events, res = _run(base, {"demo": "known", "mode": "stepwise"})
    assert res["fallback"] and "model error" in res["fallback"]
    assert res["fallback_title"] == "Model unavailable, finished by the scripted investigator"
    assert [e for e in events if e["kind"] == "fallback"]
    assert res["faultlab"]["verdict"] == "known" and res["conclusion"]["id"] == "idv4"


def test_agent_mode_streams_each_model_call(base, monkeypatch):
    monkeypatch.setattr(web, "PROVIDER_FACTORY", lambda: MockProvider(replies=SCRIPTS["known"]()))
    _, events, res = _run(base, {"demo": "known", "mode": "stepwise"})
    assert any(e.get("badge") == "Live: mock" for e in events)
    thinking = [e for e in events if e["kind"] == "thinking"]
    steps = [e for e in events if e.get("by") == "model"]
    assert thinking and len(thinking) >= len(steps)
    for e in steps:
        assert e["of"] == 14 and 1 <= e["call"] <= 14 and e["latency_s"] is not None
        assert e["origin"] == "live" and json.loads(e["raw"])["tool"] == e["tool"]
    assert [e["call"] for e in steps] == list(range(1, len(steps) + 1))
    assert res["model_source"] == "live: mock" and res["badge"] == "Live: mock"


def test_a_failed_live_call_is_replayed_and_marked(base, monkeypatch, tmp_path):
    from faultlab.llm.provider import CachingProvider, OfflineProvider, ReplayOnFailureProvider

    monkeypatch.setattr(web, "PROVIDER_FACTORY",
                        lambda: CachingProvider(MockProvider(replies=SCRIPTS["known"]()), tmp_path))
    _run(base, {"demo": "known", "mode": "stepwise"})
    monkeypatch.setattr(web, "PROVIDER_FACTORY", lambda: ReplayOnFailureProvider(OfflineProvider(), tmp_path))
    _, events, res = _run(base, {"demo": "known", "mode": "stepwise"})
    steps = [e for e in events if e.get("by") == "model"]
    assert steps and all(e["origin"] == "cache" and e["live_error"] == "offline" for e in steps)
    assert res["fallback"] is None and res["model_source"] == "replayed from cache"


def test_each_demo_replays_its_own_recordings(base, monkeypatch, tmp_path):
    """Every case's first prompt is the same; recordings must not answer another case's call."""
    from faultlab.llm.provider import CachingProvider, OfflineProvider, ReplayOnFailureProvider

    for demo in ("known", "hidden"):
        monkeypatch.setattr(web, "PROVIDER_FACTORY",
                            lambda d=demo: CachingProvider(MockProvider(replies=SCRIPTS[d]()), tmp_path))
        _run(base, {"demo": demo, "mode": "stepwise"})
    monkeypatch.setattr(web, "PROVIDER_FACTORY", lambda: ReplayOnFailureProvider(OfflineProvider(), tmp_path))
    for demo in ("known", "hidden"):
        _, events, res = _run(base, {"demo": demo, "mode": "stepwise"})
        steps = [e for e in events if e.get("by") == "model"]
        assert steps and all(e["origin"] == "cache" for e in steps), demo
        assert res["fallback"] is None, demo


def test_the_web_provider_is_live_with_a_time_limit(monkeypatch):
    from faultlab.llm.provider import ReplayOnFailureProvider

    monkeypatch.delenv("FAULTLAB_LLM_CACHE", raising=False)
    monkeypatch.setenv("FAULTLAB_NO_DOTENV", "1")
    monkeypatch.setenv("FAULTLAB_LLM", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    p = web.web_provider()
    assert isinstance(p, ReplayOnFailureProvider) and p.timeout == 20 and p.model == "test-model"
    assert p.folder == web.DEMO_CACHE


def _plan_replies(demo):
    five = json.dumps({"hypotheses": [{"id": h, "rank": i + 1, "reason": f"the gauges point to {h}",
                                       "source_id": "x", "quote": "y"}
                                      for i, h in enumerate(["idv4", "idv14", "idv10", "idv2", "idv6"])]})
    new_cause = json.dumps({"plant_area": "feeds", "cause": "a feed header pressure loss",
                            "reasoning": "feed flows moved together",
                            "predictions": [{"variable": "xmeas_1", "direction": "down"},
                                            {"variable": "xmeas_4", "direction": "varies"},
                                            {"variable": "xmeas_9", "direction": "up"}]})
    report = json.dumps({"report": "As the tools report."})
    return [five, report] if demo == "known" else [five, new_cause, report]


@pytest.mark.parametrize("demo", ["known", "hidden"])
def test_agent_mode_streams_the_plan_and_the_page_still_loads(base, monkeypatch, demo):
    monkeypatch.setattr(web, "PROVIDER_FACTORY", lambda: MockProvider(replies=_plan_replies(demo)))
    _, events, res = _run(base, {"demo": demo, "mode": "agent"})
    assert res["fallback"] is None and res["mode"] == "agent"
    model = [e for e in events if e.get("by") == "model"]
    assert model and all(e["of"] == 3 and e["tool"].startswith("plan:") for e in model)
    rank = next(e for e in events if e.get("tool") == "plan:rank")
    assert len(rank["info"]["ranked"]) == 5 and len(rank["info"]["will_test"]) == 3
    assert len(res["plan"]) == 5 and sum(h["status"] == "tested" for h in res["plan"]) == 3
    assert res["model_report"]
    assert res["faultlab"]["verdict"] == EXPECT[demo]
    if demo == "hidden":
        assert res["faultlab"]["new_cause"]["n"] == 3
        seen = json.dumps([events, res]).lower()
        assert "idv7" not in seen and "header pressure loss" in seen     # the model's words, not a fault name
    opts = _get(f"{base}/api/options")
    assert [o["id"] for o in opts["modes"]["options"]] == ["agent", "stepwise", "scripted"]
    for path in ("/", "/classic"):
        with urllib.request.urlopen(base + path, timeout=30) as r:
            assert r.status == 200
