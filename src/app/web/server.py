"""FaultLab in the browser: a plain HTML page over a standard-library server.

    python app/web/server.py     # then open http://127.0.0.1:8600

It lives in app/web/ rather than app/ because app/operator.py (the Streamlit
screen) would shadow Python's own `operator` module for any script started
from app/.

No dependencies beyond FaultLab's own. It listens on 0.0.0.0 so a host such as
Railway can reach it, on the port in $PORT when that is set (else 8600). The page
asks for a case and a mode, Agent (a language model picks each tool, from .env)
or Scripted (no model); the server runs the investigation in a background thread,
and every tool call becomes a timeline event the page replays step by step. With
FAULTLAB_LLM_CACHE set, recorded model replies replay offline. A model that fails
mid-case hands over to the scripted investigator, and the page says so.

The server only reads the `Investigation` and calls tools through
`execute_tool`. Approve grants exactly one `apply_action`, makes the call through
the registry and revokes the grant, and only for an action that was actually
recommended for that case. The registry's gate stays the only path to the plant.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from faultlab.knowledge.corpus import Corpus  # noqa: E402
from faultlab.llm.provider import (  # noqa: E402
    CachingProvider, ReplayOnFailureProvider, case_cache, case_name, make_provider, model_label,
)
from faultlab.orchestrator import MAX_TOOL_CALLS, PLAN_CALLS, investigate  # noqa: E402
from faultlab.plant import catalog, model, tep_dictionary  # noqa: E402
from faultlab.plant.backends import LocalPlantSimulator, make_simulator  # noqa: E402
from faultlab.plant.dictionary import lookup  # noqa: E402
from faultlab.science.abstain import CSTR_ABSTAIN_SIGMA, cutoff, no_known_fits, recorded_cutoff  # noqa: E402
from faultlab.science.design import separation  # noqa: E402
from faultlab.science.detect import PCAMonitor, recorded_monitor  # noqa: E402
from faultlab.tools.registry import ToolContext, execute_tool  # noqa: E402

PAGE = Path(__file__).resolve().parent / "index.html"          # the animated investigation
CLASSIC = Path(__file__).resolve().parent / "classic.html"     # the detailed screen
SLIDES = Path(__file__).resolve().parents[3] / "docs" / "slides.html"   # the pitch deck, shown in the Slides tab
VIDEO = Path(__file__).resolve().parent / "media" / "pitch.mp4"         # the pitch video, shown first
# Inside the site's Slides tab the deck is for watching: the presenter's notes and
# edit button stay in the standalone file.
SLIDES_EMBED_CSS = b"<style>.notes,.edit-toggle,.edit-hotzone{display:none!important}</style></head>"
PLANT_NAMES = {"cstr": "Local simulator (small reactor unit)", "tep": "Tennessee Eastman (recorded data)"}
# What the page offers. The CSTR stays runnable through the API (and its tests),
# but the page shows only the recorded plant.
PAGE_PLANTS = ("tep",)

# Three fixed TEP testing runs for showing the system to someone, chosen by
# scripts/check_demos.py (results/demo_check.md says why). The page gets the id and a
# label that does not name the fault; the fault stays here until Reveal.
DEMOS = {
    "known": {"fault": "idv4", "run": 1, "label": "A fault the agent knows",
              "expect": "names the cause"},
    "hidden": {"fault": "idv7", "run": 2, "label": "A fault it has never seen",
               "expect": "nothing known fits + tested hypothesis"},
    "lookalike": {"fault": "idv11", "run": 6, "label": "A new fault that looks like a known one",
                  "expect": "rejects IDV 4, nothing known fits"},
}


DEMO_CACHE = ROOT / "demo_cache"
LIVE_TIMEOUT_S = 20.0


def web_provider():
    """Agent mode's model: live, each call limited to LIVE_TIMEOUT_S.

    A call that fails or times out is answered from demo_cache/ if that exact
    prompt was recorded, and the step is marked as replayed; otherwise the loop
    hands over to the scripted investigator. With FAULTLAB_LLM_CACHE set the
    recordings are replayed on purpose (no model needed), as before.
    """
    provider = make_provider()
    if isinstance(provider, CachingProvider) or provider.name == "offline":
        return provider
    return ReplayOnFailureProvider(provider, DEMO_CACHE, timeout=LIVE_TIMEOUT_S)


# Where the agent's model comes from; the tests swap in a scripted fake.
PROVIDER_FACTORY = web_provider
FALLBACK_TITLE = "Model unavailable, finished by the scripted investigator"


def model_status() -> dict:
    """Whether Agent mode can run: a configured model, or recorded replies to replay."""
    provider = PROVIDER_FACTORY()
    inner = getattr(provider, "inner", provider)
    live = getattr(inner, "name", "offline") != "offline"
    cached = isinstance(provider, CachingProvider) and provider.folder.is_dir() \
        and any(provider.folder.rglob("*.json"))
    if live:
        note = "Live model. Code runs and judges every step."
    elif cached:
        note = "No model connected: recorded replies replay."
    else:
        note = "No model configured: scripted only."
    return {"agent_available": live or cached, "default": "agent" if live or cached else "scripted",
            "note": note,
            "options": [{"id": "agent", "label": "Agent: plan, then test the top 3", "model": True},
                        {"id": "stepwise", "label": "Step-by-step agent", "model": True},
                        {"id": "scripted", "label": "Scripted (no model)", "model": False}]}


# --------------------------------------------------------------------------- #
# Shared, built once per plant: normal operation, the library, the threshold.
# --------------------------------------------------------------------------- #
class Resources:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._plants: dict[str, tuple] = {}
        self._thresholds: dict[str, float] = {}
        self._corpora: dict[str, Corpus] = {}

    def plant(self, plant: str):
        with self._lock:
            if plant not in self._plants:
                if plant == "tep":
                    sim = make_simulator("tep")
                    monitor, baseline = recorded_monitor(sim)
                else:
                    sim, runs = None, model.normal_runs(30, hours=24.0)
                    monitor = PCAMonitor().fit(runs)
                    baseline = pd.concat([r.iloc[60:] for r in runs], ignore_index=True)
                self._plants[plant] = (sim, monitor, baseline)
            return self._plants[plant]

    def threshold(self, plant: str) -> float:
        if plant != "tep":
            return CSTR_ABSTAIN_SIGMA
        sim, monitor, baseline = self.plant(plant)
        with self._lock:
            if plant not in self._thresholds:
                # Known faults only: the hidden ones must not set the bar they are judged by.
                # The same cached cutoff `conclude` and `declare_unknown` enforce.
                self._thresholds[plant] = recorded_cutoff(sim, monitor, baseline)
            return self._thresholds[plant]

    def has_threshold(self, plant: str) -> bool:
        return plant != "tep" or plant in self._thresholds

    def warm_up(self) -> None:
        """Build everything in the background so the first case is quick."""
        def work():
            for plant in ("cstr", "tep"):
                try:
                    self.plant(plant)
                    self.threshold(plant)
                except Exception:  # noqa: BLE001 - a case will report it properly
                    pass
        threading.Thread(target=work, daemon=True).start()

    def corpus(self, plant: str) -> Corpus:
        with self._lock:
            if plant not in self._corpora:
                self._corpora[plant] = Corpus(plant=plant)
            return self._corpora[plant]


RES = Resources()
JOBS: dict[str, "Job"] = {}
JOBS_LOCK = threading.Lock()


def label(plant: str, mid: str) -> str:
    m = catalog.mechanism(plant, mid)
    return m["label"] if m else mid


def name(key: str) -> str:
    v = lookup(key)
    return v.label if v else key


def unit(key: str) -> str:
    v = lookup(key)
    return v.unit if v else ""


def _round(xs, nd=4) -> list:
    return [None if pd.isna(x) else round(float(x), nd) for x in xs]


def _limit_title(u: dict) -> str:
    if u["kind"] == "manipulated":
        end = "fully open" if u["limit_side"] == "high" else "fully closed"
        if u["minutes_to_limit"] == 0:
            return f"{name(u['variable'])} is {end}: its control loop has no room left"
        return f"{name(u['variable'])} will be {end} in about {u['minutes_to_limit']:.0f} min"
    limit = u["high_limit"] if u["limit_side"] == "high" else u["low_limit"]
    where = f"its {u['limit_side']} limit ({limit:g} {u['unit']})"
    if u["minutes_to_limit"] == 0:
        return f"{name(u['variable'])} is already beyond {where}"
    return f"{name(u['variable'])} reaches {where} in about {u['minutes_to_limit']:.0f} min"


# --------------------------------------------------------------------------- #
# One investigation
# --------------------------------------------------------------------------- #
class Job:
    def __init__(self, plant: str, fault: str, run: int, hidden: bool, mode: str = "scripted"):
        self.id = uuid.uuid4().hex[:10]
        self.plant, self.fault, self.run, self.hidden = plant, fault, run, hidden
        self.mode = mode                     # agent (plan-then-test) | stepwise | scripted
        self.events: list[dict] = []
        self.status = "running"          # running | done | error
        self.error = ""
        self.case = None
        self.ctx: ToolContext | None = None
        self.actions: list[dict] = []
        self.applied: list[str] = []
        self.limits: dict | None = None
        self.fixes: dict[str, dict] = {}     # action -> simulate_fix result
        self.suggestion: dict | None = None  # suggest_unknown_cause, only when nothing known fits
        self.classifier: dict | None = None  # xgboost on the same evidence window, if available
        self.model = ""
        self.badge = ""
        self._steps_seen = 0
        self._fallback_shown = False
        self.lock = threading.Lock()
        self._hidden_ids, self._hidden_labels = self._unknown_names()

    def _unknown_names(self) -> tuple[set[str], list[str]]:
        """Faults outside the agent's catalogue. A model has read about TEP and may
        name them; on a hidden case that would give the answer away before Reveal."""
        if not (self.hidden and self.plant == "tep"):
            return set(), []
        known = set(tep_dictionary.known_faults())
        ids = {d for d in tep_dictionary.DISTURBANCES if d not in known}
        return ids, [tep_dictionary.DISTURBANCES[d].label for d in ids]

    def scrub(self, obj):
        if not self._hidden_ids:
            return obj
        if isinstance(obj, str):
            def sub(m):
                return "an uncatalogued fault" if f"idv{int(m.group(1))}" in self._hidden_ids else m.group(0)
            out = re.sub(r"\b(?:idv|IDV|Idv|fault|Fault|FAULT)[\s_]?0*(\d{1,2})\b", sub, obj)
            for lab in self._hidden_labels:
                out = re.sub(re.escape(lab), "an uncatalogued fault", out, flags=re.I)
            return out
        if isinstance(obj, list):
            return [self.scrub(x) for x in obj]
        if isinstance(obj, dict):
            return {k: self.scrub(v) for k, v in obj.items()}
        return obj

    def emit(self, kind: str, title: str, detail: str = "", **data) -> None:
        with self.lock:
            self.events.append(self.scrub({"i": len(self.events), "kind": kind, "title": title,
                                           "detail": detail, **data}))

    # ------------------------------------------------------------------ run
    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            self.emit("setup", "Learning what normal operation looks like",
                      "Fitting the alarm on normal runs of this plant (cached after the first case).")
            sim, monitor, baseline = RES.plant(self.plant)
            if self.plant == "tep":
                observed = sim.load_case(self.fault, self.run)
                simulator = sim
            else:
                observed = model.simulate(self.fault, seed=self.run, hours=24.0, onset_hours=8.0)
                simulator = LocalPlantSimulator(hours=24.0, onset_hours=8.0)

            provider = case_cache(PROVIDER_FACTORY(), case_name(self.plant, self.fault, self.run)) \
                if self.mode in ("agent", "stepwise") else None
            self.model = model_label(provider) if provider else ""
            if provider is not None:
                cached = isinstance(provider, CachingProvider)
                self.badge = (f"Replaying recorded replies ({self.model})" if cached
                              else f"Live: {self.model}")
                self.emit("setup", "Agent mode: a language model chooses each step",
                          ("Replies replay from recordings (FAULTLAB_LLM_CACHE is set). " if cached else
                           "Every step is a live call to the model. ")
                          + "Code runs every tool and makes every numerical call; refused steps are shown.",
                          badge=self.badge)
            first = {"done": False}

            def on_step(tool: str, result: dict, case) -> None:
                if not first["done"]:
                    first["done"] = True
                    self._alarm_event(case)
                self._fallback_event(case)
                self._tool_event(tool, result, case)

            def on_think(call: int, of: int) -> None:
                self.emit("thinking", f"The model is choosing tool call {call} of {of}", "",
                          call=call, of=of)

            case = investigate(observed, monitor, baseline, mode=self.mode, provider=provider,
                               simulator=simulator, corpus=RES.corpus(self.plant), on_step=on_step,
                               on_think=on_think)
            self._fallback_event(case)
            self.case = case
            self.ctx = ToolContext(case=case, actor="operator:web", audit_log=list(case.audit_log))
            if case.conclusion or case.unknown:
                out = execute_tool("recommend_actions", {}, self.ctx)
                self.actions = out["data"]["actions"] if out.get("ok") else []
                self.emit("actions", f"Recommended {len(self.actions)} action(s)",
                          "Actions that change the plant wait for an operator's approval." if case.conclusion
                          else "No known mechanism fits: inspection and escalation only; nothing changes the plant.")
            if self.plant == "tep":
                out = execute_tool("classify", {}, self.ctx)
                data = out.get("data") or {}
                self.classifier = data if out.get("ok") and data.get("available") else None
            if not RES.has_threshold(self.plant):
                self.emit("setup", "Calibrating how closely a true cause usually matches",
                          "Done once, on recorded training runs only, so the page can say when no "
                          "known cause fits. About 20 seconds.")
            self.threshold = RES.threshold(self.plant)
            tested_new_cause = bool(case.new_cause and case.new_cause.get("test"))
            if (case.unknown or no_known_fits(case, self.threshold)) and not tested_new_cause:
                # After the verdict, and outside it: the guess cannot change what was concluded.
                out = execute_tool("suggest_unknown_cause", {}, self.ctx)
                self.suggestion = out["data"] if out.get("ok") else None
                s = self.suggestion or {}
                if s.get("available"):
                    h = s["hypothesis"]
                    self.emit("guess", "Untested hypothesis for the engineer",
                              f"{h['plant_area']}: {h['likely_cause']}. Not tested; the verdict stands.")
                else:
                    self.emit("guess", "No hypothesis for the engineer",
                              (s.get("reason") or "the tool failed") + ".")
            self._finish("done", "Investigation complete")
        except Exception as exc:  # the page must hear about it, not hang
            self.error = f"{exc}"
            self._finish("error", "The investigation failed", traceback.format_exc(limit=3))

    def _finish(self, status: str, title: str, detail: str = "") -> None:
        # The last event and the final status change together: a poll that saw
        # the status without the event would stop polling and never show it.
        with self.lock:
            self.events.append({"i": len(self.events), "kind": status, "title": title, "detail": detail})
            self.status = status

    def _fallback_event(self, case) -> None:
        if case.fallback and not self._fallback_shown:
            self._fallback_shown = True
            self.emit("fallback", FALLBACK_TITLE, f"Why: {case.fallback}. The case continues from where "
                      "the model left it; the result below is complete.")

    def _alarm_event(self, case) -> None:
        a = case.alarm
        if a and a.fired:
            tops = ", ".join(f"{name(k)} ({v:.0%})" for k, v in a.top_variables(3))
            self.emit("alarm", f"Alarm at {a.onset_hours:.1f} h",
                      f"The readings left normal operation. Largest contributions: {tops}.")
        else:
            self.emit("alarm", "No alarm fired",
                      f"The readings stayed inside normal operation; investigating from {case.onset_hours:.1f} h anyway.")

    def _model_step(self, tool: str, case) -> dict | None:
        """The model's step, when this call was the model's choice and not the loop's own."""
        steps = case.agent_steps
        if len(steps) > self._steps_seen and steps[-1]["tool"] == tool:
            self._steps_seen = len(steps)
            st = steps[-1]
            return st if st.get("by", "model") == "model" else None
        return None

    def _who(self, tool: str, case) -> dict:
        """Who made this call, and for a model call: its reason, number, latency, tokens and raw reply."""
        st = self._model_step(tool, case)
        if st is None:
            return {"tool": tool, "by": "code", "reason": None}
        first = re.split(r"(?<=[.!?])\s", st["reason"].strip(), maxsplit=1)[0][:260]
        of = MAX_TOOL_CALLS if self.mode == "stepwise" else PLAN_CALLS
        return {"tool": tool, "by": "model", "reason": first, "call": st["call"], "of": of,
                "latency_s": st.get("latency_s"), "tokens": st.get("tokens"),
                "origin": st.get("origin", "live"), "live_error": st.get("live_error"),
                "raw": st.get("raw", "")}

    def _info(self, tool: str, ok: bool, data: dict, case) -> dict | None:
        """The numbers a stage of the animated page draws, straight from the tool's result."""
        if not ok:
            return None
        if tool == "plan:generate":
            return {"hypotheses": [{"id": h["id"], "label": label(self.plant, h["id"]), "rank": h["model_rank"],
                                    "added": h["added"], "reason": h["reason"]} for h in data.get("hypotheses", [])],
                    "dropped": data.get("dropped", [])}
        if tool == "plan:rank":
            return {"weights": data.get("weights"), "will_test": data.get("will_test", []),
                    "ranked": [{"id": h["id"], "label": label(self.plant, h["id"]), "order": h["order"],
                                "model_rank": h["model_rank"], "added": h["added"], "reason": h["reason"],
                                "components": h["components"], "score": h["score"], "status": h["status"],
                                "ruled_out": h["ruled_out"], "quote_source": h.get("quote_source")}
                               for h in data.get("ranked", [])]}
        if tool == "plan:new_cause":
            return {"area": data.get("plant_area"), "cause": data.get("cause"),
                    "predictions": [{"key": q.get("variable"), "name": name(q.get("variable", "")),
                                     "direction": q.get("direction")} for q in data.get("predictions") or []
                                    if isinstance(q, dict)]}
        if tool == "plan:report":
            return {"report": data.get("report", "")}
        if tool == "run_physics_checks":
            return {"checks": [{"name": c["name"].replace("_", " "), "status": c["status"],
                                "message": c["message"]} for c in data.get("checks", [])]}
        if tool == "search_literature":
            return {"query": data.get("query", ""),
                    "passages": [{"title": p.get("title", ""), "text": p.get("text", "")[:220]}
                                 for p in data.get("passages", [])[:5]]}
        if tool == "classify" and data.get("available"):
            return {"ranking": data["ranking"][:3]}
        if tool == "propose_hypothesis" and data.get("accepted"):
            h = case.hypotheses[data["id"]]
            doc = case.corpus.get(h.citations[0].source_id) if h.citations else None
            return {"id": h.id, "label": label(self.plant, h.id), "prior": round(h.prior, 3),
                    "source": doc.title if doc else ""}
        if tool == "screen_hypotheses":
            return {"ruled_out": [{"id": r["id"], "label": label(self.plant, r["id"]),
                                   "reason": r["reason"].split(": ", 1)[-1]} for r in data.get("ruled_out", [])]}
        if tool == "run_experiment":
            cut = cutoff(case)
            return {"id": data["hypothesis_id"], "label": label(self.plant, data["hypothesis_id"]),
                    "distance": data["distance_sigma"], "cutoff": round(cut, 2),
                    "passes": data["distance_sigma"] <= cut,
                    "runs_compared": data.get("recorded_runs_compared"),
                    "best_run": data.get("best_matching_recorded_run"),
                    "worst": [{"key": w["variable"], "name": name(w["variable"]), "off": w["off_by_sigma"]}
                              for w in data.get("worst_variables", [])[:3]]}
        if tool == "declare_unknown":
            return {"tested": data.get("tested", {}), "nearest": data.get("nearest"),
                    "cutoff": data.get("cutoff_sigma")}
        if tool == "conclude":
            return {"id": data["hypothesis_id"], "label": label(self.plant, data["hypothesis_id"]),
                    "distance": data.get("distance_sigma")}
        if tool == "propose_new_cause":
            return {"area": data.get("plant_area"), "cause": data.get("cause"),
                    "predictions": [{"key": q["variable"], "name": name(q["variable"]), "direction": q["direction"]}
                                    for q in data.get("predictions", [])]}
        if tool == "test_predictions":
            return {"rows": [{"key": r["variable"], "name": name(r["variable"]), "direction": r["direction"],
                              "held": r["held"], "mean": r["window_mean_sigma"],
                              "spread": r.get("window_spread_ratio")} for r in data.get("predictions", [])],
                    "rule": data.get("rule", "")}
        return None

    def _tool_event(self, tool: str, result: dict, case) -> None:
        who = self._who(tool, case)
        who["info"] = self._info(tool, bool(result.get("ok")), result.get("data") or {}, case)
        ok = result.get("ok", False)
        data = result.get("data") or {}
        belief = [{"id": h, "label": label(self.plant, h), "p": round(p, 4)}
                  for h, p in case.belief.ranked()[:6]]
        if not ok:
            self.emit("refused", f"{tool}: refused",
                      "refused: " + result.get("error", {}).get("message", ""), **who)
            return
        if tool == "run_physics_checks":
            checks = data.get("checks", [])
            n_fail = sum(c["status"] == "inconsistent" for c in checks)
            n_pass = sum(c["status"] == "consistent" for c in checks)
            self.emit("physics", f"Ran {len(checks)} physics check(s): {n_pass} pass, {n_fail} fail",
                      " ".join(c["message"] for c in checks if c["status"] != "inconclusive")[:600], **who)
        elif tool == "get_alarm":
            if data.get("fired"):
                moved = "; ".join(f"{r['name']} {r['direction']} {abs(r['size_sigma']):.1f} sigma"
                                  for r in data.get("top_readings", [])[:3])
                self.emit("read", f"Read the alarm: fired at {data['alarm_hours']:.2f} h",
                          f"Moved most: {moved}.", **who)
            else:
                self.emit("read", "Read the alarm: none fired", data.get("message", ""), **who)
        elif tool == "classify":
            if data.get("available"):
                top = data["ranking"][0]
                self.emit("read", f"Classifier's first guess: {top['label']} ({top['probability']:.0%})",
                          "A suggestion of what to test first, not a conclusion.", **who)
            else:
                self.emit("read", "No classifier ranking", f"{data.get('reason', '')}.", **who)
        elif tool == "search_literature":
            titles = sorted({p.get("title", p.get("source_id", "")) for p in data.get("passages", [])})
            self.emit("read", f"Searched the reading list: {len(data.get('passages', []))} passage(s)",
                      ("From: " + "; ".join(titles))[:400] if titles else "Nothing matched.", **who)
        elif tool == "time_to_limit":
            self.limits = data
            u = data.get("most_urgent")
            if u:
                self.emit("limit", _limit_title(u), data.get("method", ""), urgent=u,
                          at=data.get("at_hours"), **who)
            else:
                self.emit("limit", "No blamed reading is heading for an operating limit",
                          data.get("method", ""), urgent=None, at=data.get("at_hours"), **who)
        elif tool == "check_sensor_health":
            flags, stops = data.get("flags", []), data.get("record_stops")
            bits = [f"{name(f['variable'])}: {f['problem']}" for f in flags]
            if stops:
                bits.insert(0, f"{stops['readings']} readings stop changing together at {stops['from_hours']:.1f} h: "
                               "the plant or its recording stopped, not the sensors")
            title = (f"Checked {data.get('sensors_checked', 0)} sensors: "
                     + ("all behave like working instruments" if not bits else f"{len(bits)} finding(s)"))
            self.emit("health", title, "; ".join(bits)[:700] + (" " if bits else "") + data.get("note", ""),
                      **who)
        elif tool == "simulate_fix":
            self.fixes[data["action"]] = data
            if data.get("available"):
                self.emit("whatif", f"Tried on the simulator: {data['action']}",
                          f"{data['summary']} Prediction only; nothing was sent to the plant.", **who)
            else:
                self.emit("whatif", f"No prediction for: {data['action']}",
                          f"{data['reason'].capitalize()}.", **who)
        elif tool == "list_mechanisms":
            self.emit("read", f"Looked up the {len(data.get('mechanisms', []))} causes this plant can have",
                      data.get("note", ""), **who)
        elif tool == "propose_hypothesis":
            if data.get("accepted"):
                h = case.hypotheses[data["id"]]
                doc = case.corpus.get(h.citations[0].source_id)
                self.emit("propose", f"Proposed: {label(self.plant, h.id)}",
                          f"Cites {doc.title if doc else h.citations[0].source_id}. "
                          f"Literature support for these readings: {h.prior:.2f}.", **who)
            else:
                self.emit("propose", f"Not added: {data.get('id', '')}", f"{data.get('reason', '')}.", **who)
        elif tool == "screen_hypotheses":
            out = data.get("ruled_out", [])
            detail = "; ".join(f"{label(self.plant, r['id'])}: {r['reason'].split(': ', 1)[-1]}" for r in out)
            self.emit("screen", f"Physics ruled out {len(out)} cause(s)" if out else "Physics ruled nothing out",
                      detail[:700], belief=belief, **who)
        elif tool == "run_experiment":
            hid = data["hypothesis_id"]
            cut = cutoff(case)
            d = data["distance_sigma"]
            verdict = f"passes the {cut:.2f} cutoff" if d <= cut else f"fails the {cut:.2f} cutoff"
            if "best_matching_recorded_run" in data:
                how = (f"Compared what happened with {data['recorded_runs_compared']} recorded runs of this "
                       f"fault (no new simulation). Closest: recorded run {data['best_matching_recorded_run']}.")
            else:
                how = (f"Simulated the plant with this fault at several strengths; best at "
                       f"{data.get('best_fitting_strength', 1.0)}x.")
            self.emit("experiment", f"Experiment {data['experiments_run']}: {label(self.plant, hid)}: "
                      f"{d:.2f} sigma, {verdict}", how, belief=belief, hypothesis=hid, distance=d, **who)
        elif tool == "design_discriminating_experiment":
            self.emit("design", "Looked for the experiment that separates the leaders",
                      data.get("summary", data.get("reason", "")), **who)
        elif tool == "conclude":
            self.emit("conclude", f"Concluded: {label(self.plant, data['hypothesis_id'])}",
                      f"Confidence {data['confidence']} ({data['probability']:.0%}).", belief=belief, **who)
        elif tool == "declare_unknown":
            near = data.get("nearest")
            dist = (data.get("tested") or {}).get(near)
            self.emit("unknown", "No known mechanism fits",
                      f"{len(data.get('tested', {}))} known fault(s) tested; the nearest, {label(self.plant, near)}, "
                      f"is {dist:.2f} sigma away, past the {data.get('cutoff_sigma', 0):.2f} cutoff.", **who)
        elif tool == "propose_new_cause":
            self.emit("propose", f"Proposed a new cause in the {data.get('plant_area')}: {data.get('cause')}",
                      f"{len(data.get('predictions', []))} predictions on record, to be checked against the "
                      "readings.", **who)
        elif tool == "test_predictions":
            rows = data.get("predictions", [])
            held = sum(r["held"] for r in rows)
            weak = " Weak: under half held." if rows and held / len(rows) < 0.5 else ""
            self.emit("experiment", f"Tested the new cause: {held} of {len(rows)} predictions held",
                      "; ".join(f"{name(r['variable'])} {r['direction']}: {'held' if r['held'] else 'failed'} "
                                + (f"(spread {r.get('window_spread_ratio', 0):.1f}x normal)" if r["direction"] == "varies"
                                   else f"({r['window_mean_sigma']:+.1f} sigma)") for r in rows) + "." + weak, **who)
        elif tool == "plan:generate":
            hs = data.get("hypotheses", [])
            by_model = [label(self.plant, h["id"]) for h in hs if h["added"] == "model"]
            added = [label(self.plant, h["id"]) for h in hs if h["added"] == "code"]
            dropped = data.get("dropped", [])
            self.emit("plan", f"The model proposed {len(by_model)} hypothes{'is' if len(by_model) == 1 else 'es'}",
                      "; ".join(by_model) + "." + (f" Added by code to make five: {'; '.join(added)}." if added else "")
                      + (f" Dropped (not a known fault, or a repeat): {', '.join(map(str, dropped))}." if dropped else ""),
                      **who)
        elif tool == "plan:rank":
            w = data.get("weights") or {}
            self.emit("plan", "Code ranked the five; testing " + ", ".join(
                          label(self.plant, h) for h in data.get("will_test", [])),
                      "Score = " + " + ".join(f"{v:.2f} x {k}" for k, v in w.items())
                      + ". Ruled out by physics: never tested.", **who)
        elif tool == "plan:new_cause":
            self.emit("plan", f"The model proposed a new cause in the {data.get('plant_area')}: {data.get('cause')}",
                      f"{len(data.get('predictions') or [])} predictions, to be tested by code.", **who)
        elif tool == "plan:report":
            self.emit("plan", "The model wrote the report from the tool results",
                      data.get("report", "")[:1200], **who)
        elif tool == "recommend_actions":
            self.emit("actions", f"Looked up {len(data.get('actions', []))} recommended action(s)",
                      data.get("note", ""), **who)
        else:
            self.emit("read", f"{tool}: done", "", **who)

    # -------------------------------------------------------------- payload
    def _window(self) -> dict | None:
        """The evidence window every method judged, for shading on the trend charts."""
        from faultlab.science.evidence import evidence

        a = self.case.alarm
        if not (a and a.fired):
            return None
        ev = evidence(self.case.observed, a.onset_index, norm=self.case.monitor.norm)
        return {"start": round(ev["start_hours"], 3), "end": round(ev["end_hours"], 3),
                "truncated": ev["truncated"]}

    def result(self) -> dict:
        case, plant = self.case, self.plant
        onset = case.onset_hours
        a = case.alarm
        tops = a.top_variables(6) if a and a.fired else []
        trend_keys = [k for k, _ in tops] or list(case.observed.columns[:4])
        obs = case.observed
        recorded = bool(getattr(case.simulator, "recorded", False))
        threshold = self.threshold
        corpus = case.corpus

        hyps = []
        for h in case.hypotheses.values():
            doc = corpus.get(h.citations[0].source_id) if h.citations else None
            fit = case.fits.get(h.id)
            hyps.append({
                "id": h.id, "label": label(plant, h.id), "prior": round(h.prior, 3),
                "source": doc.title if doc else "", "url": doc.url if doc else "",
                "ruled_out": case.belief.rejected.get(h.id, "").split(": ", 1)[-1] or None,
                "probability": round(case.belief.probabilities.get(h.id, 0.0), 4),
                "distance": round(fit.rmse_sigma, 3) if fit else None,
                "good_match": bool(fit and fit.rmse_sigma <= threshold),
            })
        hyps.sort(key=lambda x: (-x["probability"], -x["prior"]))

        leaders = [h for h, _ in case.belief.ranked() if h in case.simulations][:3]
        evidence = {"keys": [], "series": []}
        if leaders:
            if len(leaders) >= 2:
                sa, sb = (case.simulations[h].loc[case.simulations[h].index >= onset] for h in leaders[:2])
                keys = list(separation(sa, sb, case.sigma).index[:3])
            else:
                keys = trend_keys[:3]

            def shifted(df, k):
                pre = df.loc[(df.index >= onset - 2.0) & (df.index < onset), k].mean()
                seg = df.loc[(df.index >= onset - 2.0) & (df.index <= onset + 8.0), k]
                return {"t": _round(seg.index, 3), "y": _round(seg - pre)}

            evidence["keys"] = [{"key": k, "name": name(k), "unit": unit(k)} for k in keys]
            evidence["series"] = [{"label": "What happened", "kind": "observed",
                                   "data": {k: shifted(obs, k) for k in keys}}]
            for h in leaders:
                evidence["series"].append({
                    "label": f"{label(plant, h)} ({'recorded run' if recorded else 'simulation'})",
                    "kind": "candidate", "data": {k: shifted(case.simulations[h], k) for k in keys}})

        c = case.conclusion
        conclusion = None
        u = case.unknown
        if u and not c:
            # The verdict "no known mechanism fits", shown against the nearest tested fault.
            near = u["nearest"]
            conclusion = {
                "id": near, "label": label(plant, near), "probability": 0.0, "confidence": "none",
                "experiments": case.experiments_run, "reasoning": u.get("reasoning", ""),
                "abstain": True, "distance": u["tested"][near], "threshold": round(u["cutoff_sigma"], 2),
                "citations": [],
            }
        if c:
            fit = case.fits.get(c["hypothesis_id"])
            conclusion = {
                "id": c["hypothesis_id"], "label": label(plant, c["hypothesis_id"]),
                "probability": c["probability"], "confidence": c["confidence"],
                "experiments": c["experiments_run"], "reasoning": c["reasoning"],
                "abstain": bool(fit and fit.rmse_sigma > threshold),
                "distance": round(fit.rmse_sigma, 3) if fit else None, "threshold": round(threshold, 2),
                "citations": [{"title": (corpus.get(x["source_id"]).title if corpus.get(x["source_id"]) else x["source_id"]),
                               "url": (corpus.get(x["source_id"]).url if corpus.get(x["source_id"]) else ""),
                               "quote": x["quote"]} for x in c["citations"]],
            }

        return self.scrub({
            "plant": plant, "plant_name": PLANT_NAMES[plant], "recorded": recorded,
            "mode": self.mode, "model": self.model, "badge": self.badge,
            "model_source": case.model_source if self.mode in ("agent", "stepwise") else "scripted (no model)",
            "fallback": case.fallback,
            "fallback_title": FALLBACK_TITLE if case.fallback else None,
            "plan": [{k: h.get(k) for k in ("id", "order", "model_rank", "added", "reason", "components",
                                             "weights", "score", "status", "ruled_out", "fit", "passes",
                                             "quote_source", "second_round")}
                     | {"label": label(plant, h["id"])} for h in case.plan],
            "model_report": case.model_report,
            "classifier": self._classifier_panel(), "faultlab": self._faultlab_panel(threshold),
            "case": None if self.hidden else {"fault": label(plant, self.fault), "run": self.run},
            "window": self._window(),
            "alarm": {"fired": bool(a and a.fired), "onset": round(onset, 2),
                      "top": [{"key": k, "name": name(k), "unit": unit(k),
                               "area": lookup(k).unit_of_plant if lookup(k) else "", "share": round(v, 4)}
                              for k, v in tops]},
            "trends": [{"key": k, "name": name(k), "unit": unit(k),
                        "t": _round(obs.index, 3), "y": _round(obs[k])} for k in trend_keys[:6]],
            "checks": [{"name": ch.name.replace("_", " "), "status": ch.status, "message": ch.message}
                       for ch in case.checks],
            "hypotheses": hyps,
            "evidence": evidence,
            "suggestion": self.suggestion,
            "conclusion": conclusion,
            "actions": [{**x, "approved": x["action"] in self.applied,
                         "prediction": self.fixes.get(x["action"])} for x in self.actions],
            "audit": [r.line() for r in self.ctx.audit_log],
            "limits": self.limits,
        })

    # ------------------------------------------------- side-by-side verdicts
    def _classifier_panel(self) -> dict | None:
        """XGBoost on the same evidence window. Absent when xgboost or its model is."""
        c = self.classifier
        if not c:
            return None
        top = c["ranking"][0]
        return {"fault": top["fault"], "label": top["label"], "probability": top["probability"],
                "ranking": c["ranking"][:3],
                "note": "Trained on the known faults only, so it always names one of them."}

    def _faultlab_panel(self, threshold: float) -> dict:
        case, plant = self.case, self.plant
        a = case.alarm
        moved = []
        for k, _ in (a.top_variables(5) if a and a.fired else []):
            s = float(a.deviations.get(k, 0.0)) if len(a.deviations) else 0.0
            moved.append({"key": k, "name": name(k), "unit": unit(k),
                          "direction": "up" if s >= 0 else "down", "sigma": round(abs(s), 1)})
        tested = []
        for hid in sorted(set(case.fits) | set(case.belief.rejected),
                          key=lambda h: (h not in case.fits, case.fits[h].rmse_sigma if h in case.fits else 0)):
            fit = case.fits.get(hid)
            ruled = case.belief.rejected.get(hid)
            if ruled:
                check, _, msg = ruled.partition(": ")
                why = f"Ruled out by the physics check {check.replace('_', ' ')}: {msg}"
            elif fit and fit.rmse_sigma > threshold:
                why = f"Its best recorded match is {fit.rmse_sigma:.2f} sigma away, past the {threshold:.2f} cutoff."
            else:
                why = f"Matches within the {threshold:.2f} cutoff."
            tested.append({"id": hid, "label": label(plant, hid),
                           "fit": round(fit.rmse_sigma, 2) if fit else None,
                           "passes": bool(fit and fit.rmse_sigma <= threshold and not ruled),
                           "ruled_out": bool(ruled), "why": why})
        out = {"verdict": "unknown" if case.unknown and not case.conclusion else
                          ("known" if case.conclusion else "none"),
               "cutoff": round(threshold, 2), "moved": moved, "tested": tested,
               "new_cause": None, "engineer": None}
        if case.conclusion:
            hid = case.conclusion["hypothesis_id"]
            out["cause"] = {"id": hid, "label": label(plant, hid),
                            "fit": round(case.fits[hid].rmse_sigma, 2) if hid in case.fits else None}
        nc = case.new_cause
        if nc and nc.get("test"):
            rows = nc["test"]["predictions"]
            held = sum(r["held"] for r in rows)
            out["new_cause"] = {
                "area": nc["plant_area"], "cause": nc["cause"], "reasoning": nc.get("reasoning", ""),
                "predictions": [{"variable": r["variable"], "name": name(r["variable"]),
                                 "direction": r["direction"], "held": r["held"],
                                 "sigma": r["window_mean_sigma"],
                                 "spread": r.get("window_spread_ratio")} for r in rows],
                "held": held, "n": len(rows), "weak": held / len(rows) < 0.5,
                "rule": nc["test"]["rule"]}
        if out["verdict"] == "unknown" and moved:
            out["engineer"] = self._start_here(moved[0], out["new_cause"])
        return out

    def _start_here(self, top: dict, new_cause: dict | None) -> str:
        """One check for the engineer, from the reading that moved most and, if its
        predictions mostly held, the area the proposed cause points to."""
        v = lookup(top["key"])
        area = new_cause["area"] if new_cause and not new_cause["weak"] else (v.unit_of_plant if v else "plant")
        check = (f"Start in the {area}: field-check {top['name']}, which moved {top['direction']} "
                 f"{top['sigma']:.1f} sigma at the alarm, and the equipment that drives it.")
        if new_cause and new_cause["weak"]:
            check += " The proposed cause is weak, so start from the readings, not from it."
        return check

    def reveal(self) -> dict:
        idv = f" (IDV {self.fault[3:]})" if self.plant == "tep" else ""
        out = {"fault": label(self.plant, self.fault) + idv, "run": self.run}
        if self.case is None:
            return out
        known = self.fault in getattr(self.case.simulator, "known", (self.fault,)) if self.plant == "tep" else True
        c = self.case.conclusion
        out["known"] = bool(known)
        out["faultlab_correct"] = (bool(c and c["hypothesis_id"] == self.fault) if known
                                   else bool(self.case.unknown and not c))
        if self.classifier:
            out["classifier_correct"] = self.classifier["ranking"][0]["fault"] == self.fault
        return out

    def approve(self, action: str) -> dict:
        with self.lock:
            allowed = {x["action"] for x in self.actions if x["changes_the_plant"]}
            if action not in allowed:
                return {"ok": False, "error": {"message": "That action was not recommended for this case."}}
            # One approval, one action: grant, call through the registry, revoke.
            self.ctx.grant("apply_action")
            try:
                out = execute_tool("apply_action", {"action": action}, self.ctx)
            finally:
                self.ctx.revoke("apply_action")
            if out.get("ok"):
                self.applied.append(action)
            return out


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
def case_faults(plant: str) -> list[dict]:
    """What a case may be drawn from. On TEP that is any testing run outside the
    excluded faults, known or not: the agent's catalogue is what is limited."""
    if plant == "tep":
        return [{"id": d.id, "label": d.label} for d in tep_dictionary.DISTURBANCES.values()
                if d.id not in tep_dictionary.EXCLUDED]
    return [{"id": m["id"], "label": m["label"]} for m in catalog.mechanisms(plant)]


def options() -> dict:
    tep_runs = make_simulator("tep").runs("idv1", "test") if (ROOT / "data" / "tep").exists() else []
    plants = [
        {"id": "cstr", "name": PLANT_NAMES["cstr"], "runs": None, "faults": case_faults("cstr")},
        {"id": "tep", "name": PLANT_NAMES["tep"], "runs": tep_runs, "faults": case_faults("tep")},
    ]
    return {"plants": [p for p in plants if p["id"] in PAGE_PLANTS],
            "demos": [{"id": k, "label": d["label"], "expect": d["expect"]} for k, d in DEMOS.items()],
            "modes": model_status()}


def preview(demo_id: str) -> dict:
    """What the plant's instruments and the alarm show for a demo case, before any investigation.

    The readings of the run, standardised by normal operation, and the dynamic
    PCA monitor's alarm: when it fired and which readings it blamed. The same
    monitor the investigation uses, so its alarm is the one the agent starts
    from. Never the fault, the file or the onset the case was recorded with.
    """
    demo = DEMOS.get(demo_id)
    if demo is None:
        raise ValueError("unknown demo")
    sim, monitor, _ = RES.plant("tep")
    observed = sim.load_case(demo["fault"], demo["run"])
    alarm = monitor.detect(observed)
    norm = monitor.norm
    mean = pd.Series(norm["mean"], index=norm["columns"])
    std = pd.Series(norm["std"], index=norm["columns"]).replace(0, 1.0)
    z = (observed[norm["columns"]] - mean) / std
    tops = alarm.top_variables(5) if alarm.fired else []
    at = alarm.onset_index if alarm.fired else None
    return {
        "hours": _round(observed.index, 3),
        "columns": list(norm["columns"]),
        "alarm": {"fired": alarm.fired, "hours": round(alarm.onset_hours, 3) if alarm.fired else None,
                  "step": at, "t2_limit": round(alarm.t2_limit, 3), "spe_limit": round(alarm.spe_limit, 3)},
        "series": [{"key": k, "name": name(k), "unit": unit(k), "z": _round(z[k], 3)} for k, _ in tops[:2]],
        "top": [{"key": k, "name": name(k), "unit": unit(k),
                 "area": lookup(k).unit_of_plant if lookup(k) else "", "share": round(float(v), 4),
                 "sigma": round(float(alarm.deviations.get(k, 0.0)), 2),
                 "normal": round(float(mean[k]), 3),
                 "now": round(float(observed[k].iloc[at]), 3) if at is not None else None}
                for k, v in tops],
    }


def new_job(body: dict) -> Job:
    mode = body.get("mode") or model_status()["default"]
    if mode not in ("agent", "stepwise", "scripted"):
        raise ValueError("mode is agent or scripted")
    if body.get("demo") is not None:
        demo = DEMOS.get(body["demo"])
        if demo is None:
            raise ValueError("unknown demo")
        return _start(Job("tep", demo["fault"], demo["run"], hidden=True, mode=mode))
    plant = body.get("plant")
    if plant not in PLANT_NAMES:
        raise ValueError("unknown plant")
    faults = [f["id"] for f in case_faults(plant)]
    hidden = bool(body.get("hidden"))
    if hidden:
        rng = random.Random()
        fault = rng.choice(faults)
        run = rng.randint(1, 10) if plant == "tep" else rng.randint(0, 9999)
    else:
        fault = body.get("fault")
        if fault not in faults:
            raise ValueError("unknown fault")
        run = int(body.get("run", 1 if plant == "tep" else 99))
        if plant == "tep" and not 1 <= run <= 10:
            raise ValueError("TEP runs are 1-10")
    return _start(Job(plant, fault, run, hidden, mode=mode))


def _start(job: Job) -> Job:
    with JOBS_LOCK:
        JOBS[job.id] = job
    job.start()
    return job


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # keep the terminal readable
        pass

    def _send(self, code: int, payload, ctype: str = "application/json") -> None:
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, ctype: str) -> None:
        """A file with byte ranges: browsers seek in a video by asking for a range."""
        if not path.is_file():
            return self._send(404, {"error": "not found"})
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range", "")
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:                                   # "bytes=-N": the last N bytes
                start = max(0, size - int(m.group(2)))
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass                                # the viewer seeked away or closed the tab

    def _job(self, qs) -> Job | None:
        return JOBS.get((qs.get("job") or [""])[0])

    def do_GET(self) -> None:
        url = urlparse(self.path)
        qs = parse_qs(url.query)
        if url.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if url.path in ("/slides", "/slides.html"):
            if not SLIDES.is_file():
                return self._send(404, {"error": "not found"})
            return self._send(200, SLIDES.read_bytes().replace(b"</head>", SLIDES_EMBED_CSS, 1),
                              "text/html; charset=utf-8")
        if url.path == "/media/pitch.mp4":
            return self._send_file(VIDEO, "video/mp4")
        if url.path in ("/classic", "/classic.html"):
            return self._send(200, CLASSIC.read_bytes(), "text/html; charset=utf-8")
        if url.path == "/api/preview":
            try:
                return self._send(200, preview((qs.get("demo") or [""])[0]))
            except ValueError as exc:
                return self._send(400, {"error": str(exc)})
        if url.path == "/api/options":
            return self._send(200, options())
        job = self._job(qs)
        if url.path == "/api/events":
            if not job:
                return self._send(404, {"error": "no such job"})
            since = int((qs.get("since") or ["0"])[0])
            with job.lock:
                events, status = job.events[since:], job.status
            return self._send(200, {"status": status, "events": events, "error": job.error})
        if url.path == "/api/result":
            if not job or job.status != "done":
                return self._send(409, {"error": "not finished"})
            return self._send(200, job.result())
        if url.path == "/api/reveal":
            if not job:
                return self._send(404, {"error": "no such job"})
            return self._send(200, job.reveal())
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        url = urlparse(self.path)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "invalid JSON"})
        if url.path == "/api/run":
            try:
                job = new_job(body)
            except (ValueError, TypeError) as exc:
                return self._send(400, {"error": str(exc)})
            return self._send(200, {"job": job.id})
        if url.path == "/api/approve":
            job = JOBS.get(body.get("job", ""))
            if not job or job.status != "done":
                return self._send(404, {"error": "no finished job"})
            out = job.approve(str(body.get("action", "")))
            return self._send(200, {"result": out, "state": job.result()})
        self._send(404, {"error": "not found"})


def serve(port: int = 8600, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    # 0.0.0.0 so a deployment host (Railway) can route to it; it also answers on 127.0.0.1.
    return ThreadingHTTPServer((host, port), Handler)


def main() -> int:
    ap = argparse.ArgumentParser(description="FaultLab in the browser.")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8600)),
                    help="default: $PORT if set (Railway sets it), else 8600")
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()
    server = serve(args.port, args.host)
    RES.warm_up()
    print(f"FaultLab is running at http://127.0.0.1:{args.port}   (Ctrl+C to stop)")
    print("Preparing both plants in the background (about half a minute)...")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
