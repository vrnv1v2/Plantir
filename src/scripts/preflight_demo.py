"""Pre-flight check for the live web demo: the three demo cases, live, twice each.

    python src/scripts/preflight_demo.py            # run and print the table
    python src/scripts/preflight_demo.py --record   # ... then re-record demo_cache/ from the best runs
    python src/scripts/preflight_demo.py --mode stepwise   # the tool-by-tool agent instead

Agent mode is plan-then-test: the model proposes five known faults, code ranks
them and tests the top three, code decides; the model may propose a new cause
and writes the report (at most three model calls).

Each case runs through the same model path as the web page's Agent mode
(`app/web/server.py:web_provider`): every call live, limited to 20 s, a failed
call replayed from demo_cache/ only if that exact prompt was recorded, else the
scripted investigator finishes. Per run it prints the verdict, whether it is
right, tool calls, refusals, hand-overs, replayed steps, the proposed plant
area, predictions held and the total time. The table is also written to
results/preflight.md.

With --record, the best run of each case (rules below, fixed in advance) has
its live replies written to demo_cache/ after the stale recordings are removed,
its trace written to results/demo_<idv>_run<N>.txt, and is then replayed
offline from the new recordings to check it reproduces. A wrong live verdict is
reported as wrong; nothing here changes a threshold, a check or a case.

Best run: right verdict, no hand-over, no replayed step; then, for a hidden
fault, the expected plant area and the larger share of predictions held; then
the fewest refusals; then the fewer tool calls.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "app" / "web"))

from faultlab.knowledge.corpus import Corpus  # noqa: E402
from faultlab.llm.provider import (  # noqa: E402
    CachingProvider, LLMReply, OfflineProvider, _cache_key, case_cache, case_name, model_label,
)
from faultlab.orchestrator import investigate  # noqa: E402
from faultlab.plant.backends import make_simulator  # noqa: E402
from faultlab.science.abstain import recorded_cutoff  # noqa: E402
from faultlab.science.detect import recorded_monitor  # noqa: E402
from faultlab.tools.registry import ToolContext, execute_tool  # noqa: E402

import server as web  # noqa: E402
from check_demos import write_trace  # noqa: E402

RESULTS = SRC / "results"
EXPECTED_AREA = {"idv7": "feeds", "idv11": "reactor"}


@dataclass
class Recorder:
    """Wraps the web provider and keeps every live reply, keyed as the cache keys it."""

    inner: object
    live: dict[str, dict] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def model(self) -> str:
        return model_label(self.inner)

    def complete(self, prompt: str, *, system: str = "", max_tokens: int = 1200,
                 temperature: float = 0.2) -> LLMReply:
        reply = self.inner.complete(prompt, system=system, max_tokens=max_tokens, temperature=temperature)
        if reply.origin == "live" and not reply.error and reply.text.strip():
            self.live[_cache_key(system, prompt, max_tokens, temperature)] = {
                "text": reply.text, "tokens": reply.tokens, "provider": self.inner.name}
        return reply


def run_case(demo: dict, sim, monitor, baseline, cut: float, provider, mode: str = "agent") -> tuple[dict, object]:
    start = time.perf_counter()
    case = investigate(sim.load_case(demo["fault"], demo["run"]), monitor, baseline, mode=mode,
                       provider=provider, simulator=sim, corpus=Corpus(plant="tep"))
    seconds = time.perf_counter() - start
    known = demo["fault"] in sim.known
    right = (bool(case.conclusion) and case.conclusion["hypothesis_id"] == demo["fault"]) if known \
        else bool(case.unknown and not case.conclusion)
    verdict = case.conclusion["hypothesis_id"] if case.conclusion else \
        "no known mechanism fits" if case.unknown else "none"
    model_steps = [s for s in case.agent_steps if s.get("by", "model") == "model"]
    nc = case.new_cause or {}
    preds = (nc.get("test") or {}).get("predictions") or []
    xgb = execute_tool("classify", {}, ToolContext(case=case, actor="preflight"))
    top = (xgb.get("data") or {}).get("ranking", [{}])[0] if xgb.get("ok") and xgb["data"].get("available") else {}
    row = {"fault": demo["fault"], "run": demo["run"], "verdict": verdict, "ok": right,
           "calls": len(case.agent_steps), "model_calls": len(model_steps),
           "refused": sum(not s["ok"] for s in model_steps), "fallback": case.fallback,
           "replayed": sum(s.get("origin") == "cache" for s in model_steps),
           "area": nc.get("plant_area"), "cause": nc.get("cause"),
           "held": sum(p["held"] for p in preds), "n_pred": len(preds),
           "tokens": case.tokens, "seconds": round(seconds, 1),
           "slowest_call_s": max((s.get("latency_s") or 0 for s in model_steps), default=0),
           "source": case.model_source, "recommend": any(s["tool"] == "recommend_actions" and s["ok"]
                                                         for s in case.agent_steps)
           or any(r.tool == "recommend_actions" and r.outcome == "ok" for r in case.audit_log),
           "xgb": f"{top.get('fault')} ({top.get('probability', 0):.2f})" if top else "n/a",
           "tested": len(case.fits), "ruled_out": ", ".join(case.belief.rejected) or "none",
           "quote_fallbacks": sum(h.get("quote_source") == "retrieved" for h in case.plan if h["added"] == "model"),
           "proposed_by_model": sum(h["added"] == "model" for h in case.plan)}
    return row, case


def best(rows: list[dict]) -> dict | None:
    ok = [r for r in rows if r["ok"] and not r["fallback"] and not r["replayed"]]
    if not ok:
        return None
    return sorted(ok, key=lambda r: (
        r["area"] != EXPECTED_AREA.get(r["fault"], r["area"]),
        -(r["held"] / r["n_pred"]) if r["n_pred"] else 0,
        r["refused"], r["calls"]))[0]


def table(rows: list[dict]) -> list[str]:
    out = ["| case | try | verdict | right | model calls | tested | ruled out by physics | quote fallbacks | "
           "refused | handed over | replayed steps | plant area | predictions held | recommend_actions | "
           "xgboost | slowest call | total time |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        held = f"{r['held']} of {r['n_pred']}" if r["n_pred"] else "n/a"
        out.append(f"| {r['fault'].upper()} run {r['run']} | {r['try']} | {r['verdict']} | "
                   f"{'yes' if r['ok'] else '**NO**'} | {r['model_calls']} | {r['tested']} | {r['ruled_out']} | "
                   f"{r['quote_fallbacks']} of {r['proposed_by_model']} | {r['refused']} | "
                   f"{'yes: ' + r['fallback'] if r['fallback'] else 'no'} | {r['replayed']} | "
                   f"{r['area'] or 'n/a'} | {held} | {'yes' if r['recommend'] else 'no'} | {r['xgb']} | "
                   f"{r['slowest_call_s']:.1f} s | {r['seconds']:.0f} s |")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tries", type=int, default=2)
    ap.add_argument("--record", action="store_true", help="re-record demo_cache/ from the best run of each case")
    ap.add_argument("--mode", choices=["agent", "stepwise"], default="agent",
                    help="agent: plan-then-test (the web page's Agent mode); stepwise: tool by tool")
    args = ap.parse_args()
    os.environ.pop("FAULTLAB_LLM_CACHE", None)          # live: the cache is the safety net only

    first = web.web_provider()
    if getattr(first, "inner", first).name == "offline":
        print("No model is configured (.env): a live pre-flight needs one. Nothing was run.")
        return 1
    model = model_label(first)
    sim = make_simulator("tep")
    monitor, baseline = recorded_monitor(sim)
    cut = recorded_cutoff(sim, monitor, baseline)
    print(f"Model: {model}   per-call limit: {web.LIVE_TIMEOUT_S:g} s   abstain cutoff: {cut:.2f} sigma", flush=True)

    rows, kept = [], {}
    for role, demo in web.DEMOS.items():
        for t in range(1, args.tries + 1):
            rec = Recorder(case_cache(web.web_provider(), case_name("tep", demo["fault"], demo["run"])))
            row, case = run_case(demo, sim, monitor, baseline, cut, rec, mode=args.mode)
            row.update(role=role, **{"try": t})
            rows.append(row)
            kept[(demo["fault"], t)] = (rec.live, case, row)
            print(f"{demo['fault']} run {demo['run']} try {t}: {row['verdict']}  right={row['ok']}  "
                  f"model calls={row['model_calls']}  tested={row['tested']}  refused={row['refused']}  handed_over={bool(row['fallback'])}  "
                  f"replayed={row['replayed']}  {row['seconds']:.0f} s", flush=True)

    lines = [f"# Live demo pre-flight ({'plan-then-test agent' if args.mode == 'agent' else 'step-by-step agent'})", "",
             f"Model: {model}, called live; each call limited to {web.LIVE_TIMEOUT_S:g} s. Abstain cutoff "
             f"{cut:.2f} sigma. Generated by `python src/scripts/preflight_demo.py`; nothing here changes "
             "a threshold, a check or a case.", "", *table(rows), ""]

    if args.record:
        cache = web.DEMO_CACHE
        chosen = {}
        for role, demo in web.DEMOS.items():
            pick = best([r for r in rows if r["fault"] == demo["fault"]])
            chosen[demo["fault"]] = pick
        if not all(chosen.values()):
            missing = [f for f, p in chosen.items() if p is None]
            lines += [f"Not re-recorded: no clean live run (right, no hand-over, no replay) for "
                      f"{', '.join(m.upper() for m in missing)}. demo_cache/ left as it was.", ""]
        else:
            # Every recording made before this run was keyed on the old prompts, which the
            # model never sees again: all of it is stale for these cases. Start clean.
            if cache.exists():
                shutil.rmtree(cache)
            cache.mkdir(parents=True)
            for fault, pick in chosen.items():
                live, case, row = kept[(fault, pick["try"])]
                folder = cache / case_name("tep", fault, pick["run"])
                folder.mkdir(parents=True, exist_ok=True)
                for key, stored in live.items():
                    (folder / f"{key}.json").write_text(json.dumps(stored), encoding="utf-8")
                write_trace(case, row, cut)
            lines += ["## Re-recorded", "", "| case | from try | replies recorded | offline replay |",
                      "|---|---|---|---|"]
            for role, demo in web.DEMOS.items():
                pick = chosen[demo["fault"]]
                replayer = case_cache(CachingProvider(OfflineProvider(), cache),
                                      case_name("tep", demo["fault"], demo["run"]))
                again, _ = run_case(demo, sim, monitor, baseline, cut, replayer, mode=args.mode)
                same = again["verdict"] == pick["verdict"] and not again["fallback"] and \
                    again["replayed"] == again["model_calls"]
                lines.append(f"| {demo['fault'].upper()} run {demo['run']} | {pick['try']} | "
                             f"{len(kept[(demo['fault'], pick['try'])][0])} | "
                             f"{'reproduces: ' + again['verdict'] if same else 'DOES NOT reproduce: ' + again['verdict'] + (' (' + again['fallback'] + ')' if again['fallback'] else '')} |")
            lines.append("")
    out = RESULTS / ("preflight.md" if args.mode == "agent" else "preflight_stepwise.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"-> {out.relative_to(SRC.parent).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
