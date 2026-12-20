"""Pick the three demo runs from evidence, not by hand.

    python scripts/check_demos.py               # scripted on runs 1-10, then the agent on candidates
    python scripts/check_demos.py --no-agent    # scripted only (offline)

For testing runs 1-10 of IDV 4 (known), IDV 7 (hidden) and IDV 11 (hidden, looks
like IDV 4) it runs the scripted investigator and records what a presenter needs
to know. Candidates are runs where the scripted verdict is right and, for the
hidden faults, xgboost names a known fault (so the contrast is there to show).
The first two candidates of each fault then go through the agent loop with
FAULTLAB_LLM_CACHE=demo_cache, so every model reply is recorded and the page can
replay the case offline. The choice follows fixed rules, written at the top of
results/demo_check.md; nothing here changes a threshold or a check.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from faultlab.plant.backends import make_simulator  # noqa: E402
from faultlab.plant.dictionary import describe  # noqa: E402
from faultlab.science.abstain import recorded_cutoff  # noqa: E402
from faultlab.science.detect import recorded_monitor  # noqa: E402
from faultlab.orchestrator import investigate  # noqa: E402
from faultlab.tools.registry import ToolContext, execute_tool  # noqa: E402

FAULTS = {"idv4": "known", "idv7": "hidden", "idv11": "lookalike"}
EXPECTED_AREA = {"idv7": "feeds", "idv11": "reactor"}
CACHE = ROOT / "demo_cache"
OUT = ROOT / "results" / "demo_check.md"


def verdict(case) -> str:
    if case.conclusion:
        return case.conclusion["hypothesis_id"]
    return "no known mechanism fits" if case.unknown else "none"


def correct(fault: str, case, known) -> bool:
    if fault in known:
        return bool(case.conclusion and case.conclusion["hypothesis_id"] == fault)
    return bool(case.unknown and not case.conclusion)


def xgb(case) -> dict:
    out = execute_tool("classify", {}, ToolContext(case=case, actor="check_demos"))
    data = out.get("data") or {}
    if not (out.get("ok") and data.get("available")):
        return {"fault": None, "p": None, "note": data.get("reason", "unavailable")}
    top = data["ranking"][0]
    return {"fault": top["fault"], "p": top["probability"]}


def scripted_row(fault: str, run: int, sim, monitor, baseline, cut: float) -> dict:
    case = investigate(sim.load_case(fault, run), monitor, baseline, mode="scripted", simulator=sim)
    a = case.alarm
    tops = []
    for k, _ in (a.top_variables(3) if a and a.fired else []):
        s = float(a.deviations.get(k, 0.0))
        tops.append(f"{describe(k)} {'up' if s >= 0 else 'down'} {abs(s):.1f}σ")
    best = min(case.fits, key=lambda h: case.fits[h].rmse_sigma) if case.fits else None
    ruled = {h: r.split(":", 1)[0] for h, r in case.belief.rejected.items()}
    x = xgb(case)
    ok = correct(fault, case, sim.known)
    candidate = ok and (fault in sim.known or bool(x["fault"]))
    return {"fault": fault, "run": run, "alarm": a.onset_hours if a and a.fired else None, "tops": tops,
            "verdict": verdict(case), "ok": ok, "best": best,
            "fit": case.fits[best].rmse_sigma if best else None, "cutoff": cut,
            "ruled": ruled, "xgb": x, "candidate": candidate}


def agent_run(fault: str, run: int, sim, monitor, baseline, provider, cut: float) -> dict:
    case = investigate(sim.load_case(fault, run), monitor, baseline, mode="agent",
                       provider=provider, simulator=sim)
    steps = case.agent_steps
    nc = case.new_cause or {}
    test = nc.get("test") or {}
    preds = test.get("predictions") or []
    row = {"fault": fault, "run": run, "verdict": verdict(case), "ok": correct(fault, case, sim.known),
           "calls": len(steps), "refused": sum(not s["ok"] for s in steps), "fallback": case.fallback,
           "area": nc.get("plant_area"), "cause": nc.get("cause"),
           "held": sum(p["held"] for p in preds), "n_pred": len(preds), "tokens": case.tokens,
           "source": case.model_source}
    write_trace(case, row, cut)
    return row


def write_trace(case, row: dict, cut: float) -> None:
    lines = [f"FaultLab agent trace: {row['fault'].upper()} testing run {row['run']}",
             f"verdict: {row['verdict']}   correct: {row['ok']}   tool calls: {row['calls']}   "
             f"refused: {row['refused']}   fell back to scripted: {'yes, ' + row['fallback'] if row['fallback'] else 'no'}",
             f"abstain cutoff: {cut:.2f} sigma   model tokens: {row['tokens']}",
             f"model: {row['source']}", ""]
    checks = [f"  {c.name}: {c.status}" for c in case.checks]
    lines += ["Physics checks (run by code before the model's first turn):", *checks, ""]
    for s in case.agent_steps:
        lines.append(f"[{s['call']:>2}] {s['tool']}{'' if s['ok'] else '  [REFUSED]'}"
                     f"{'  [by the system]' if s.get('by') == 'code' else ''}")
        lines.append("     reason: " + " ".join(str(s['reason'] or '').split()))
        lines.append(f"     result: {s['result']}")
        lines.append("")
    if case.plan:
        lines.append("Hypotheses, ranked by code (" + " + ".join(
            f"{v:.2f} {k}" for k, v in case.plan[0]["weights"].items()) + "):")
        for h in case.plan:
            fit = f", fit {h['fit']:.2f}σ ({'passes' if h.get('passes') else 'fails'})" if "fit" in h else ""
            lines.append(f"  {h['order']}. {h['id']} score {h['score']:.3f} [{h['status']}{fit}] "
                         + ("added by code" if h["added"] == "code" else f"model rank {h['model_rank']}")
                         + (f", quote: {h['quote_source']}" if h.get("quote_source") else ""))
        lines.append("")
    if case.model_report:
        lines += ["Report (written by the model from the tool results):",
                  "  " + " ".join(case.model_report.split()), ""]
    if case.belief.rejected:
        lines.append("Ruled out by physics: " + "; ".join(f"{h} ({r.split(':', 1)[0]})"
                                                       for h, r in case.belief.rejected.items()))
    if case.fits:
        lines.append("Fits: " + ", ".join(f"{h} {f.rmse_sigma:.2f}σ ({'passes' if f.rmse_sigma <= cut else 'fails'})"
                                          for h, f in sorted(case.fits.items(), key=lambda t: t[1].rmse_sigma)))
    if case.new_cause:
        nc = case.new_cause
        lines.append(f"Proposed new cause [{nc['plant_area']}]: {nc['cause']}")
        for p in (nc.get("test") or {}).get("predictions", []):
            lines.append(f"  {p['variable']} {p['direction']}: {'held' if p['held'] else 'failed'} "
                         + (f"(window spread {p.get('window_spread_ratio', 0):.2f}x normal)"
                            if p["direction"] == "varies" else f"(window mean {p['window_mean_sigma']:+.2f}σ)"))
    path = ROOT / "results" / f"demo_{row['fault']}_run{row['run']}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def choose(fault: str, agent_rows: list[dict]) -> tuple[dict | None, str]:
    """The brief's rules, in order: right in both modes, no fallback, the expected
    plant area and most predictions held (hidden faults), fewest refusals."""
    ok = [r for r in agent_rows if r["ok"] and not r["fallback"]]
    if fault in EXPECTED_AREA:
        area_ok = [r for r in ok if r["area"] == EXPECTED_AREA[fault]]
        if area_ok:
            ok = area_ok
        ok.sort(key=lambda r: (-(r["held"] / r["n_pred"] if r["n_pred"] else 0), r["refused"], r["run"]))
    else:
        ok.sort(key=lambda r: (r["refused"], r["calls"], r["run"]))
    if not ok:
        return None, "no candidate was right in agent mode without a fallback"
    r = ok[0]
    why = f"right in scripted and agent mode, no fallback, {r['refused']} refused call(s), {r['calls']} tool calls"
    if fault in EXPECTED_AREA:
        why += (f"; plant area '{r['area']}' (expected '{EXPECTED_AREA[fault]}'), "
                f"{r['held']} of {r['n_pred']} predictions held")
    return r, why


def table(rows: list[dict]) -> list[str]:
    out = ["| fault | run | alarm (h) | top 3 moved gauges | scripted verdict | best known fault: fit vs cutoff "
           "| ruled out by physics | xgboost | candidate |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fit = (f"{r['best']} {r['fit']:.2f}σ {'≤' if r['fit'] <= r['cutoff'] else '>'} {r['cutoff']:.2f}"
               if r["best"] else "none tested")
        ruled = ", ".join(f"{h} ({c})" for h, c in r["ruled"].items()) or "nothing"
        x = r["xgb"]
        xs = f"{x['fault']} ({x['p']:.2f})" if x["fault"] else f"unavailable: {x.get('note')}"
        alarm = f"{r['alarm']:.2f}" if r["alarm"] is not None else "no alarm"
        out.append(f"| {r['fault'].upper()} | {r['run']} | {alarm} | {'; '.join(r['tops'])} | "
                   f"{r['verdict']}{'' if r['ok'] else ' ✗'} | {fit} | {ruled} | {xs} | "
                   f"{'yes' if r['candidate'] else 'no'} |")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-agent", action="store_true", help="scripted pass only; no model calls")
    ap.add_argument("--per-fault", type=int, default=2, help="candidates per fault to run with the agent")
    args = ap.parse_args()

    sim = make_simulator("tep")
    monitor, baseline = recorded_monitor(sim)
    cut = recorded_cutoff(sim, monitor, baseline)

    rows = []
    for fault in FAULTS:
        for run in range(1, 11):
            r = scripted_row(fault, run, sim, monitor, baseline, cut)
            rows.append(r)
            print(f"scripted {fault} run {run}: {r['verdict']}  xgb {r['xgb']['fault']}  "
                  f"candidate {r['candidate']}", flush=True)

    agent_rows: list[dict] = []
    if not args.no_agent:
        os.environ["FAULTLAB_LLM_CACHE"] = str(CACHE)
        from faultlab.llm.provider import case_cache, case_name, make_provider

        provider = make_provider()
        if "offline" in provider.name:
            print("No model is configured and the cache is empty for new prompts: agent runs will hand over.")
        for fault in FAULTS:
            for r in [x for x in rows if x["fault"] == fault and x["candidate"]][: args.per_fault]:
                a = agent_run(fault, r["run"], sim, monitor, baseline,
                              case_cache(make_provider(), case_name("tep", fault, r["run"])), cut)
                agent_rows.append(a)
                print(f"agent    {fault} run {r['run']}: {a['verdict']}  calls {a['calls']}  refused "
                      f"{a['refused']}  fallback {bool(a['fallback'])}", flush=True)

    head = ["# Demo case check", "",
            f"Abstain cutoff {cut:.2f} sigma (calibrated on known-fault training runs). Generated by "
            "`python scripts/check_demos.py`; nothing in this run changed a threshold or a check.", ""]
    if agent_rows:
        head += ["## Chosen runs", ""]
        for fault, role in FAULTS.items():
            r, why = choose(fault, [a for a in agent_rows if a["fault"] == fault])
            head.append(f"- **{role}: {fault.upper()} run {r['run']}**: {why}." if r
                        else f"- **{role}: {fault.upper()}**: none chosen ({why}).")
        head += ["", "Rules: correct verdict in both scripted and agent mode; no fallback to the scripted "
                 "investigator; for IDV 7 and IDV 11 the proposed plant area matches (feeds, reactor) and "
                 "the most predictions held; then the fewest refused calls.", ""]
    body = ["## Scripted investigator, testing runs 1-10", "",
            "Candidate: scripted verdict right and, for the hidden faults, xgboost names a known fault.", "",
            *table(rows), ""]
    if agent_rows:
        body += ["## Agent loop on the first two candidates (model replies in demo_cache/)", "",
                 "| fault | run | agent verdict | tool calls | refused | fell back | proposed area | predictions held | trace |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for a in agent_rows:
            held = f"{a['held']} of {a['n_pred']}" if a["n_pred"] else "n/a"
            body.append(f"| {a['fault'].upper()} | {a['run']} | {a['verdict']}{'' if a['ok'] else ' ✗'} | "
                        f"{a['calls']} | {a['refused']} | {'yes: ' + a['fallback'] if a['fallback'] else 'no'} | "
                        f"{a['area'] or 'n/a'} | {held} | results/demo_{a['fault']}_run{a['run']}.txt |")
        body.append("")
    OUT.write_text("\n".join(head + body), encoding="utf-8")
    print(f"-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
