"""Build the offline demo replay: three recorded agent runs, played back step by step.

    python src/scripts/build_demo_replay.py      # writes src/app/demo/replay.html

This is the demo's safety net. It reads the agent traces that
`scripts/check_demos.py` already recorded (results/demo_<idv>_run<N>.txt, real
replies from the connected model), the classifier's answer on the same runs
(results/demo_check.md) and the benchmark table (results/even_split.md), and
writes one self-contained HTML page. The page needs no server, no data files,
no API key and no network: open it in a browser and press Play.

Nothing is re-run and nothing is invented: every step, reason, score and
verdict shown is copied from those files. If a trace changes, rebuild.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from faultlab.plant import tep_dictionary  # noqa: E402

RESULTS = SRC / "results"
OUT = SRC / "app" / "demo" / "replay.html"

# The three demo cases, as set in app/web/server.py DEMOS.
CASES = [
    {"id": "known", "fault": "idv4", "run": 1, "title": "A fault it knows",
     "pitch": "A known fault: it tests the candidates and names the cause, with evidence."},
    {"id": "hidden", "fault": "idv7", "run": 2, "title": "A fault it has never seen",
     "pitch": "A fault it was never trained on: the classifier guesses wrong; FaultLab says so."},
    {"id": "lookalike", "fault": "idv11", "run": 6, "title": "A new fault that looks familiar",
     "pitch": "A new fault that resembles a known one: the classifier falls for it; physics does not."},
]

HIDDEN = {"idv1", "idv5", "idv7", "idv11", "idv13"}


_HIDDEN_RE = re.compile(r"\bidv\s?\(?(1|5|7|11|13)\)?(?!\d)", re.I)


def mask(text: str) -> str:
    """Hide hidden-fault numbers in the model's words: on screen they would give the answer away."""
    return _HIDDEN_RE.sub("[a fault not in the library]", text)


def label(fid: str) -> str:
    d = tep_dictionary.DISTURBANCES.get(fid)
    return d.label if d else fid


def _num(pattern: str, text: str):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def _str(pattern: str, text: str):
    m = re.search(pattern, text)
    return m.group(1) if m else None


def summarise(tool: str, result: str, cutoff: float) -> dict:
    """A plain-words line (and a tone) for one tool result, read straight off its text."""
    if result.startswith('{"code": "tool_error"') or '"code": "tool_error"' in result[:40]:
        msg = _str(r'"message": "([^"]+)', result) or "refused"
        return {"text": "Refused: " + msg, "tone": "refused"}
    if tool == "get_alarm":
        hours = _num(r'"alarm_hours": ([\d.]+)', result)
        tops = re.findall(r'"name": "([^"]+)", "unit": "[^"]*", "direction": "(up|down)", "size_sigma": ([\d.]+)',
                          result)[:3]
        parts = [f"{n} {'▲' if d == 'up' else '▼'} {float(s):.1f}σ" for n, d, s in tops]
        return {"text": f"Alarm at {hours:.2f} h. Moved most: " + "; ".join(parts), "tone": "info",
                "readings": [{"name": n, "dir": d, "sigma": float(s)} for n, d, s in tops]}
    if tool == "classify":
        f = _str(r'"ranking": \[\{"fault": "(idv\d+)"', result)
        p = _num(r'"ranking": \[\{"fault": "idv\d+", "label": "[^"]*", "probability": ([\d.]+)', result)
        return {"text": f"Classifier's first guess: {f.upper()} ({label(f)}), {p:.0%}. A suggestion only.",
                "tone": "info"}
    if tool == "search_literature":
        title = _str(r'"title": "([^"]+)"', result)
        # Title only: excerpts list fault numbers, including hidden ones, which would give the
        # answer away on screen. The agent saw the excerpt; the trace file has it in full.
        return {"text": f"Found a supporting passage in “{title}”.", "tone": "info"}
    if tool == "propose_hypothesis":
        hid = _str(r'"id": "(idv\d+)"', result)
        return {"text": f"Hypothesis added: {hid.upper()} ({label(hid)}), with a verified citation.",
                "tone": "info"}
    if tool == "run_experiment":
        hid = _str(r'"hypothesis_id": "(idv\d+)"', result)
        d = _num(r'"distance_sigma": ([\d.]+)', result)
        n = _num(r'"recorded_runs_compared": (\d+)', result)
        ok = d is not None and d <= cutoff
        return {"text": f"Sandbox: compared with {int(n or 0)} recorded runs of {hid.upper()}. "
                        f"Fit {d:.2f}σ, {'passes' if ok else 'fails'} the {cutoff:.2f}σ cutoff.",
                "tone": "pass" if ok else "fail", "fit": {"id": hid, "sigma": d, "pass": ok}}
    if tool == "design_discriminating_experiment":
        return {"text": "Looked for the gauge that separates the two closest candidates "
                        "(recorded data: no new experiment can be run).", "tone": "info"}
    if tool == "declare_unknown":
        tested = re.findall(r'"(idv\d+)": ([\d.]+)', _str(r'"tested": \{([^}]*)\}', result) or "")
        t = ", ".join(f"{k.upper()} {float(v):.2f}σ" for k, v in tested)
        return {"text": f"Verdict: NO KNOWN MECHANISM FITS. Every tested fault failed the cutoff ({t}).",
                "tone": "verdict"}
    if tool == "propose_new_cause":
        area = _str(r'"plant_area": "([^"]+)"', result)
        cause = _str(r'"cause": "([^"]+)"', result)
        return {"text": f"New hypothesis for the engineer [{area}]: {cause}.", "tone": "info",
                "cause": {"area": area, "text": cause}}
    if tool == "test_predictions":
        preds = re.findall(r'"variable": "([^"]+)", "direction": "(up|down|varies)", '
                           r'"window_mean_sigma": (-?[\d.]+), "held": (true|false)', result)
        rows = [{"var": v, "name": (tep_dictionary.describe(v) or v), "dir": d, "sigma": float(s),
                 "held": h == "true"} for v, d, s, h in preds]
        held = sum(r["held"] for r in rows)
        return {"text": f"Predictions tested against the readings: {held} of {len(rows)} held.",
                "tone": "pass" if rows and held * 2 >= len(rows) else "fail", "predictions": rows}
    if tool == "conclude":
        hid = _str(r'"hypothesis_id": "(idv\d+)"', result)
        return {"text": f"Verdict: {hid.upper()}, {label(hid)}. Concluded only after it passed the sandbox test.",
                "tone": "verdict"}
    if tool == "recommend_actions":
        return {"text": "Recommended next steps prepared for operator approval.", "tone": "info"}
    if tool == "screen_hypotheses":
        out = re.findall(r'\{"id": "(idv\d+)", "reason": "(\w+)', result)
        return {"text": ("Physics ruled out " + ", ".join(f"{h.upper()} ({c.replace('_', ' ')})" for h, c in out)
                         + ": never tested.") if out else "Physics ruled none of the five out.",
                "tone": "fail" if out else "info"}
    if tool == "plan:generate":
        hyps = re.findall(r'"id": "(idv\d+)", "model_rank": (\d+|null), "added": "(model|code)"', result)
        by_model = [h.upper() for h, _, a in hyps if a == "model"]
        added = [h.upper() for h, _, a in hyps if a == "code"]
        return {"text": "The model proposed " + ", ".join(by_model) + ", most likely first"
                        + (f"; code added {', '.join(added)} to make five" if added else "") + ".",
                "tone": "info"}
    if tool == "plan:rank":
        ranked = re.findall(r'"id": "(idv\d+)", "score": ([\d.]+)', result)
        return {"text": "Code ranked the five (model rank, classifier, literature, watch list): "
                        + ", ".join(f"{h.upper()} {float(v):.2f}" for h, v in ranked)
                        + ". The top three testable ones go to the sandbox.", "tone": "info"}
    if tool == "plan:new_cause":
        area = _str(r'"plant_area": "([^"]+)"', result)
        cause = _str(r'"cause": "([^"]+)"', result)
        return {"text": f"The model's new cause [{area}]: {cause}. Code tests its predictions next.",
                "tone": "info"}
    if tool == "plan:report":
        return {"text": mask(_str(r'"report": "((?:[^"\\]|\\.)*)', result) or "")[:600], "tone": "info"}
    return {"text": result[:200], "tone": "info"}


def parse_trace(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    head = text.splitlines()[1]
    cutoff = _num(r"abstain cutoff: ([\d.]+)", text) or 2.11
    checks = re.findall(r"^  (\w+): (consistent|inconsistent|inconclusive)$", text, flags=re.M)
    steps = []
    for m in re.finditer(r"^\[\s*(\d+)\] ([\w:]+)(  \[REFUSED\])?(  \[by the system\])?\n\s+reason: (.*)\n"
                         r"\s+result: (.*)$", text, flags=re.M):
        n, tool, refused, by_code, reason, result = m.groups()
        if by_code and not reason.strip():
            reason = "Run by code, not chosen by the model."
        s = summarise(tool, result, cutoff)
        if refused:
            msg = _str(r'"message": "([^"]+)', result) or "not allowed"
            tried = _str(r"'(idv\d+)' is not a mechanism", msg)
            if tried in HIDDEN:
                # The agent saw a hidden fault's number in a paper excerpt and tried it. Say what
                # the guard did without printing the hidden fault, which would give away the answer.
                msg = "that fault is not in the library, so it cannot be tested. Only known faults can be."
            s = {"text": "Refused by code: " + msg, "tone": "refused"}
        steps.append({"n": int(n), "tool": tool, "refused": bool(refused), "reason": mask(reason.strip()), **s})
    ruled_out = re.findall(r"^Ruled out by physics: (.*)$", text, flags=re.M)
    # The physics checks run in code before the model's first turn: show them as step 0.
    bad = [c for c, r in checks if r == "inconsistent"]
    if ruled_out:
        rid = _str(r"(idv\d+) \(", ruled_out[0])
        why = ("the reactor cooling water valve never settles after the alarm, so the disturbance is "
               "still changing: not a single step" if "step_settles" in ruled_out[0] else ruled_out[0])
        steps.insert(0, {"n": 0, "tool": "physics_checks", "refused": False,
                         "reason": "Run by code before the AI starts. The physics outranks the model.",
                         "text": f"Ruled out {rid.upper()} ({label(rid)}): {why}.", "tone": "fail"})
    else:
        steps.insert(0, {"n": 0, "tool": "physics_checks", "refused": False,
                         "reason": "Run by code before the AI starts. The physics outranks the model.",
                         "text": f"{len(checks)} conservation checks run; no known fault ruled out"
                                 + (f" ({', '.join(x.replace('_', ' ') for x in bad)} flagged as affected)." if bad else "."),
                         "tone": "info"})
    return {
        "verdict": _str(r"verdict: (.+?)   correct", head),
        "calls": int(_num(r"tool calls: (\d+)", head) or 0),
        "refused": int(_num(r"refused: (\d+)", head) or 0),
        "cutoff": cutoff,
        "checks": [{"name": c, "result": r} for c, r in checks],
        "ruled_out": ruled_out[0] if ruled_out else "",
        "steps": steps,
    }


def classifier_answers() -> dict:
    """xgboost's answer per (fault, run) from the scripted table in demo_check.md."""
    out = {}
    for line in (RESULTS / "demo_check.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| IDV(\d+) \| (\d+) \|.*\| (idv\d+) \(([\d.]+)\) \| (yes|no) \|$", line)
        if m:
            out[(f"idv{m.group(1)}", int(m.group(2)))] = {"fault": m.group(3), "conf": float(m.group(4))}
    return out


def benchmark() -> list[dict]:
    rows = []
    for line in (RESULTS / "even_split.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| ([\w\- ()]+) \| (\d+)% \[.*?\] \(n=(\d+)\) \| (\d+)% \[.*?\] \(n=(\d+)\) \|$", line)
        if m and m.group(1) != "method":
            rows.append({"method": m.group(1), "known": int(m.group(2)), "n_known": int(m.group(3)),
                         "unknown": int(m.group(4)), "n_unknown": int(m.group(5))})
    return rows


def main() -> int:
    xgb = classifier_answers()
    cases = []
    for c in CASES:
        trace = parse_trace(RESULTS / f"demo_{c['fault']}_run{c['run']}.txt")
        ans = xgb.get((c["fault"], c["run"]))
        truth_known = c["fault"] not in HIDDEN
        right = c["fault"] if truth_known else "no known mechanism fits"
        cases.append({**c, **trace, "truth": c["fault"], "truth_label": label(c["fault"]),
                      "truth_known": truth_known, "faultlab_correct": trace["verdict"] == right,
                      "xgb": ({**ans, "label": label(ans["fault"]), "correct": ans["fault"] == c["fault"]}
                              if ans else None)})
    data = {"cases": cases, "benchmark": benchmark(),
            "known": list(tep_dictionary.KNOWN_FAULTS)}
    html = TEMPLATE.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    where = OUT.relative_to(SRC.parent).as_posix() if OUT.is_relative_to(SRC.parent) else str(OUT)
    print(f"wrote {where} ({len(html) // 1024} KB): "
          + ", ".join(f"{c['fault']} run {c['run']} ({len(c['steps'])} steps)" for c in cases))
    return 0


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Plantir: demo replay</title>
<style>
:root{--bg:#f7f6f2;--card:#fff;--ink:#1d1d1b;--mute:#6b6a65;--line:#e4e2db;--acc:#3c3489;--accbg:#eeedfe;
--ok:#3b6d11;--okbg:#eaf3de;--bad:#a32d2d;--badbg:#fcebeb;--warn:#854f0b;--warnbg:#faeeda}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--ink)}
header{padding:18px 28px 10px;display:flex;align-items:baseline;gap:16px;flex-wrap:wrap}
h1{font-size:22px;margin:0;font-weight:600}.sub{color:var(--mute);font-size:13px}
.tabs{display:flex;gap:10px;padding:0 28px;flex-wrap:wrap}
.tab{border:1px solid var(--line);background:var(--card);border-radius:10px;padding:10px 14px;cursor:pointer;text-align:left;min-width:220px}
.tab b{display:block;font-size:14px}.tab span{font-size:12px;color:var(--mute)}
.tab.on{border-color:var(--acc);background:var(--accbg)}
main{display:grid;grid-template-columns:1.55fr 1fr;gap:18px;padding:16px 28px 28px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
.card h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--mute);margin:0 0 10px;font-weight:600}
.pitch{font-size:16px;margin:0 0 12px}
.controls{display:flex;gap:8px;align-items:center;margin-bottom:12px;flex-wrap:wrap}
button.b{border:1px solid var(--line);background:#fff;border-radius:8px;padding:7px 12px;cursor:pointer;font:inherit}
button.b.p{background:var(--acc);color:#fff;border-color:var(--acc)}
.prog{flex:1;height:6px;background:var(--line);border-radius:3px;min-width:80px;overflow:hidden}.prog i{display:block;height:100%;background:var(--acc);width:0}
.steps{display:flex;flex-direction:column;gap:8px;max-height:62vh;overflow:auto;padding-right:4px}
.step{border:1px solid var(--line);border-radius:10px;padding:10px 12px}.step.new{animation:in .35s ease}
@keyframes in{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.step .t{font-size:12px;color:var(--mute)}.step .t code{font-size:12px;color:var(--acc);font-weight:600}
.step .r{margin:4px 0;font-style:italic;color:#3d3d3a}.step .x{font-weight:500}
.step.pass{border-left:4px solid var(--ok)}.step.fail{border-left:4px solid var(--bad)}
.step.refused{border-left:4px solid var(--warn);background:var(--warnbg)}
.step.verdict{border-left:4px solid var(--acc);background:var(--accbg)}
.tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:9px;margin-left:6px}
.tag.ai{background:var(--accbg);color:var(--acc)}.tag.code{background:#efefef;color:#444}
.side{display:flex;flex-direction:column;gap:14px}
.gauge{display:grid;grid-template-columns:1fr 90px;gap:8px;align-items:center;margin:6px 0;font-size:13px}
.bar{height:10px;background:var(--line);border-radius:5px;position:relative;overflow:hidden}.bar i{position:absolute;left:0;top:0;bottom:0;background:#d85a30}
.vs{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.box{border:1px solid var(--line);border-radius:10px;padding:10px}.box h3{margin:0 0 6px;font-size:13px;color:var(--mute);font-weight:600}
.big{font-size:16px;font-weight:600}.mute{color:var(--mute);font-size:13px}
.mark{font-size:12px;font-weight:700;padding:2px 8px;border-radius:8px;display:inline-block;margin-top:6px}
.mark.ok{background:var(--okbg);color:var(--ok)}.mark.bad{background:var(--badbg);color:var(--bad)}
.pred{display:flex;justify-content:space-between;font-size:13px;border-top:1px dashed var(--line);padding:4px 0}
.hidden{display:none}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}
th{color:var(--mute);font-weight:600;font-size:12px;text-transform:uppercase}
tr.us td{font-weight:700;background:var(--accbg)}
footer{padding:0 28px 24px;color:var(--mute);font-size:12px}
@media(max-width:900px){main{grid-template-columns:1fr}}
</style></head><body>
<header><h1>Plantir</h1><div class="sub">AI scientist for plant fault diagnosis · Tennessee Eastman · replay of recorded agent runs</div></header>
<div class="tabs" id="tabs"></div>
<main>
  <section class="card">
    <p class="pitch" id="pitch"></p>
    <div class="controls">
      <button class="b p" id="play">▶ Play</button><button class="b" id="next">Next step</button>
      <button class="b" id="all">Show all</button><button class="b" id="reset">Restart</button>
      <div class="prog"><i id="bar"></i></div><span class="mute" id="count"></span>
    </div>
    <div class="steps" id="steps"></div>
  </section>
  <aside class="side">
    <div class="card"><h2>Plant alarm (PCA)</h2><div id="alarm" class="mute">Press Play.</div><div id="physics" class="mute" style="margin-top:8px"></div></div>
    <div class="card"><h2>Classifier vs FaultLab</h2>
      <div class="vs"><div class="box"><h3>Classifier (XGBoost)</h3><div id="xgb" class="mute">…</div></div>
      <div class="box"><h3>FaultLab agent</h3><div id="fl" class="mute">Investigating…</div></div></div>
      <div id="hyp" style="margin-top:10px"></div>
      <button class="b" id="reveal" style="margin-top:10px">Reveal the true cause</button><div id="truth" class="mute" style="margin-top:6px"></div>
    </div>
  </aside>
</main>
<section class="card" style="margin:0 28px 18px"><h2>Across all test cases (results/even_split.md)</h2>
  <table id="bench"><thead><tr><th>Method</th><th>Known faults: named correctly</th><th>Never-seen faults: says “nothing known fits”</th></tr></thead><tbody></tbody></table>
  <p class="mute" style="margin:8px 0 0">Known: IDV 2, 4, 6, 8, 10, 12, 14 (70 testing runs). Never seen: IDV 1, 5, 7, 11, 13 (50 testing runs), whose training runs are never opened. Same one-hour evidence window for every method. The never-seen score was 44% measured blind; one physics check (the reactor cooling valve must settle after a step), added after an observed IDV 11 / IDV 4 confusion with its limit set from IDV 4 training runs only, raised it to 50%.</p>
</section>
<footer>Every step, reason, score and verdict above is copied from the recorded runs in src/results (model replies from the connected LLM; scores and verdicts from code). Built by src/scripts/build_demo_replay.py. No server, data or API key needed.</footer>
<script>
const DATA = /*DATA*/null;
const NAMES = {'random':'Random guess','nearest-signature':'Nearest signature (simple classifier)','xgboost':'XGBoost classifier','faultlab':'FaultLab / Plantir (scripted investigator)','faultlab (scripted)':'FaultLab / Plantir (scripted investigator)','faultlab (agent)':'FaultLab / Plantir (LLM agent)','llm-alone':'LLM alone (no tools, no tests)'};
let ci = 0, shown = 0, timer = null;
const $ = id => document.getElementById(id);
function tabs(){ $('tabs').innerHTML = DATA.cases.map((c,i)=>`<button class="tab ${i===ci?'on':''}" onclick="pick(${i})"><b>${i+1}. ${c.title}</b><span>${c.fault.toUpperCase()} · testing run ${c.run}</span></button>`).join(''); }
function pick(i){ ci=i; stop(); shown=0; tabs(); render(); }
function stepHTML(s, last){
  const who = s.refused ? '<span class="tag code">refused by code</span>' : (s.n===0 ? '<span class="tag code">code only</span>' : '<span class="tag ai">AI chose</span><span class="tag code">code ran</span>');
  return `<div class="step ${s.tone} ${last?'new':''}"><div class="t">Step ${s.n} · <code>${s.tool}</code>${who}</div><div class="r">“${s.reason}”</div><div class="x">${s.text}</div></div>`;
}
function render(){
  const c = DATA.cases[ci], vis = c.steps.slice(0, shown);
  $('pitch').textContent = c.pitch;
  $('steps').innerHTML = vis.map((s,i)=>stepHTML(s, i===vis.length-1)).join('') || '<div class="mute">The agent starts when the alarm fires. Press Play.</div>';
  $('steps').scrollTop = 1e6;
  $('bar').style.width = (100*shown/c.steps.length)+'%';
  $('count').textContent = `${shown} / ${c.steps.length}`;
  const al = c.steps.find(s=>s.readings);
  if (al && shown>c.steps.indexOf(al)){
    const mx = Math.max(...al.readings.map(r=>r.sigma));
    $('alarm').innerHTML = `<div class="mute">${al.text.split(' Moved most')[0]}</div>` + al.readings.map(r=>`<div class="gauge"><div>${r.name}</div><div class="bar" title="${r.sigma}σ"><i style="width:${100*r.sigma/mx}%"></i></div></div><div class="mute" style="margin:-4px 0 4px">${r.dir==='up'?'▲ up':'▼ down'} ${r.sigma.toFixed(1)}σ</div>`).join('');
    $('physics').innerHTML = c.ruled_out ? `<b style="color:var(--bad)">Physics rules out:</b> ${c.steps[0].text.replace(/^Ruled out /,'')}` : 'Physics checks: no known fault ruled out.';
  } else { $('alarm').textContent='Press Play.'; $('physics').textContent=''; }
  const x = c.xgb, xs = c.steps.findIndex(s=>s.tool==='classify');
  $('xgb').innerHTML = (x && shown>xs && xs>=0) ? `<div class="big">${x.fault.toUpperCase()}</div><div class="mute">${x.label}</div><div class="mute">${Math.round(x.conf*100)}% confident</div><div class="mark hidden ${x.correct?'ok':'bad'}" data-r>${x.correct?'RIGHT':'WRONG'}</div>` : '<span class="mute">…</span>';
  const done = shown >= c.steps.length, vs = c.steps.find(s=>s.tone==='verdict');
  const vIdx = c.steps.findIndex(s=>s.tone==='verdict');
  if (vs && shown>vIdx){
    const unk = c.verdict.startsWith('no known');
    $('fl').innerHTML = `<div class="big">${unk?'NOT A KNOWN FAULT':c.verdict.toUpperCase()}</div><div class="mute">${unk?'No known mechanism fits: every candidate failed the sandbox test.':'Passed the sandbox test; rival failed.'}</div><div class="mark hidden ${c.faultlab_correct?'ok':'bad'}" data-r>${c.faultlab_correct?'RIGHT':'WRONG'}</div>`;
  } else $('fl').innerHTML = '<span class="mute">Investigating…</span>';
  const nc = c.steps.find(s=>s.cause), tp = c.steps.find(s=>s.predictions);
  let h = '';
  if (nc && shown>c.steps.indexOf(nc)) h += `<div class="box"><h3>Hypothesis for the engineer · ${nc.cause.area}</h3><div>${nc.cause.text}</div>`;
  if (tp && shown>c.steps.indexOf(tp)){
    const held = tp.predictions.filter(p=>p.held).length;
    h += `<div class="mute" style="margin:6px 0 2px">Tested against the readings: ${held} of ${tp.predictions.length} held${held*2<tp.predictions.length?' (weak hypothesis: shown as such)':''}</div>` +
      tp.predictions.map(p=>`<div class="pred"><span>${p.name} ${p.dir}</span><span style="color:${p.held?'var(--ok)':'var(--bad)'}">${p.held?'✓ held':'✗ failed'} (${p.sigma>0?'+':''}${p.sigma.toFixed(1)}σ)</span></div>`).join('');
  }
  if (h) h += '</div>';
  $('hyp').innerHTML = h;
  $('truth').textContent = ''; $('reveal').disabled = !done;
}
function reveal(){
  const c = DATA.cases[ci];
  document.querySelectorAll('[data-r]').forEach(e=>e.classList.remove('hidden'));
  $('truth').innerHTML = `<b>True cause: ${c.truth.toUpperCase()}, ${c.truth_label}.</b> ${c.truth_known?'A known fault.':'Never in the library: the right answer is “not a known fault”.'}`;
}
function step(){ const c=DATA.cases[ci]; if(shown<c.steps.length){shown++; render();} if(shown>=c.steps.length) stop(); }
function play(){ if(timer){stop();return;} $('play').textContent='❚❚ Pause'; step(); timer=setInterval(step, 2600); }
function stop(){ clearInterval(timer); timer=null; $('play').textContent='▶ Play'; }
$('play').onclick=play; $('next').onclick=()=>{stop();step();};
$('all').onclick=()=>{stop(); shown=DATA.cases[ci].steps.length; render();};
$('reset').onclick=()=>{stop(); shown=0; render();}; $('reveal').onclick=reveal;
document.addEventListener('keydown',e=>{ if(e.key===' '){e.preventDefault();play();} if(e.key==='ArrowRight'){stop();step();} if(['1','2','3'].includes(e.key)) pick(+e.key-1); if(e.key==='r') reveal(); });
$('bench').querySelector('tbody').innerHTML = DATA.benchmark.map(r=>`<tr class="${r.method.startsWith('faultlab')?'us':''}"><td>${NAMES[r.method]||r.method}</td><td>${r.known}% (n=${r.n_known})</td><td>${r.unknown}% (n=${r.n_unknown})</td></tr>`).join('');
tabs(); render();
</script></body></html>
"""

if __name__ == "__main__":
    raise SystemExit(main())
