"""Turning an investigation into something a process engineer can read."""

from __future__ import annotations

from faultlab.case import Investigation
from faultlab.plant.dictionary import describe


def render(case: Investigation, show_notebook: bool = True) -> str:
    out: list[str] = []
    add = out.append

    add("=" * 74)
    add("FAULTLAB INVESTIGATION")
    add("=" * 74)
    add(source_line(case))

    a = case.alarm
    if a and a.fired:
        add(f"\nALARM at {a.onset_hours:.2f} h")
        for k, v in a.top_variables(5):
            dev = a.deviations.get(k)
            add(f"    {describe(k):52} {v:5.0%}" + (f"  {dev:+.1f} sigma" if dev is not None else ""))
    else:
        add("\nNo alarm: the plant stayed inside normal operation.")

    if case.plan:
        w = case.plan[0]["weights"]
        add("\nHYPOTHESES  (the model proposed them; code ranked them by "
            + " + ".join(f"{v:.2f} {k}" for k, v in w.items()) + " and tested the top ones)")
        for h in case.plan:
            c = h["components"]
            fit = (f"  fit {h['fit']:.2f} sigma ({'passes' if h.get('passes') else 'fails'})"
                   if "fit" in h else "")
            add(f"  {h['order']}. {h['id']:6} score {h['score']:.3f}  [{h['status']}]"
                + ("  [added by code]" if h["added"] == "code" else f"  model rank {h['model_rank']}") + fit)
            add("      " + "  ".join(f"{k} {v:.2f}" for k, v in c.items())
                + (f"  quote: {h['quote_source']}" if h.get("quote_source") else ""))
            if h.get("ruled_out"):
                add(f"      ruled out: {_wrap(h['ruled_out'], 62, indent=17)}")
            if h["reason"]:
                add(f"      why:    {_wrap(h['reason'], 62, indent=14)}")

    if case.agent_steps:
        add(f"\nAGENT STEPS  (the model {'proposed, explained and reported' if case.plan else 'chose each tool'}"
            "; code ran every tool and made every numerical call)")
        for st in case.agent_steps:
            add(f"  {st['call']:2}. {st['tool']}" + ("" if st["ok"] else "  [REFUSED]")
                + ("  [by the system]" if st.get("by") == "code" else ""))
            if st["reason"]:
                add(f"      why:    {_wrap(st['reason'], 62, indent=14)}")
            add(f"      result: {_wrap(st['result'][:240], 62, indent=14)}")
    if case.agent_steps or case.fallback:
        add(f"\nModel: {case.model_source}")
    if case.fallback:
        add(f"\nHANDED OVER: {case.fallback}. The scripted investigator finished the case from "
            "where the model left it.")
    if case.tokens:
        add(f"Model tokens used: {case.tokens}")

    if case.checks:
        add("\nPHYSICS CHECKS")
        for c in case.checks:
            mark = {"consistent": "pass", "inconsistent": "FAIL", "inconclusive": "n/a "}[c.status]
            add(f"  [{mark}] {c.name}")
            add(f"         {_wrap(c.message, 62, indent=9)}")

    if case.hypotheses:
        add("\nLITERATURE SUPPORT (prior, highest tested first)")
        add("  How strongly the reading list links each cause to the readings the alarm blamed.")
        for h in sorted(case.hypotheses.values(), key=lambda h: -h.prior):
            src = f"  ({h.prior_source})" if h.prior_source else ""
            add(f"  {h.id:30}{h.prior:6.2f}{src}")

    if case.belief.rejected:
        add("\nRULED OUT BY THE PHYSICS")
        for h, why in case.belief.rejected.items():
            add(f"  {h}")
            add(f"      {_wrap(why.split(': ', 1)[-1], 62, indent=6)}")

    if case.belief.probabilities:
        what = ("a comparison against recorded runs" if getattr(case.simulator, "recorded", False)
                else "a simulation")
        add(f"\nHYPOTHESES TESTED  ({case.experiments_run} experiments, each one {what})")
        add(f"  {'mechanism':30}{'prior':>8}{'probability':>13}{'distance':>14}")
        for hid, p in case.belief.ranked():
            fit = case.fits.get(hid)
            dist = f"{fit.rmse_sigma:.2f} sigma" if fit else "untested"
            add(f"  {hid:30}{case.hypotheses[hid].prior:>8.2f}{p:>13.1%}{dist:>14}")

    if case.conclusion:
        c = case.conclusion
        add("\n" + "-" * 74)
        add(f"CONCLUSION: {c['mechanism']}  ({c['kind']} fault)")
        add("-" * 74)
        add(_wrap(c["reasoning"], 72))
        add(f"\nConfidence: {c['confidence']} ({c['probability']:.0%}) "
            f"after {c['experiments_run']} experiments")
        if c["citations"]:
            add("Sources:")
            for cit in c["citations"]:
                add(f"  - {cit['source_id']}: \"{cit['quote'][:90]}...\"")
    elif case.unknown:
        u = case.unknown
        add("\n" + "-" * 74)
        add("VERDICT: NO KNOWN MECHANISM FITS")
        add("-" * 74)
        add(_wrap(f"{len(u['tested'])} known faults were tested; the nearest, {u['nearest']}, is "
                  f"{u['tested'][u['nearest']]:.2f} sigma from what happened, past the "
                  f"{u['cutoff_sigma']:.2f} sigma a true cause stays within.", 72))
        nc = case.new_cause
        if nc:
            add(f"\nPROPOSED NEW CAUSE (untested by any simulation): {nc['cause']}  [{nc['plant_area']}]")
            add("  " + _wrap(nc["reasoning"], 70, indent=2))
            test = nc.get("test")
            for p in (test["predictions"] if test else nc["predictions"]):
                seen = (f"window spread {p.get('window_spread_ratio', 0):.1f}x normal" if p["direction"] == "varies"
                        else f"window mean {p['window_mean_sigma']:+.1f} sigma") if test else ""
                state = ("held" if p["held"] else "FAILED") + f", {seen}" if test else "not tested"
                add(f"  {p['variable']:10} {p['direction']:6} {describe(p['variable']) or ''}  -> {state}")
            if test:
                add(f"  {test['share_held']:.0%} of the predictions held ({test['rule']}).")
    else:
        add("\nNo conclusion: the evidence does not settle this.")

    if case.model_report:
        add("\nREPORT  (written by the model from the tool results; the verdict above is code's)")
        add("  " + _wrap(case.model_report, 70, indent=2))

    if case.truth:
        verdict = "CORRECT" if case.conclusion and case.conclusion["hypothesis_id"] == case.truth else "WRONG"
        add(f"\n[evaluation] true cause was {case.truth} -> {verdict}")

    if show_notebook:
        add("\nLAB NOTEBOOK")
        for e in case.notebook:
            add(f"  [{e.step:12}] {_wrap(e.text, 58, indent=18)}")

    return "\n".join(out)


def unknown_section(threshold: float, best: float | None, suggestion: dict | None,
                    verdict: bool = True) -> str:
    """The "no known mechanism fits" verdict, then the model's untested guess if any.

    The guess comes from `tools/unknown.py:suggest_unknown_cause` and is printed
    under its own heading so it cannot be read as part of the verdict.
    """
    out = ["", "-" * 74,
           "VERDICT: NO KNOWN MECHANISM FITS",
           "-" * 74,
           _wrap(f"The best-fitting known fault is {best:.2f} sigma from what happened; a true cause "
                 f"stays under {threshold:.2f} sigma (calibrated on training runs of known faults). "
                 "The name in the conclusion above is only the nearest known fault.", 72)] if verdict else []
    if suggestion is None:
        return "\n".join(out)
    out += ["", suggestion["title"].upper()]
    if suggestion.get("available"):
        h = suggestion["hypothesis"]
        out += [f"  Plant area:   {h['plant_area']}", f"  Likely cause: {h['likely_cause']}",
                "  " + _wrap(h["reasoning"], 70, indent=2),
                f"  Readings cited: {', '.join(h['readings_cited'])}",
                "  " + _wrap(suggestion["note"], 70, indent=2)]
    else:
        out.append(f"  None: {suggestion.get('reason', 'connect a model for a hypothesis')}.")
    return "\n".join(out)


def source_line(case: Investigation) -> str:
    """Which plant, and whether 'experiment' means a simulation or a lookup."""
    plant = {"cstr": "local CSTR simulator", "tep": "Tennessee Eastman (Rieth et al. 2017 recorded data)"}
    if getattr(case.simulator, "recorded", False):
        backend = ("recorded: each experiment compares the observation with recorded runs "
                   "of that fault; nothing is re-simulated")
    else:
        backend = "simulated: each experiment is a fresh simulation"
    return f"Data: {plant.get(case.plant, case.plant)}\nBackend: {backend}"


def _wrap(text: str, width: int, indent: int = 0) -> str:
    import textwrap
    pad = " " * indent
    lines = textwrap.wrap(text, width=width)
    if not lines:
        return ""
    return ("\n" + pad).join(lines)
