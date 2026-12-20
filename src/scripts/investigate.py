"""Run one investigation from the command line.

    python scripts/investigate.py --fault reactor_fouling
    python scripts/investigate.py --fault reactor_temp_sensor_bias --mode agent
    python scripts/investigate.py --list
    python scripts/investigate.py --plant tep --fault idv4 --run 3
    python scripts/investigate.py --plant tep --list

With --plant tep the observation is a recorded Tennessee Eastman testing run
(Rieth et al. 2017, committed under data/tep/), the alarm is fitted on the 50
recorded fault-free runs, and every "experiment" compares the observation with
recorded training runs of the hypothesised fault. Nothing is re-simulated.

With no LLM configured this runs the scripted investigator, which needs no key
and no network and gives the same answer every time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from faultlab.llm.provider import case_cache, case_name, make_provider, model_label  # noqa: E402
from faultlab.plant import tep_dictionary  # noqa: E402
from faultlab.plant.backends import make_simulator  # noqa: E402
from faultlab.plant.model import DISTURBANCES, normal_runs, simulate  # noqa: E402
from faultlab.report import render, unknown_section  # noqa: E402
from faultlab.science.abstain import no_known_fits, recorded_cutoff  # noqa: E402
from faultlab.tools.registry import ToolContext, execute_tool  # noqa: E402
from faultlab.science.detect import PCAMonitor, recorded_monitor  # noqa: E402
from faultlab.orchestrator import investigate  # noqa: E402


def build_monitor(n_runs: int = 30, hours: float = 24.0, simulator=None):
    """Fit the alarm on normal operation: simulated for the CSTR, recorded for TEP."""
    if simulator is not None:
        return recorded_monitor(simulator)
    runs = normal_runs(n_runs, hours=hours)
    monitor = PCAMonitor().fit(runs)
    baseline = pd.concat([r.iloc[60:] for r in runs], ignore_index=True)
    return monitor, baseline


def run_tep(args, provider) -> int:
    sim = make_simulator("tep")
    if args.list:
        print("Tennessee Eastman disturbances (Downs and Vogel, 1993):\n")
        for d in tep_dictionary.DISTURBANCES.values():
            flags = ("  [cause not disclosed]" if not d.cause_disclosed else "") + \
                    ("  [nearly undetectable]" if d.nearly_undetectable else "") + \
                    ("  [known to the agent]" if d.id in sim.known else "")
            print(f"  {d.id:6} {d.type:17} {d.description}{flags}")
        print(f"\nTesting runs per fault: {sim.runs('idv1', 'test')}")
        return 0
    if args.fault not in tep_dictionary.DISTURBANCES:
        print(f"Unknown TEP fault {args.fault!r}. Use --plant tep --list.", file=sys.stderr)
        return 2
    available = sim.runs(args.fault, "test")
    if args.run not in available:
        print(f"No testing run {args.run} for {args.fault}; have {available}.", file=sys.stderr)
        return 2

    print(f"Plant: Tennessee Eastman (recorded)   Model: {model_label(provider)} ({provider.name})   "
          f"Mode: {args.mode}",
          file=sys.stderr)
    print("Learning normal operation from 50 recorded fault-free runs...", file=sys.stderr)
    monitor, baseline = build_monitor(simulator=sim)
    observed = sim.load_case(args.fault, args.run)
    print("Investigating...\n", file=sys.stderr)
    # The case gets the readings only; the true fault is used below, for the score line.
    print("(The first case calibrates the abstain cutoff on training runs of known faults: "
          "about 20 s.)", file=sys.stderr)
    case = investigate(observed, monitor, baseline, mode=args.mode, provider=provider, simulator=sim,
                       on_step=None if args.quiet else _live_printer())
    print(render(case, show_notebook=not args.quiet))

    threshold = recorded_cutoff(sim, monitor, baseline)
    abstain = case.unknown is not None or no_known_fits(case, threshold)
    if abstain and not case.new_cause:
        # The agent proposed nothing of its own (or the scripted investigator ran):
        # ask the model once for an untested idea, labelled as such.
        best = min(f.rmse_sigma for f in case.fits.values()) if case.fits else None
        ctx = ToolContext(case=case, actor="cli", services={"provider": provider})
        out = execute_tool("suggest_unknown_cause", {}, ctx)
        print(unknown_section(threshold, best, out["data"] if out.get("ok") else None,
                              verdict=case.unknown is None))
    print(f"\nModel: {case.model_source}")
    if not args.hide_truth:
        said = "no known mechanism fits" if abstain else (case.conclusion or {}).get("hypothesis_id")
        right = "no known mechanism fits" if args.fault not in sim.known else args.fault
        print(f"\n[evaluation] true cause was {args.fault} -> {'CORRECT' if said == right else 'WRONG'}"
              f" (said: {said}; {args.fault} is {'' if args.fault in sim.known else 'not '}a known fault)")
    # "No known mechanism fits" is a verdict, not a failure.
    return 0 if case.conclusion or case.unknown else 1


def _live_printer():
    """Print each step as it happens: the model's tool, its reason, the result."""
    seen = {"steps": 0}

    def show(tool: str, result: dict, case) -> None:
        steps = case.agent_steps
        if len(steps) > seen["steps"]:
            st = steps[-1]
            seen["steps"] = len(steps)
            mark = "" if st["ok"] else "  [REFUSED]"
            print(f"[{st['call']:2}] {st['tool']}{mark}\n     why:    {st['reason']}\n"
                  f"     result: {st['result'][:300]}", file=sys.stderr)
        elif case.agent_steps or case.fallback:
            print(f"[--] {tool} (run by the system)", file=sys.stderr)
    return show


def main() -> int:
    ap = argparse.ArgumentParser(description="Investigate an anomaly in the plant.")
    ap.add_argument("--plant", choices=["local", "tep"], default="local",
                    help="local: the in-repo CSTR simulator. tep: recorded Tennessee Eastman data")
    ap.add_argument("--fault", default=None,
                    help="mechanism to investigate (local: e.g. reactor_fouling; tep: idv1..idv20)")
    ap.add_argument("--run", type=int, default=1, help="tep only: which recorded testing run (1-10)")
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--onset", type=float, default=8.0)
    ap.add_argument("--mode", choices=["auto", "scripted", "agent", "stepwise"], default="auto",
                    help="agent: plan-then-test (5 hypotheses, top 3 tested); stepwise: the model picks each tool")
    ap.add_argument("--hide-truth", action="store_true", help="do not print whether it was right")
    ap.add_argument("--quiet", action="store_true", help="conclusion only")
    ap.add_argument("--list", action="store_true", help="list the mechanisms and exit")
    args = ap.parse_args()

    if args.plant == "tep":
        args.fault = args.fault or "idv4"
        return run_tep(args, case_cache(make_provider(), case_name("tep", args.fault, args.run)))
    args.fault = args.fault or "reactor_fouling"

    if args.list:
        print("Mechanisms this plant can produce:\n")
        for d in DISTURBANCES.values():
            if d.id == "none":
                continue
            onset = "gradual" if d.ramp_hours else "sudden"
            print(f"  {d.id:28} {d.kind:9} {onset:8} {d.label}")
        return 0

    if args.fault not in DISTURBANCES:
        print(f"Unknown mechanism {args.fault!r}. Use --list to see the options.", file=sys.stderr)
        return 2

    provider = case_cache(make_provider(), case_name("cstr", args.fault, args.seed))
    print(f"Plant: local CSTR   Model: {model_label(provider)} ({provider.name})   Mode: {args.mode}",
          file=sys.stderr)
    print("Learning normal operation...", file=sys.stderr)
    monitor, baseline = build_monitor()

    observed = simulate(args.fault, seed=args.seed, hours=args.hours, onset_hours=args.onset)
    print("Investigating...\n", file=sys.stderr)

    case = investigate(
        observed, monitor, baseline,
        mode=args.mode, provider=provider,
        simulator=make_simulator("local", hours=args.hours, onset_hours=args.onset),
        truth=None if args.hide_truth else args.fault,
    )
    print(render(case, show_notebook=not args.quiet))
    return 0 if case.conclusion else 1


if __name__ == "__main__":
    raise SystemExit(main())
