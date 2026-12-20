"""Is the sandbox test too easy to pass? A check on training runs only.

FaultLab's unknown-fault misses all land on IDV 8, 10 or 12, the three
random-variation faults. The suspicion: a noisy fault has twenty very different
training runs, so "best of twenty" usually finds a close one, and its large
self-distances push the one pooled abstain cutoff up for every fault.

This script answers two questions without opening any hidden fault's runs:

1. Self-distance per known fault: score each training run against the other
   training runs of its own fault (leave one out, best fit, as
   `abstain.calibrate_recorded` does). If IDV 8/10/12 sit far above the step
   faults, they set the pooled cutoff.
2. Leave one fault out: pretend known fault F is unknown, score its training
   runs against the other six faults, and count how often the best fit is under
   the cutoff (a false "known") and which fault absorbs it.

    python src/scripts/check_sandbox.py              # 3 runs per fault, a few minutes
    python src/scripts/check_sandbox.py --runs 5     # closer to the eval's calibration

Writes results/sandbox_check.md. Changes nothing in the pipeline.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from faultlab.plant.backends import make_simulator  # noqa: E402
from faultlab.science.compare import Comparator  # noqa: E402
from faultlab.science.detect import recorded_monitor  # noqa: E402


def best_distance(sim, monitor, baseline, obs, alarm, fault: str, skip: int | None = None) -> float:
    """Best fit of `obs` against every training run of `fault`, as run_experiment scores it."""
    comp = Comparator(baseline, weights=alarm.contributions, monitor=monitor)
    ids = sim.runs(fault)
    return min(comp.fit(fault, sim.run(fault, seed=i, onset_hours=alarm.onset_hours), obs,
                        alarm.onset_hours).rmse_sigma
               for i, r in enumerate(ids) if r != skip)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=3, help="training runs per fault used as observations")
    args = ap.parse_args()

    sim = make_simulator("tep", split="even")
    monitor, baseline = recorded_monitor(sim)
    known = list(sim.known)

    # Observations: the first --runs training runs of each known fault that raise the alarm.
    cases = []
    for f in known:
        for r in sim.runs(f)[: args.runs]:
            obs = sim.load(f, r)
            alarm = monitor.detect(obs)
            if alarm.fired:
                cases.append((f, r, obs, alarm))

    # 1. Self-distance (leave one out within the fault).
    self_d: dict[str, list[float]] = {f: [] for f in known}
    for f, r, obs, alarm in cases:
        self_d[f].append(best_distance(sim, monitor, baseline, obs, alarm, f, skip=r))
        print(f"self   {f} run {r}: {self_d[f][-1]:.2f} sigma", flush=True)
    pooled = [d for ds in self_d.values() for d in ds]
    cutoff = float(np.quantile(pooled, 0.95))

    # 2. Leave one fault out: F's runs against the other six.
    absorbed: dict[str, Counter] = {f: Counter() for f in known}
    passed: dict[str, int] = {f: 0 for f in known}
    total: dict[str, int] = {f: 0 for f in known}
    for f, r, obs, alarm in cases:
        fits = {g: best_distance(sim, monitor, baseline, obs, alarm, g) for g in known if g != f}
        g, d = min(fits.items(), key=lambda kv: kv[1])
        total[f] += 1
        if d <= cutoff:
            passed[f] += 1
            absorbed[f][g] += 1
        print(f"hidden {f} run {r}: closest {g} at {d:.2f} sigma "
              f"({'passes as known' if d <= cutoff else 'refused'})", flush=True)

    lines = ["## Sandbox check (training runs only)", "",
             f"{args.runs} training runs per known fault as observations. Pooled 95% cutoff from "
             f"these: {cutoff:.2f} sigma (the eval calibrates the same way, on 5 runs).", "",
             "### 1. How well each fault matches its own other runs", "",
             "| fault | median | max | per-fault 95% |", "|---|---|---|---|"]
    for f in known:
        ds = self_d[f]
        if ds:
            lines.append(f"| {f} | {np.median(ds):.2f} | {max(ds):.2f} | {np.quantile(ds, 0.95):.2f} |")
    lines += ["", "### 2. Pretend each fault is unknown: does it slip through as another?", "",
              "| hidden fault | passes as known | absorbed by |", "|---|---|---|"]
    for f in known:
        if total[f]:
            by = ", ".join(f"{g} x{n}" for g, n in absorbed[f].most_common()) or "-"
            lines.append(f"| {f} | {passed[f]}/{total[f]} | {by} |")
    refused = sum(total.values()) - sum(passed.values())
    lines += ["", f"Refused overall: {refused}/{sum(total.values())}. If random-variation faults "
              "(idv8, idv10, idv12) have the largest self-distances in table 1 and absorb most "
              "faults in table 2, the pooled cutoff and best-of-twenty matching are the bottleneck."]
    text = "\n".join(lines)
    print("\n" + text)
    out = ROOT / "results" / "sandbox_check.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\ntable -> {out.relative_to(ROOT.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
