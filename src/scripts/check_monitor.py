"""How good is the alarm? Static (lags=0) against dynamic (lags=2) PCA, on TEP.

    python scripts/check_monitor.py --plant tep     # writes results/monitor_check.md

For each monitor, fitted on fault-free training runs 1-40 with limits from
41-50 (`detect.recorded_monitor`):

- False alarms: the share of TEP testing runs (IDV 1-15) that alarm before hour
  8. The first 8 h of every testing run is normal operation.
- Per fault (IDV 1, 2, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14): the share of testing
  runs that alarm after hour 8, and the median delay from the fault start.
- Per fault: the readings most often among the alarm's top three.

Only fault-free training runs and testing runs are opened, so the known/hidden
split (`tep_dictionary.KNOWN_FAULTS`) is respected. The dynamic monitor is also
saved to models/ (monitor.pkl, norm.json), the one every other method uses.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from faultlab.plant import tep_dictionary  # noqa: E402
from faultlab.plant.backends import make_simulator  # noqa: E402
from faultlab.science.detect import recorded_monitor  # noqa: E402

FAULT_START = 8.0
FAULTS = ["idv1", "idv2", "idv4", "idv5", "idv6", "idv7", "idv8", "idv10", "idv11", "idv12", "idv13", "idv14"]


def after(monitor, df, hours: float):
    """The first alarm using data from `hours` on (with the rows the lags need)."""
    first = int(np.searchsorted(np.asarray(df.index, dtype=float), hours))
    return monitor.detect(df.iloc[max(0, first - monitor.lags):])


def check(sim, lags: int) -> dict:
    monitor, _ = recorded_monitor(sim, lags=lags)
    false, total = [], 0
    for f in tep_dictionary.SCORED:
        for r in sim.runs(f, "test"):
            a = monitor.detect(sim.load_case(f, r))
            total += 1
            if a.fired and a.onset_hours < FAULT_START:
                false.append(f"{f} run {r}")
    per_fault = {}
    for f in FAULTS:
        detected, delays, tops = 0, [], Counter()
        runs = sim.runs(f, "test")
        for r in runs:
            a = after(monitor, sim.load_case(f, r), FAULT_START)
            if a.fired:
                detected += 1
                delays.append((a.onset_hours - FAULT_START) * 60)
                tops.update(k for k, _ in a.top_variables(3))
        per_fault[f] = {"rate": detected / len(runs), "n": len(runs),
                        "median_delay": float(np.median(delays)) if delays else None,
                        "tops": tops.most_common(3)}
    return {"monitor": monitor, "false": false, "total": total, "per_fault": per_fault}


def report(results: dict[int, dict]) -> str:
    out = ["## Alarm check: static vs dynamic PCA on TEP", "",
           "Fitted on fault-free training runs 1-40 (first hour skipped); T2 and SPE limits at the "
           "99th percentile of training runs 41-50. Alarm: 3 new samples in a row over either limit "
           "(3 + lags lagged rows; see `science/detect.py`). Delays are from the fault start at 8 h, "
           "in minutes; samples are 3 min apart.", ""]
    out += ["| | static (lags=0) | dynamic (lags=2) |", "|---|---|---|"]
    out.append("| components (90% of variance) | " + " | ".join(
        f"{r['monitor'].k_} of {r['monitor'].loadings_.shape[0]}" for r in results.values()) + " |")
    out.append("| false alarms before 8 h | " + " | ".join(
        f"{len(r['false'])} of {r['total']} runs" for r in results.values()) + " |")
    out += ["", "Testing runs with the same run number share their first 8 hours (checked: "
            "IDV 1 and IDV 2 run 1 are identical before 8 h), so the false-alarm row covers "
            "10 distinct normal stretches, each counted once per fault.", ""]
    out += ["| fault | static: detected, median delay | dynamic: detected, median delay | "
            "dynamic: most common top-3 readings |", "|---|---|---|---|"]
    for f in FAULTS:
        cells = []
        for r in results.values():
            p = r["per_fault"][f]
            d = "-" if p["median_delay"] is None else f"{p['median_delay']:.0f} min"
            cells.append(f"{p['rate']:.0%} of {p['n']}, {d}")
        tops = results[max(results)]["per_fault"][f]["tops"]
        names = ", ".join(f"{tep_dictionary.VARIABLES[k].label} ({k}, {c}/{results[max(results)]['per_fault'][f]['n']})"
                          for k, c in tops)
        d = tep_dictionary.DISTURBANCES[f]
        out.append(f"| IDV {d.idv} {d.label} | {cells[0]} | {cells[1]} | {names} |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", choices=["tep"], default="tep")
    ap.parse_args()
    sim = make_simulator("tep")
    results = {lags: check(sim, lags) for lags in (0, 2)}
    text = report(results)
    print(text)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "monitor_check.md").write_text(text, encoding="utf-8")
    results[2]["monitor"].save()
    print("table -> results/monitor_check.md; monitor -> models/monitor.pkl, models/norm.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
