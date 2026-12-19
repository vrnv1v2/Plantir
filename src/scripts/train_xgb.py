"""Train the xgboost baseline on the even split: known-fault training runs only.

    python scripts/train_xgb.py          # writes models/xgb_even.json

Each training run of a known fault (`tep_dictionary.KNOWN_FAULTS`) is cut at its
own dynamic-PCA alarm after its recorded fault start, into the same one-hour
evidence window every method judges (`models/features.py`). Runs that never
alarm are left out and counted. No testing run, and no training run of a hidden
fault, is opened (the recorded library refuses them).

xgboost is optional: it is not in requirements.txt and nothing in the core
imports it.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from faultlab.plant.backends import make_simulator  # noqa: E402
from faultlab.science.detect import recorded_monitor  # noqa: E402
from models.features import CLASSES, features  # noqa: E402


def main() -> int:
    import xgboost

    sim = make_simulator("tep", split="even")
    monitor, _ = recorded_monitor(sim)
    X, y, skipped = [], [], []
    for label, fault in enumerate(CLASSES):
        for r in sim.runs(fault):
            df = sim.load(fault, r)
            try:
                X.append(features(df, monitor, not_before_hours=df.attrs["onset_hours"]))
                y.append(label)
            except ValueError:
                skipped.append(f"{fault} run {r}")
    clf = xgboost.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                                subsample=0.8, random_state=0)
    clf.fit(np.vstack(X), np.array(y))
    out = ROOT / "models" / "xgb_even.json"
    clf.save_model(str(out))
    print(f"trained on {len(y)} windows of {len(CLASSES)} known faults; "
          f"{len(skipped)} runs never alarmed{': ' + ', '.join(skipped) if skipped else ''}")
    print(f"model -> {out.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
