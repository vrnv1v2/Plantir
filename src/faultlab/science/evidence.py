"""The evidence window: the one hour around an alarm that every method looks at.

Every method that judges a case judges the same 20 samples: 5 before the alarm
step and 14 after it, which is one hour at TEP's 3-minute sampling. That holds for:
- FaultLab's comparison of a case with recorded runs (`science/compare.py`);
- the LLM prompts;
- the LLM-alone and xgboost baselines (`evals/run.py`, `scripts/train_xgb.py`);
- the band shaded on the web page's trend charts.

A method that is allowed to see more of the run than another is not being
compared fairly, and a method that sees data long after the alarm is answering
a question an operator cannot wait for.

The window is anchored at an alarm, never at the true fault onset. That holds
for the case and for every recorded run it is compared with: each recorded run
is cut around its own alarm (`alarm_step_after`), so both windows start at the
same point in the fault's development, the moment it became detectable.

Readings are standardised with the monitor's normal-operation mean and standard
deviation (`models/norm.json` for TEP), so every feature is in units of normal
noise.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

NORM_PATH = Path(__file__).resolve().parents[2] / "models" / "norm.json"
BEFORE, AFTER = 5, 14
FEATURES = ("mean", "std", "slope", "delta")


def evidence(df: pd.DataFrame, alarm_step: int, before: int = BEFORE, after: int = AFTER,
             norm: dict | None = None) -> dict:
    """The window `alarm_step - before .. alarm_step + after` and its features.

    Returns:
        rows       the window's readings, standardised (rows x variables)
        features   per variable: mean and std (sigma), slope (sigma per hour),
                   delta (last minus first, sigma)
        truncated  True if the run ends before alarm_step + after
        start_hours, end_hours, alarm_step   where the window sits
    """
    norm = norm or default_norm()
    cols = [c for c in norm["columns"] if c in df.columns]
    mean = pd.Series(norm["mean"], index=norm["columns"])[cols]
    std = pd.Series(norm["std"], index=norm["columns"])[cols].replace(0, 1.0)

    lo, hi = max(0, alarm_step - before), alarm_step + after + 1
    raw = df.iloc[lo:hi][cols]
    rows = (raw - mean) / std
    return {"rows": rows, "features": features(rows),
            "truncated": alarm_step + after > len(df) - 1,
            "alarm_step": int(alarm_step),
            "start_hours": float(rows.index[0]) if len(rows) else None,
            "end_hours": float(rows.index[-1]) if len(rows) else None}


def features(rows: pd.DataFrame) -> pd.DataFrame:
    """mean, std, slope (per hour), last-minus-first, per variable."""
    if rows.empty:
        return pd.DataFrame(0.0, index=rows.columns, columns=list(FEATURES))
    t = np.asarray(rows.index, dtype=float)
    X = rows.to_numpy()
    if len(rows) >= 2 and np.ptp(t) > 0:
        tc = t - t.mean()
        slope = (tc @ (X - X.mean(axis=0))) / (tc @ tc)
    else:
        slope = np.zeros(X.shape[1])
    return pd.DataFrame({"mean": X.mean(axis=0),
                         "std": X.std(axis=0, ddof=1) if len(rows) >= 2 else np.zeros(X.shape[1]),
                         "slope": slope, "delta": X[-1] - X[0]}, index=rows.columns)


def vector(ev: dict) -> np.ndarray:
    """The features as one flat vector, variables in norm order: a model's input."""
    return ev["features"][list(FEATURES)].to_numpy().ravel()


def alarm_step_after(monitor, df: pd.DataFrame, not_before_hours: float | None = None) -> int | None:
    """The row where the monitor alarms on `df`, ignoring anything before `not_before_hours`.

    For a recorded run the fault start is known, so an alarm in its normal
    stretch is a false alarm, not the fault becoming visible; it is skipped.
    A case's own fault start is never known, and it is never passed here.
    """
    alarm = monitor.detect(df)
    if alarm.fired and (not_before_hours is None or alarm.onset_hours >= not_before_hours):
        return alarm.onset_index
    if not_before_hours is None:
        return None
    # Start a few rows early, so the monitor has the lags it needs at the onset.
    first = int(np.searchsorted(np.asarray(df.index, dtype=float), not_before_hours))
    start = max(0, first - monitor.lags)
    later = monitor.detect(df.iloc[start:])
    return None if not later.fired else start + later.onset_index


@lru_cache(maxsize=1)
def _load_norm(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def default_norm() -> dict:
    if not NORM_PATH.exists():
        raise FileNotFoundError(f"{NORM_PATH} not found: pass `norm=monitor.norm`, or run "
                                "scripts/check_monitor.py --plant tep to write it")
    return json.loads(_load_norm(str(NORM_PATH)))
