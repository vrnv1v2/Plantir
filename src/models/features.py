"""The xgboost baseline's input: a case's evidence window, flattened.

Shared by `scripts/train_xgb.py` (training) and `evals/run.py` (scoring), so a
training run and a case are cut the same way: the one-hour evidence window
(`faultlab/science/evidence.py`) around the run's own dynamic-PCA alarm, four
features per variable (mean, std, slope, last-minus-first), in sigma.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from faultlab.plant.tep_dictionary import KNOWN_FAULTS
from faultlab.science.detect import PCAMonitor
from faultlab.science.evidence import alarm_step_after, evidence, vector

# The classifier's output index -> fault id. Only known faults: it never says "none".
CLASSES = list(KNOWN_FAULTS)


def features(df: pd.DataFrame, monitor: PCAMonitor | None = None,
             not_before_hours: float | None = None) -> np.ndarray:
    """`not_before_hours` is for training runs only, whose fault start is known."""
    monitor = monitor or PCAMonitor.load()
    step = alarm_step_after(monitor, df, not_before_hours)
    if step is None:
        if not_before_hours is not None:
            raise ValueError("no alarm after the fault start")
        step = len(df) // 3
    return vector(evidence(df, step, norm=monitor.norm))
