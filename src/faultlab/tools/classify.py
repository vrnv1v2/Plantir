"""A first ranking of the known faults from a trained classifier. Read-only.

The xgboost baseline (`scripts/train_xgb.py`), trained on the evidence windows
of known-fault training runs, ranks the known faults for this case's own
evidence window. It is a suggestion to decide what to test first, never a
test: it always names a known fault, even when none fits, and nothing it says
enters the belief or a conclusion. Without xgboost or the trained model it
returns {"available": false}.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from faultlab.tools.registry import ToolContext, define_tool

MODELS = Path(__file__).resolve().parents[2] / "models"
_LOADED: dict[str, object] = {}


class Empty(BaseModel):
    pass


def _load():
    """(classifier, features module) or (None, why not)."""
    if "clf" in _LOADED:
        return _LOADED["clf"], _LOADED["feats"]
    model_path, feat_path = MODELS / "xgb_even.json", MODELS / "features.py"
    if not model_path.exists() or not feat_path.exists():
        return None, "the trained model is missing (run scripts/train_xgb.py)"
    try:
        import xgboost
    except ImportError:
        return None, "xgboost is not installed"
    spec = importlib.util.spec_from_file_location("faultlab_models_features", feat_path)
    feats = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(feats)
    clf = xgboost.XGBClassifier()
    clf.load_model(str(model_path))
    _LOADED.update(clf=clf, feats=feats)
    return clf, feats


@define_tool(
    name="classify",
    description=(
        "A trained classifier's ranking of the known faults for this case's evidence window, with "
        "probabilities. A suggestion for what to test first, not a test: it always names a known "
        "fault, even when none fits. Read-only."
    ),
    inputs=Empty,
    agents=["*"],
)
def classify(_: Empty, ctx: ToolContext) -> dict:
    case = ctx.case
    if case.plant != "tep":
        return {"available": False, "reason": "the classifier was trained on Tennessee Eastman data only"}
    clf, feats = _load()
    if clf is None:
        return {"available": False, "reason": feats}
    known = set(getattr(case.simulator, "known", ()))
    if set(feats.CLASSES) != known:
        return {"available": False, "reason": "the classifier was trained on a different set of known faults"}
    x = np.asarray(feats.features(case.observed, case.monitor), dtype=float).reshape(1, -1)
    p = np.asarray(clf.predict_proba(x)).ravel()
    from faultlab.plant.catalog import mechanism

    ranking = sorted(({"fault": f, "label": mechanism(case.plant, f)["label"], "probability": round(float(q), 3)}
                      for f, q in zip(feats.CLASSES, p)), key=lambda r: -r["probability"])
    return {"available": True, "ranking": ranking,
            "note": "Trained on known faults only, from the same one-hour evidence window. It always "
                    "names a known fault and cannot say none fits: test before believing it."}
