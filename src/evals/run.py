"""The evaluation. Everything on the results slide comes out of this file.

The claim FaultLab has to defend is not "it diagnoses faults". A classifier
trained on labelled faults does that better. The claim is:

    testing hypotheses by experiment identifies a cause the system was never
    told about, and does it in few experiments, without being talked out of the
    physics.

So the headline condition is leave-one-out: the true mechanism is removed from
the catalogue the investigator may propose, which is the situation a plant
engineer is actually in when something new happens.

    python evals/run.py                 # the standard suite
    python evals/run.py --seeds 5       # more runs per condition
    python evals/run.py --quick         # smoke test
    python evals/run.py --plant tep     # recorded Tennessee Eastman data (Rieth et al. 2017)
    python evals/run.py --plant tep --split all   # the TEP suite from before the split

TEP, `--split even` (the default). The agent knows IDV 2, 4, 6, 8, 10, 12, 14
(`tep_dictionary.KNOWN_FAULTS`) and learns only from their training runs. It is
then given testing runs of those faults (correct = names the fault) and of
IDV 1, 5, 7, 11, 13, which it has never seen in any form (correct = "nothing
known fits"). The table is also written to results/even_split.md.

On TEP the observations are the recorded *testing* runs (fault at 8 h), and
every "experiment" compares the observation with recorded *training* runs of
the hypothesised fault. Nothing is re-simulated, and the two splits share no
runs. IDV 16-20 are neither candidates nor truths: their causes were never
disclosed, so no document describes them and no method may propose them. IDV 3, 9 and 15, which the literature
calls nearly undetectable, are reported in their own table.

Methods compared
    random              pick a mechanism at random. The floor.
    nearest-signature   no simulator: match the observed shift against a stored
                        library of fault signatures. This is the "statistics
                        only" baseline, the family that recent zero-shot agents
                        belong to.
    faultlab-nophysics  the full loop with the physics checks switched off.
    faultlab            the full loop.
    xgboost             even split only, if models/xgb_even.json exists: a
                        supervised classifier. Always names a known fault.
    llm-alone           even split, model connected: the same window and fault
                        list, no experiments.
    agent               even split, model connected: the plan-then-test agent
                        (orchestrator.investigate_plan_then_test, the product's
                        Agent mode): the model proposes five, code tests the top
                        three. Hand-overs to the scripted investigator are
                        counted and reported.
    agent (stepwise)    with --stepwise-agent: the tool-by-tool loop
                        (orchestrator.investigate_with_agent), AGENT_CALLS calls.

Metrics (even split; every number in results/even_split.md is one of these)
    case                one recorded testing run. 10 per fault: 70 known-fault
                        cases (IDV 2, 4, 6, 8, 10, 12, 14) and 50 unknown-fault
                        cases (IDV 1, 5, 7, 11, 13).
    accuracy            correct cases / cases, per method and condition.
                        Known: correct = names the true fault. Unknown: correct
                        = answers "no known mechanism fits"; naming any fault is
                        wrong. No answer (model error, unusable reply) is wrong
                        in both conditions.
    95% interval        bootstrap over cases: resample the cases with
                        replacement 2000 times, recompute accuracy, keep the
                        2.5th-97.5th percentiles (`bootstrap_ci`).
    paired table        the same cases under two methods, counted as both
                        right / only the first / only the second / both wrong.
                        agent vs faultlab: what the model adds when both run
                        the same experiments. agent vs llm-alone: what the
                        experiments add for the same model.
    hand-over rate      share of agent cases the scripted investigator finished
                        (model error, or AGENT_CALLS calls used without a
                        verdict). Those answers are not the model's, so the
                        agent's accuracy on the cases it finished itself is
                        reported next to it.
    model calls, refused calls, tokens    per agent case (median, mean, median);
                        total tokens per model method, the basis of the cost.
    new-cause share held  reported, but not evidence: the predictions are
                        checked against the same window the model was shown.

Reported (the CSTR and --split all suites)
    top-1 and top-3 accuracy, with a bootstrap interval
    experiments used per diagnosis
    whether the physics checks ever ruled out the true cause (must be zero)
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from faultlab.knowledge.corpus import Corpus  # noqa: E402
from faultlab.orchestrator import investigate, new_investigation  # noqa: E402
from faultlab.plant import catalog, tep_dictionary  # noqa: E402
from faultlab.plant.backends import LocalPlantSimulator, make_simulator  # noqa: E402
from faultlab.plant.model import DISTURBANCES, normal_runs, simulate  # noqa: E402
from faultlab.science.detect import PCAMonitor, recorded_monitor  # noqa: E402
from faultlab.science.evidence import alarm_step_after, evidence, vector  # noqa: E402
from faultlab.science.abstain import CSTR_ABSTAIN_SIGMA, calibrate_recorded, no_known_fits  # noqa: E402
from faultlab.science.physics import run_checks, screen  # noqa: E402
from faultlab.tools.registry import ToolContext, execute_tool, load_tools  # noqa: E402

FAULTS = [d for d in DISTURBANCES if d != "none"]


# --------------------------------------------------------------------------- #
@dataclass
class Outcome:
    method: str
    truth: str
    predicted: str | None
    ranking: list[str]
    experiments: int
    truth_ruled_out: bool = False
    extra: dict = field(default_factory=dict)   # per-method details (agent: hand-over, calls, tokens)

    @property
    def top1(self) -> bool:
        return self.predicted == self.truth

    @property
    def top3(self) -> bool:
        return self.truth in self.ranking[:3]


@dataclass
class Suite:
    monitor: PCAMonitor
    baseline: pd.DataFrame
    corpus: Corpus = field(default_factory=Corpus)
    plant: str = "cstr"
    simulator: object = None          # the recorded library, for TEP

    @classmethod
    def build(cls, n_normal: int = 30, plant: str = "cstr", split: str | None = None) -> "Suite":
        if plant == "tep":
            sim = make_simulator("tep", split=split)
            monitor, baseline = recorded_monitor(sim)
            return cls(monitor, baseline, Corpus(plant="tep"), "tep", sim)
        runs = normal_runs(n_normal, hours=24.0)
        return cls(PCAMonitor().fit(runs),
                   pd.concat([r.iloc[60:] for r in runs], ignore_index=True))

    @property
    def candidates(self) -> list[str]:
        """Mechanisms the reading list can be cited for. A cause no document
        describes cannot be proposed (invariant 2), so every method, baselines
        included, chooses from the same list. On TEP this drops IDV 16-20."""
        known = getattr(self.simulator, "known", None)
        return [m["id"] for m in catalog.mechanisms(self.plant, known)
                if self.corpus.search(catalog.literature_query(self.plant, m["id"]), k=1)]


def _onset(suite: Suite, observed: pd.DataFrame) -> float:
    """Where every method takes the fault to start: the alarm, or the investigation's
    own fallback. Never the true onset, which a method in the field would not know."""
    alarm = suite.monitor.detect(observed)
    return alarm.onset_hours if alarm.fired else float(observed.index[len(observed) // 3])


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def method_random(suite: Suite, observed, truth, allowed, rng) -> Outcome:
    order = list(allowed)
    rng.shuffle(order)
    return Outcome("random", truth, order[0] if order else None, order, 0)


def case_window(suite: Suite, observed: pd.DataFrame) -> dict:
    """A case's evidence window, at its own alarm (or a third of the way in, if none)."""
    step = alarm_step_after(suite.monitor, observed)
    return evidence(observed, len(observed) // 3 if step is None else step, norm=suite.monitor.norm)


def training_windows(suite: Suite, fault: str) -> list[dict]:
    """Evidence windows of a known fault's training runs, each cut at the run's own
    alarm after its recorded fault start. Runs that never alarm are left out.
    `scripts/train_xgb.py` cuts its training data the same way."""
    out = []
    for r in suite.simulator.runs(fault):
        df = suite.simulator.load(fault, r)
        step = alarm_step_after(suite.monitor, df, not_before_hours=df.attrs["onset_hours"])
        if step is not None:
            out.append(evidence(df, step, norm=suite.monitor.norm))
    return out


def _signature(ev: dict) -> np.ndarray:
    # Relative to normal operation, where a window's spread is 1 sigma, not 0.
    f = ev["features"].copy()
    f["std"] = f["std"] - 1.0
    return f.to_numpy().ravel()


def signature_library(suite: Suite, seeds=(1, 2, 3)) -> dict[str, pd.Series]:
    """Mean shift per mechanism, averaged over a few runs. The library a
    statistics-only method matches against."""
    lib: dict[str, pd.Series] = {}
    if suite.plant == "tep":
        # The evidence window of every training run of each known fault, averaged.
        for f in suite.candidates:
            lib[f] = pd.Series(np.mean([_signature(ev) for ev in training_windows(suite, f)], axis=0))
        return lib
    for f in FAULTS:
        shifts = []
        for s in seeds:
            df = simulate(f, seed=200 + s, hours=24.0, onset_hours=8.0)
            pre = df.loc[4:8].mean()
            post = df.loc[8:14].mean()
            shifts.append((post - pre) / suite.baseline.std().replace(0, 1.0))
        lib[f] = pd.concat(shifts, axis=1).mean(axis=1)
    return lib


def method_nearest_signature(suite: Suite, observed, truth, allowed, rng,
                             library: dict[str, pd.Series]) -> Outcome:
    """Statistics only: match the observed shift against stored signatures.

    This is the family recent zero-shot agents belong to. Note what it cannot
    do: having no model of what each mechanism *would* produce here, it has no
    scale on which "none of these fit" is a possible answer. It always returns
    its nearest neighbour.
    """
    if suite.plant == "tep":
        obs = pd.Series(_signature(case_window(suite, observed)))
    else:
        onset = _onset(suite, observed)
        pre = observed.loc[max(0, onset - 4): onset].mean()
        post = observed.loc[onset: onset + 6].mean()
        obs = (post - pre) / suite.baseline.std().replace(0, 1.0)

    scored = []
    for f in allowed:
        ref = library[f]
        num = float((obs * ref).sum())
        den = float(np.linalg.norm(obs) * np.linalg.norm(ref)) or 1.0
        scored.append((f, num / den))
    scored.sort(key=lambda kv: -kv[1])
    order = [f for f, _ in scored]
    return Outcome("nearest-signature", truth, order[0] if order else None, order, 0)


# --------------------------------------------------------------------------- #
# FaultLab
# --------------------------------------------------------------------------- #
ABSTAIN = "no known mechanism fits"
ABSTAIN_SIGMA = CSTR_ABSTAIN_SIGMA   # a best fit worse than this is not an explanation


def calibrate_tep_abstain(suite: Suite, runs_per_fault: int = 5, quantile: float = 0.95) -> float:
    """The TEP abstain threshold, from training runs only (see science/abstain.py)."""
    faults = list(suite.simulator.known)
    return calibrate_recorded(suite.simulator, suite.monitor, suite.baseline, faults,
                              runs_per_fault=runs_per_fault, quantile=quantile)


def method_faultlab(suite: Suite, observed, truth, allowed, rng,
                    use_physics: bool = True, max_experiments: int = 5,
                    abstain_sigma: float = ABSTAIN_SIGMA) -> Outcome:
    load_tools()
    simulator = suite.simulator if suite.plant == "tep" else \
        LocalPlantSimulator(hours=float(observed.index[-1]), onset_hours=8.0)
    # The case gets the readings only; `truth` is used below, for scoring.
    case = new_investigation(
        observed, suite.monitor, suite.baseline,
        simulator=simulator, corpus=suite.corpus,
    )
    ctx = ToolContext(case=case, actor="agent:investigator")
    call = lambda n, **kw: execute_tool(n, kw, ctx)

    call("run_physics_checks")

    for mech in allowed:
        spec = catalog.mechanism(suite.plant, mech)
        hits = suite.corpus.search(spec["label"], k=2)
        if not hits:
            continue
        call("propose_hypothesis", id=mech, mechanism=spec["label"],
             prediction="simulation should reproduce the observed shift",
             kind=spec["kind"],
             source_id=hits[0].doc_id, quote=hits[0].text[:150])

    truth_ruled_out = False
    if use_physics:
        res = call("screen_hypotheses")
        if res.get("ok"):
            truth_ruled_out = truth in {r["id"] for r in res["data"]["ruled_out"]}
    else:
        case.checks = []          # the ablation: physics switched off
        case.belief.rejected = {}

    from faultlab.orchestrator import _order_by_promise
    for hid in _order_by_promise(case):
        if case.experiments_run >= max_experiments:
            break
        call("run_experiment", hypothesis_id=hid)

    ranking = [h for h, _ in case.belief.ranked()]
    top = ranking[0] if ranking else None

    # Because every hypothesis was simulated, there is a scale on which the best
    # of them can still be bad. If it is, say so instead of naming the nearest
    # neighbour. A signature-matching method has no way to do this.
    if top is not None and no_known_fits(case, abstain_sigma):
        top = ABSTAIN

    name = "faultlab" if use_physics else "faultlab-nophysics"
    return Outcome(name, truth, top, ranking, case.experiments_run, truth_ruled_out)


# --------------------------------------------------------------------------- #
def bootstrap_ci(flags: list[bool], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not flags:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(flags, dtype=float)
    draws = rng.choice(arr, size=(n, len(arr)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def run_tep_suite(runs: int = 10, quick: bool = False) -> tuple[pd.DataFrame, float, list[str]]:
    """Both conditions on the recorded TEP slice, every detectable fault known (`--split all`).
    Returns the rows and the threshold used."""
    suite = Suite.build(plant="tep", split="all")
    library = signature_library(suite)
    threshold = calibrate_tep_abstain(suite, runs_per_fault=2 if quick else 5)
    rng = random.Random(0)
    candidates = suite.candidates
    rows: list[dict] = []
    for condition in ("known", "unseen"):
        for truth in tep_dictionary.SCORED:
            for run in suite.simulator.runs(truth, "test")[: 1 if quick else runs]:
                observed = suite.simulator.load_case(truth, run)
                fired = suite.monitor.detect(observed).fired
                available = [f for f in candidates if f != truth] if condition == "unseen" else list(candidates)
                target = ABSTAIN if condition == "unseen" else truth
                outs = [
                    method_random(suite, observed, truth, available, rng),
                    method_nearest_signature(suite, observed, truth, available, rng, library),
                    method_faultlab(suite, observed, truth, available, rng, use_physics=False,
                                    abstain_sigma=threshold),
                    method_faultlab(suite, observed, truth, available, rng, use_physics=True,
                                    abstain_sigma=threshold),
                ]
                for o in outs:
                    rows.append({
                        "condition": condition, "method": o.method, "truth": truth, "run": run,
                        "alarm": fired, "predicted": o.predicted, "correct": o.predicted == target,
                        "top3": (truth in o.ranking[:3]) if condition == "known" else None,
                        "experiments": o.experiments, "truth_ruled_out": o.truth_ruled_out,
                        "undetectable": truth in tep_dictionary.UNDETECTABLE,
                    })
    return pd.DataFrame(rows), threshold, candidates


# --------------------------------------------------------------------------- #
# TEP, even split: known faults versus faults never seen
# --------------------------------------------------------------------------- #
MODELS = Path(__file__).resolve().parents[1] / "models"
RESULTS = Path(__file__).resolve().parents[1] / "results"


def load_xgboost(known: list[str], monitor=None):
    """The optional supervised baseline: (predict, None), or (None, why it is skipped).

    Expects models/xgb_even.json, trained by scripts/train_xgb.py on evidence
    windows of known-fault training runs, and models/features.py with
    `features(df, monitor) -> 1-D array`, which cuts the case's window the same
    way. Classes are `features.CLASSES` if defined, else the known faults in
    order. It always names a known fault: a classifier has no way to say "none
    of these".
    """
    model_path, feat_path = MODELS / "xgb_even.json", MODELS / "features.py"
    if not model_path.exists():
        return None, f"{model_path.relative_to(MODELS.parent).as_posix()} not found"
    if not feat_path.exists():
        return None, f"{feat_path.relative_to(MODELS.parent).as_posix()} not found"
    try:
        import importlib.util

        import xgboost
        spec = importlib.util.spec_from_file_location("faultlab_models_features", feat_path)
        feats = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(feats)
        clf = xgboost.XGBClassifier()
        clf.load_model(str(model_path))
        classes = list(getattr(feats, "CLASSES", known))
    except Exception as exc:  # noqa: BLE001 - a missing optional baseline is reported, not fatal
        return None, f"could not load it: {type(exc).__name__}: {exc}"

    def predict(observed) -> str:
        x = np.asarray(feats.features(observed, monitor), dtype=float).reshape(1, -1)
        return classes[int(np.asarray(clf.predict(x)).ravel()[0])]

    def rank(observed) -> list[tuple[str, float]]:
        # The same ranking the agent's classify tool hands the model, so llm+xgb sees what it sees.
        x = np.asarray(feats.features(observed, monitor), dtype=float).reshape(1, -1)
        p = np.asarray(clf.predict_proba(x)).ravel()
        return sorted(zip(classes, (float(q) for q in p)), key=lambda r: -r[1])
    predict.rank = rank
    return predict, None


LLM_SYSTEM = ("You diagnose faults on the Tennessee Eastman plant from sensor data. You may name "
              "only one of the listed known faults, or say none of them fits. Answer with JSON only.")

# The same per-reply limit as the agent's, taken from the agent loop so the two
# cannot drift apart. Models that think before answering spend the limit on thinking
# first: at 200 tokens claude-haiku-5-5 returned an empty reply on 105 of 120 cases,
# which scored as "no answer" rather than as a judgement.
from faultlab.orchestrator import MAX_TOKENS_PER_CALL as LLM_REPLY_TOKENS


def method_llm(suite: Suite, observed, truth, allowed, provider, xgb=None) -> Outcome:
    """The model alone: the case's evidence window and the known faults, no experiments.

    It sees the same hour of data as every other method: the alarm's top readings
    described by their window features. "none" counts as "nothing known fits";
    an unusable reply counts as no answer, which is wrong in both conditions.
    """
    alarm = suite.monitor.detect(observed)
    feats = case_window(suite, observed)["features"]
    keys = [k for k, _ in alarm.top_variables(8)] if alarm.fired else list(feats.index[:8])
    readings = "\n".join(
        f"- {k} ({tep_dictionary.VARIABLES[k].label}, {tep_dictionary.VARIABLES[k].unit}): mean "
        f"{feats.at[k, 'mean']:+.1f}, spread {feats.at[k, 'std']:.1f}x, slope {feats.at[k, 'slope']:+.1f}/h, "
        f"change {feats.at[k, 'delta']:+.1f}" for k in keys)
    faults = "\n".join(f"- {f}: {catalog.mechanism('tep', f)['label']} "
                       f"({catalog.mechanism('tep', f)['type']})" for f in allowed)
    prompt = (f"{tep_dictionary.PLANT_DESCRIPTION}\nKnown faults:\n{faults}\n\n"
              "The readings that moved most, over the hour around the alarm (in standard "
              f"deviations of normal operation):\n{readings}\n\n")
    name = "llm-alone"
    if xgb is not None:
        # llm+xgb: everything llm-alone sees plus the classifier's ranking, worded as the agent's
        # classify tool words it. The only thing it then lacks against faultlab is the experiment.
        name = "llm+xgb"
        ranking = "\n".join(f"- {f}: {q:.2f}" for f, q in xgb.rank(observed))
        prompt += ("A classifier's ranking of the known faults for this same hour (trained on the "
                   "known faults' training runs only; it always names a known fault and cannot say "
                   f"none fits):\n{ranking}\n\n"
                   'Reply with JSON only: {"reasoning": two or three sentences, "answer": one fault '
                   'id from the list, or "none"}.')
    else:
        prompt += 'Reply with JSON only: {"answer": one fault id from the list, or "none"}.'
    reply = provider.complete(prompt, system=LLM_SYSTEM, max_tokens=LLM_REPLY_TOKENS, temperature=0.0)
    raw = reply.json()
    answer = raw.get("answer") if isinstance(raw, dict) else None
    answer = answer.strip().lower().replace(" ", "") if isinstance(answer, str) else None
    predicted = ABSTAIN if answer == "none" else (answer if answer in allowed else None)
    extra = {"tokens": int(reply.tokens or 0)}
    if xgb is not None and isinstance(raw, dict):
        extra["reasoning"] = str(raw.get("reasoning", ""))[:600]
    return Outcome(name, truth, predicted, [predicted] if predicted else [], 0, extra=extra)


# Tool calls the agent gets per case in the evaluation. 8 is the fewest that reach either
# verdict with the alarm read first: get_alarm, list_mechanisms, search_literature, two
# proposals and two experiments leave the 8th for conclude or declare_unknown (which
# needs at least two tested faults). The product loop's own limit is
# orchestrator.MAX_TOOL_CALLS (14).
AGENT_CALLS = 8


def method_agent(suite: Suite, observed, truth, allowed, provider, abstain_sigma: float) -> Outcome:
    """The plan-then-test agent (`orchestrator.investigate_plan_then_test`), scored like the rest.

    The case holds the readings only, never `truth`. The answer is code's verdict:
    the tested fault it concluded, or "no known mechanism fits". A model failure
    before the verdict hands the case to the scripted investigator; such answers
    are flagged in `extra["handed_over"]` and reported separately.
    """
    load_tools()
    from faultlab.orchestrator import investigate_plan_then_test
    case = new_investigation(observed, suite.monitor, suite.baseline,
                             simulator=suite.simulator, corpus=suite.corpus)
    case.abstain_sigma = abstain_sigma
    investigate_plan_then_test(case, ToolContext(case=case, actor="agent:investigator"), provider)
    predicted = case.conclusion["hypothesis_id"] if case.conclusion else ABSTAIN if case.unknown else None
    model_steps = [st for st in case.agent_steps if st.get("by") == "model"]
    test = (case.new_cause or {}).get("test") or {}
    extra = {"handed_over": bool(case.fallback), "calls": len(model_steps),
             "refused": sum(not st["ok"] for st in model_steps), "tokens": int(case.tokens),
             "new_cause_share_held": test.get("share_held")}
    return Outcome("agent", truth, predicted, [h for h, _ in case.belief.ranked()],
                   case.experiments_run, extra=extra)


def method_agent_stepwise(suite: Suite, observed, truth, allowed, provider, abstain_sigma: float,
                          max_calls: int = AGENT_CALLS) -> Outcome:
    """The model-driven loop (`orchestrator.investigate_with_agent`), scored like the rest.

    The case holds the readings only, never `truth`. The recorded library serves
    known faults only, so an unknown fault can be neither listed (`list_mechanisms`)
    nor tested. The answer is the agent's conclusion, "no known mechanism fits" if
    it declared that, or no answer (wrong in both conditions).

    A model error, or `max_calls` calls without finishing, hands the case to the scripted
    investigator; such answers are not the model's, so they are flagged in
    `extra["handed_over"]` and reported separately.
    """
    load_tools()
    from faultlab.orchestrator import investigate_with_agent
    case = new_investigation(observed, suite.monitor, suite.baseline,
                             simulator=suite.simulator, corpus=suite.corpus)
    case.abstain_sigma = abstain_sigma
    investigate_with_agent(case, ToolContext(case=case, actor="agent:investigator"), provider,
                           max_calls=max_calls)
    if case.conclusion:
        predicted = case.conclusion["hypothesis_id"]
    elif case.unknown:
        predicted = ABSTAIN
    else:
        predicted = None
    test = (case.new_cause or {}).get("test") or {}
    extra = {"handed_over": bool(case.fallback), "calls": len(case.agent_steps),
             "refused": sum(not st["ok"] for st in case.agent_steps), "tokens": int(case.tokens),
             "new_cause_share_held": test.get("share_held")}
    return Outcome("agent (stepwise)", truth, predicted, [h for h, _ in case.belief.ranked()],
                   case.experiments_run, extra=extra)


def paired(df: pd.DataFrame, a: str, b: str, title: str) -> list[str]:
    """Two methods on the same cases: where they agree and where one alone is right."""
    key = ["condition", "truth", "run"]
    x = df[df["method"] == a].set_index(key)["correct"]
    y = df[df["method"] == b].set_index(key)["correct"]
    if x.empty or y.empty:
        return []
    j = pd.concat([x.rename("a"), y.rename("b")], axis=1, join="inner")
    out = ["", f"{title}:", "", f"| condition | both right | only {a} | only {b} | both wrong |",
           "|---|---|---|---|---|"]
    for cond in ("known", "unknown"):
        g = j.loc[cond] if cond in j.index.get_level_values(0) else j.iloc[0:0]
        cnt = lambda u, v: int(((g["a"] == u) & (g["b"] == v)).sum())
        out.append(f"| {cond} | {cnt(True, True)} | {cnt(True, False)} | {cnt(False, True)} | "
                   f"{cnt(False, False)} |")
    return out


def agent_comparison(df: pd.DataFrame) -> list[str]:
    """What the model adds on top of the scripted loop (same experiments, fixed order),
    and what experiments add to the model (llm-alone: the same model, one call, none run)."""
    return (paired(df, "agent", "faultlab", "Same cases, agent vs the scripted investigator "
                                            "(both run experiments on the same library)")
            + paired(df, "agent", "llm-alone", "Same cases, agent (with experiments) vs llm-alone "
                                               "(same model, no experiments)"))


def agent_notes(df: pd.DataFrame) -> list[str]:
    """How much of the agent's score is the model's own: hand-overs, refusals, tokens."""
    out: list[str] = agent_comparison(df)
    if "x_tokens" in df:
        tok = df.groupby("method")["x_tokens"].sum()
        tok = tok[tok > 0]
        if len(tok):
            out += ["", "Total tokens: " + "; ".join(f"{m} {int(t):,}" for m, t in tok.items()) + "."]
    a = df[df["method"] == "agent"]
    if a.empty:
        return out
    own = a[~a["x_handed_over"].astype(bool)]
    out += ["", f"Agent: handed over to the scripted investigator in {a['x_handed_over'].mean():.0%} of "
               f"cases; accuracy on the cases it finished itself "
               f"{format(own['correct'].mean(), '.0%') if len(own) else 'n/a'} "
               f"(n={len(own)}). Median {a['x_calls'].median():.0f} model calls, "
               f"{a['x_refused'].mean():.1f} refused per case, median {a['x_tokens'].median():.0f} tokens."]
    held = a["x_new_cause_share_held"].dropna()
    if len(held):
        out.append(f"Agent proposed a new cause in {len(held)} cases; {held.mean():.0%} of its predictions "
                   "held. Not evidence: they are checked against the same window the model was shown.")
    return out


def run_even_suite(runs: int = 10, quick: bool = False, workers: int = 8,
                   stepwise_agent: bool = False, llm_only: bool = False) -> tuple[pd.DataFrame, dict]:
    """Known and unknown conditions on the even split. Returns rows and run notes.

    Cases run on `workers` threads: almost all the time is spent waiting for the
    model, and cases share nothing they write (each has its own Investigation and
    ToolContext; the recorded-run and reply caches are keyed per file). Rows come
    back in case order whatever the thread timing, and the random baseline is
    seeded per case, so a rerun gives the same table.
    """
    suite = Suite.build(plant="tep", split="even")
    known = list(suite.simulator.known)
    library = signature_library(suite)
    threshold = calibrate_tep_abstain(suite, runs_per_fault=2 if quick else 5)
    xgb, xgb_skip = load_xgboost(known, suite.monitor)
    from faultlab.llm.provider import make_provider
    provider = make_provider()
    llm_skip = "no model connected (set FAULTLAB_LLM, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL)" \
        if provider.name == "offline" else None
    candidates = suite.candidates
    cases = [(condition, truth, run)
             for condition, faults in (("known", known), ("unknown", list(tep_dictionary.UNKNOWN_FAULTS)))
             for truth in faults
             for run in suite.simulator.runs(truth, "test")[: 1 if quick else runs]]

    def one(case: tuple) -> list[dict]:
        condition, truth, run = case
        rng = random.Random(f"{truth}-{run}")       # per case: independent of thread order
        observed = suite.simulator.load_case(truth, run)
        fired = suite.monitor.detect(observed).fired
        target = truth if condition == "known" else ABSTAIN
        outs = [
            method_random(suite, observed, truth, candidates, rng),
            method_nearest_signature(suite, observed, truth, candidates, rng, library),
            method_faultlab(suite, observed, truth, candidates, rng, abstain_sigma=threshold),
        ]
        if llm_skip is None:
            outs.append(method_llm(suite, observed, truth, candidates, provider))
            if xgb is not None:
                outs.append(method_llm(suite, observed, truth, candidates, provider, xgb=xgb))
            if not llm_only:
                outs.append(method_agent(suite, observed, truth, candidates, provider, threshold))
            if stepwise_agent and not llm_only:
                outs.append(method_agent_stepwise(suite, observed, truth, candidates, provider, threshold))
        if xgb is not None:
            outs.append(Outcome("xgboost", truth, xgb(observed), [], 0))
        return [{
            "condition": condition, "method": o.method, "truth": truth, "run": run,
            "alarm": fired, "predicted": o.predicted, "correct": o.predicted == target,
            "experiments": o.experiments,
            "truth_ruled_out": o.truth_ruled_out and condition == "known",
            **{f"x_{k}": v for k, v in o.extra.items()},
        } for o in outs]

    load_tools()                                    # register tools once, before any thread
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = [r for case_rows in pool.map(one, cases) for r in case_rows]
    import os
    notes = {"model": os.environ.get("LLM_MODEL") if llm_skip is None else None,
             "threshold": threshold, "candidates": candidates, "xgboost_skipped": xgb_skip,
             "llm_skipped": llm_skip, "quick": quick, "workers": workers, "stepwise_agent": stepwise_agent}
    return pd.DataFrame(rows), notes


def summarise_even(df: pd.DataFrame, notes: dict) -> str:
    known = ", ".join(f.replace("idv", "") for f in tep_dictionary.KNOWN_FAULTS)
    unknown = ", ".join(f.replace("idv", "") for f in tep_dictionary.UNKNOWN_FAULTS)
    out = ["## TEP even split: known faults vs faults never seen", "",
           f"- Known (the agent learns from their training runs): IDV {known}.",
           f"- Unknown (never opened while learning): IDV {unknown}. Correct = \"{ABSTAIN}\".",
           "- Cases are recorded testing runs; each faultlab \"experiment\" is a comparison "
           "against recorded training runs of a known fault, not a fresh simulation.",
           "- Every method judges the same evidence window: 5 samples before the alarm to 14 "
           "after (1 h), each run cut at its own dynamic-PCA alarm.",
           f"- Abstain threshold {notes['threshold']:.2f} sigma, calibrated on training runs of "
           "known faults only.",
           "- Accuracy = correct cases / cases (known: names the true fault; unknown: says "
           "nothing known fits; no answer is wrong). 95% bootstrap interval over cases, "
           "n = cases per cell."
           + ("  QUICK RUN: one testing run per fault." if notes["quick"] else ""),
           *([f"- Model rows: {notes['model']}, temperature 0. llm-alone: one call. agent: plan-then-test, "
              "at most 3 calls (the model proposes five known faults, code tests the top three and decides)"
              + (f"; agent (stepwise): {AGENT_CALLS} tool calls" if notes.get("stepwise_agent") else "")
              + "."] if notes.get("model") else []), "",
           "| method | known: names the fault | unknown: nothing known fits |",
           "|---|---|---|"]
    for method in df["method"].unique():
        cells = []
        for condition in ("known", "unknown"):
            m = df[(df["method"] == method) & (df["condition"] == condition)]
            lo, hi = bootstrap_ci(list(m["correct"]))
            cells.append(f"{m['correct'].mean():.0%} [{lo:.0%}-{hi:.0%}] (n={len(m)})")
        out.append(f"| {method} | {cells[0]} | {cells[1]} |")
    for m in ("llm", "xgboost"):
        if notes.get(f"{m}_skipped"):
            label = "llm-alone and agent rows" if m == "llm" else "xgboost row"
            out += ["", f"{label} skipped: {notes[f'{m}_skipped']}."]
    out += agent_notes(df)
    fl = df[df["method"] == "faultlab"]
    k = fl[fl["condition"] == "known"]
    out += ["", f"Alarm fired in {fl['alarm'].mean():.0%} of cases. Physics checks ruled out the "
            f"true cause in {int(k['truth_ruled_out'].sum())} of {len(k)} known cases (must be 0).",
            "", "faultlab per fault: " + "; ".join(
                f"{t.replace('idv', 'IDV ')} {g['correct'].mean():.0%}"
                + (f" (often said {g[~g['correct']]['predicted'].mode().iat[0]})" if (~g["correct"]).any() else "")
                for t, g in fl.groupby("truth", sort=False)), ""]
    return "\n".join(out)


def summarise_tep(df: pd.DataFrame, threshold: float, candidates: list[str]) -> str:
    out = ["", "=" * 74, "FAULTLAB EVALUATION - TENNESSEE EASTMAN (recorded, Rieth et al. 2017)", "=" * 74,
           "Each experiment = a comparison against recorded training runs of that fault,",
           "not a fresh simulation. Observations are recorded testing runs.",
           f"Abstain threshold {threshold:.2f} sigma, calibrated on training runs only.",
           f"Candidates for every method: {', '.join(c.replace('idv', '') for c in candidates)} "
           "(IDV 16-20: no document describes them).",
           "Hypotheses tested in order of literature support (prior from the corpus)."]
    groups = [("IDV 1-15 except 3, 9, 15", df[~df["undetectable"]]),
              ("IDV 3, 9, 15 (nearly undetectable)", df[df["undetectable"]])]
    titles = {
        "known": "CONDITION 1 - every mechanism available. Correct = names the true cause.",
        "unseen": "CONDITION 2 - true mechanism withheld. Correct = reports that nothing known fits.",
    }
    for gname, g in groups:
        if g.empty:
            continue
        fl = g[g["method"] == "faultlab"]
        n = len(fl) // 2
        out += ["", f"### {gname}: {n} cases per condition, alarm fired in "
                    f"{fl[fl['condition'] == 'known']['alarm'].mean():.0%}"]
        for condition in ("known", "unseen"):
            sub = g[g["condition"] == condition]
            out += ["", titles[condition], "-" * 74, f"  {'method':24}{'correct':>18}{'experiments':>14}"]
            for method, m in sub.groupby("method", sort=False):
                lo, hi = bootstrap_ci(list(m["correct"]))
                out.append(f"  {method:24}{m['correct'].mean():>8.0%} [{lo:.0%}-{hi:.0%}]"
                           f"{m['experiments'].mean():>14.1f}")
            if condition == "known":
                k = sub[sub["method"] == "faultlab"]
                out.append(f"  {'faultlab (true cause in top 3)':24}{k['top3'].mean():>8.0%}")
    fl = df[df["method"] == "faultlab"]
    out += ["", "-" * 74,
            f"Physics checks ruled out the true cause in {int(fl['truth_ruled_out'].sum())} of {len(fl)} "
            "cases   (must be 0)", "", "Per fault, condition 1 (faultlab):"]
    known = fl[fl["condition"] == "known"]
    for truth in tep_dictionary.SCORED:
        g = known[known["truth"] == truth]
        if g.empty:
            continue
        wrong = g[~g["correct"]]["predicted"].mode()
        note = f"   confused with {wrong.iat[0]}" if len(wrong) else ""
        out.append(f"  {truth:8}{g['correct'].mean():>6.0%}{note}")
    out.append("")
    return "\n".join(out)


def run_suite(seeds: int = 3, quick: bool = False) -> pd.DataFrame:
    """Two conditions.

    known   every mechanism is available. Can it find the right one, and in how
            few experiments?
    unseen  the true mechanism is withheld from the catalogue, the way a fault
            nobody has written up is withheld from reality. The right answer is
            now "no known mechanism fits". Naming one confidently is the failure
            mode this condition is built to expose.
    """
    suite = Suite.build(n_normal=12 if quick else 30)
    library = signature_library(suite)
    rng = random.Random(0)
    faults = FAULTS[:3] if quick else FAULTS
    rows: list[dict] = []

    for condition in ("known", "unseen"):
        for truth in faults:
            for s in range(seeds):
                # Vary strength and noise so the cases are not all textbook.
                mag = 0.7 + 0.5 * ((s * 37) % 7) / 6.0
                observed = simulate(truth, seed=500 + s, hours=24.0,
                                    onset_hours=8.0, magnitude=mag)
                available = [f for f in faults if f != truth] if condition == "unseen" else list(faults)
                target = ABSTAIN if condition == "unseen" else truth

                outs = [
                    method_random(suite, observed, truth, available, rng),
                    method_nearest_signature(suite, observed, truth, available, rng, library),
                    method_faultlab(suite, observed, truth, available, rng, use_physics=False),
                    method_faultlab(suite, observed, truth, available, rng, use_physics=True),
                ]
                for o in outs:
                    rows.append({
                        "condition": condition,
                        "method": o.method,
                        "truth": truth,
                        "magnitude": round(mag, 2),
                        "predicted": o.predicted,
                        "correct": o.predicted == target,
                        "top3": (truth in o.ranking[:3]) if condition == "known" else None,
                        "experiments": o.experiments,
                        "truth_ruled_out": o.truth_ruled_out,
                    })
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> str:
    out = ["", "=" * 74, "FAULTLAB EVALUATION", "=" * 74]
    n_cases = len(df[df["method"] == "faultlab"]) // 2
    out.append(f"{n_cases} cases per condition, strengths 0.7x to 1.2x of catalogue size.")

    titles = {
        "known": "CONDITION 1 - every mechanism available. Correct = names the true cause.",
        "unseen": "CONDITION 2 - true mechanism withheld. Correct = reports that nothing known fits.",
    }
    for condition in ("known", "unseen"):
        sub = df[df["condition"] == condition]
        if sub.empty:
            continue
        out += ["", titles[condition], "-" * 74,
                f"  {'method':24}{'correct':>18}{'experiments':>14}"]
        for method, g in sub.groupby("method", sort=False):
            lo, hi = bootstrap_ci(list(g["correct"]))
            out.append(f"  {method:24}{g['correct'].mean():>8.0%} [{lo:.0%}-{hi:.0%}]"
                       f"{g['experiments'].mean():>14.1f}")
        if condition == "known":
            fl = sub[sub["method"] == "faultlab"]
            out.append(f"  {'faultlab (true cause in top 3)':24}{fl['top3'].mean():>8.0%}")

    fl = df[df["method"] == "faultlab"]
    out += ["", "-" * 74,
            f"Physics checks ruled out the true cause in "
            f"{int(fl['truth_ruled_out'].sum())} of {len(fl)} cases   (must be 0)"]

    known = fl[fl["condition"] == "known"]
    out += ["", "Per fault, condition 1:"]
    for truth, g in known.groupby("truth"):
        wrong = g[~g["correct"]]["predicted"].mode()
        note = f"   confused with {wrong.iat[0]}" if len(wrong) else ""
        out.append(f"  {truth:30}{g['correct'].mean():>6.0%}{note}")
    out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# The plan-then-test agent, next to the scripted investigator, on the same cases.
# --------------------------------------------------------------------------- #
def method_top3_agent(suite: Suite, observed, truth, provider, second_round: bool = False) -> dict:
    """investigate(mode="agent") on one case: the verdict, and what the model cost."""
    case = investigate(observed, suite.monitor, suite.baseline, mode="agent", provider=provider,
                       simulator=suite.simulator, corpus=suite.corpus, second_round=second_round)
    predicted = case.conclusion["hypothesis_id"] if case.conclusion else ABSTAIN if case.unknown else None
    model_steps = [s for s in case.agent_steps if s.get("by") == "model"]
    return {"predicted": predicted, "handed_over": bool(case.fallback), "fallback": case.fallback or "",
            "tokens": case.tokens, "model_calls": len(model_steps),
            "tested": sum(h["status"] == "tested" for h in case.plan),
            "quote_fallbacks": sum(h.get("quote_source") == "retrieved" for h in case.plan if h["added"] == "model"),
            "model_proposals": sum(h["added"] == "model" for h in case.plan),
            "truth_ruled_out": any(h["id"] == truth and h["ruled_out"] for h in case.plan)}


def run_agent_suite(runs: int = 3, second_round: bool = False) -> tuple[pd.DataFrame, dict]:
    """Known and unknown faults of the even split, the first `runs` testing runs of each:
    the scripted investigator (as in even_split.md) and the top-3 agent on the same cases."""
    from faultlab.llm.provider import case_cache, case_name, make_provider, model_label

    first = make_provider()
    if first.name == "offline":
        raise SystemExit("No model is configured (.env): the agent rows need one. Nothing was run.")
    suite = Suite.build(plant="tep", split="even")
    threshold = calibrate_tep_abstain(suite)
    rng = random.Random(0)
    agent_name = "faultlab (top-3 agent" + (", second round)" if second_round else ")")
    rows: list[dict] = []
    for condition, faults in (("known", list(suite.simulator.known)), ("unknown", list(tep_dictionary.UNKNOWN_FAULTS))):
        for truth in faults:
            for run in suite.simulator.runs(truth, "test")[:runs]:
                observed = suite.simulator.load_case(truth, run)
                target = truth if condition == "known" else ABSTAIN
                o = method_faultlab(suite, observed, truth, suite.candidates, rng, abstain_sigma=threshold)
                rows.append({"condition": condition, "method": "faultlab (scripted)", "truth": truth, "run": run,
                             "predicted": o.predicted, "correct": o.predicted == target,
                             "truth_ruled_out": o.truth_ruled_out and condition == "known"})
                provider = case_cache(make_provider(), case_name("tep", truth, run))
                a = method_top3_agent(suite, observed, truth, provider, second_round=second_round)
                rows.append({"condition": condition, "method": agent_name, "truth": truth, "run": run,
                             "correct": a["predicted"] == target, **a,
                             "truth_ruled_out": a["truth_ruled_out"] and condition == "known"})
                print(f"{truth} run {run}: scripted {o.predicted}  agent {a['predicted']}"
                      f"{'  HANDED OVER: ' + a['fallback'] if a['handed_over'] else ''}", flush=True)
    return pd.DataFrame(rows), {"threshold": threshold, "model": model_label(first), "runs": runs,
                                "second_round": second_round}


def summarise_agent(df: pd.DataFrame, notes: dict) -> str:
    out = [f"## TEP even split: the top-3 agent ({notes['model']}) vs the scripted investigator", "",
           f"- The first {notes['runs']} testing runs of each fault: known IDV "
           + ", ".join(f.replace("idv", "") for f in tep_dictionary.KNOWN_FAULTS) + "; unknown IDV "
           + ", ".join(f.replace("idv", "") for f in tep_dictionary.UNKNOWN_FAULTS)
           + f" (correct = \"{ABSTAIN}\").",
           f"- Same cases, same evidence window, same abstain cutoff ({notes['threshold']:.2f} sigma, "
           "calibrated on training runs only), same physics checks. Code decides every verdict.",
           "- Agent: the model proposes 5 known faults, code ranks them (orchestrator.PLAN_WEIGHTS) and "
           "tests the top 3" + (", then the other 2 if all 3 fail (SECOND_ROUND on)." if notes["second_round"]
                                else " (SECOND_ROUND off)."),
           "- A hand-over is a case the scripted investigator finished after a model failure; its verdict "
           "counts. Accuracy by run, 95% bootstrap interval.", "",
           "| method | known: names the fault | unknown: nothing known fits |", "|---|---|---|"]
    for method in df["method"].unique():
        cells = []
        for condition in ("known", "unknown"):
            m = df[(df["method"] == method) & (df["condition"] == condition)]
            lo, hi = bootstrap_ci(list(m["correct"]))
            cells.append(f"{m['correct'].mean():.0%} [{lo:.0%}-{hi:.0%}] (n={len(m)})")
        out.append(f"| {method} | {cells[0]} | {cells[1]} |")
    ag = df[df["method"].str.startswith("faultlab (top-3")]
    n = len(ag)
    out += ["", f"Agent, per case: hand-overs {int(ag['handed_over'].sum())} of {n}; "
            f"model calls {ag['model_calls'].mean():.1f}; tokens {ag['tokens'].mean():.0f}; "
            f"hypotheses tested {ag['tested'].mean():.1f}; model quotes that failed to verify and fell back to "
            f"a retrieved passage {int(ag['quote_fallbacks'].sum())} of {int(ag['model_proposals'].sum())}.",
            f"Physics ruled out the true cause in {int(df['truth_ruled_out'].sum())} known cases (must be 0)."]
    hand = ag[ag["handed_over"]]
    if len(hand):
        out += ["", "Hand-overs: " + "; ".join(f"{r.truth} run {r.run}: {r.fallback}" for r in hand.itertuples())]
    for method, g in df.groupby("method", sort=False):
        out += ["", f"{method} per fault: " + "; ".join(
            f"{t.replace('idv', 'IDV ')} {h['correct'].mean():.0%}"
            + (f" (said {', '.join(map(str, h[~h['correct']]['predicted']))})" if (~h["correct"]).any() else "")
            for t, h in g.groupby("truth", sort=False))]
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--csv", default="", help="write the raw results here")
    ap.add_argument("--plant", choices=["local", "tep"], default="local")
    ap.add_argument("--runs", type=int, default=10, help="tep: testing runs per fault (max 10)")
    ap.add_argument("--split", choices=sorted(tep_dictionary.SPLITS), default=tep_dictionary.DEFAULT_SPLIT,
                    help="tep: which faults the agent knows (see tep_dictionary.SPLITS)")
    ap.add_argument("--agent", action="store_true",
                    help="tep: the top-3 agent (model from .env) vs scripted; costs model calls")
    ap.add_argument("--agent-runs", type=int, default=3, help="with --agent: testing runs per fault")
    ap.add_argument("--second-round", action="store_true", help="with --agent: SECOND_ROUND on")
    ap.add_argument("--workers", type=int, default=8,
                    help="tep even split: cases run in parallel (the model calls dominate)")
    ap.add_argument("--llm-only", action="store_true",
                    help="tep even split: skip the agent row (faster; llm-alone and llm+xgb still run)")
    ap.add_argument("--stepwise-agent", action="store_true",
                    help="tep even split: also score the step-by-step agent (expensive: ~40k tokens a case)")
    args = ap.parse_args()

    if args.agent:
        df, notes = run_agent_suite(runs=args.agent_runs, second_round=args.second_round)
        text = summarise_agent(df, notes)
        print(text)
        out = RESULTS / ("top3_agent_second_round.md" if args.second_round else "top3_agent.md")
        RESULTS.mkdir(exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"table -> {out.relative_to(RESULTS.parent)}")
    elif args.plant == "tep" and args.split == "even":
        df, notes = run_even_suite(runs=args.runs, quick=args.quick, workers=args.workers,
                                   stepwise_agent=args.stepwise_agent, llm_only=args.llm_only)
        text = summarise_even(df, notes)
        print(text)
        if not args.quick:
            # --llm-only leaves out the agent row, so it gets its own file rather than overwriting the full table.
            out = RESULTS / ("llm_xgb.md" if args.llm_only else "even_split.md")
            RESULTS.mkdir(exist_ok=True)
            out.write_text(text, encoding="utf-8")
            print(f"table -> {out.relative_to(RESULTS.parent)}")
    elif args.plant == "tep":
        df, threshold, candidates = run_tep_suite(runs=args.runs, quick=args.quick)
        print(summarise_tep(df, threshold, candidates))
    else:
        df = run_suite(seeds=args.seeds, quick=args.quick)
        print(summarise(df))
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"raw results -> {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
