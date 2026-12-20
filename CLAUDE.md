# Working on FaultLab

Notes for Claude Code. Read this before changing anything.

## What the project is

An AI scientist for a chemical plant: propose causes from the literature, test
each by simulation, design the experiment that separates the survivors,
conclude. The point is **hypothesis testing by experiment**, not classification.
If a change makes the system better at recognising faults it has seen while
worse at saying "I don't know" to a fault it hasn't, it is the wrong change.

## The invariants

These are load-bearing. Do not relax them for convenience.

1. **No conclusion without an experiment.** `tools/analysis.py:conclude` refuses
   a hypothesis that has not been through `run_experiment`.
2. **No hypothesis without a runnable mechanism and a verified quote.**
   `tools/knowledge.py:propose_hypothesis`.
3. **No plant change without operator approval.** The gate is in
   `tools/registry.py:execute_tool` and nowhere else. Never add a second path.
4. **The physics checks outrank the model.** They must never rule out the true
   cause; `src/tests/test_faultlab.py::test_physics_never_rules_out_the_truth`
   enforces this across every mechanism, and
   `src/tests/test_tep.py::test_tep_physics_never_rules_out_the_truth` across every
   committed TEP testing run of IDV 1-15. If you add a check, add it there too.
   If a check fails that test, drop the check; never loosen the test. Checks are
   per plant (`physics.CHECKS_BY_PLANT`): never run one plant's checks on
   another's columns.
5. **It runs with no API key and no network.** The scripted investigator is the
   control condition the evaluation measures the model against, not a fallback
   to be dropped.

## Commands

```bash
python src/scripts/investigate.py --list
python src/scripts/investigate.py --fault reactor_fouling
python -m pytest tests -q                 # ~5 s, run before every commit
python src/evals/run.py --quick               # ~1 min
python src/evals/run.py --seeds 4             # the full suite, several minutes
python src/scripts/investigate.py --plant tep --fault idv4 --run 3
python src/evals/run.py --plant tep --quick   # even split; without --quick ~5 min
python src/evals/run.py --plant tep --split all   # the suite from before the split
python src/scripts/check_monitor.py --plant tep   # static vs dynamic alarm; rewrites models/
python src/scripts/train_xgb.py                   # optional xgboost baseline -> src/models/xgb_even.json
python src/scripts/check_llm.py                   # is a model connected? never prints .env
python src/scripts/check_demos.py                 # picks the web demo runs -> src/results/demo_check.md, demo_cache/
python src/scripts/preflight_demo.py --record     # the 3 web demos live, twice each (Agent mode); re-records demo_cache/
python src/scripts/preflight_demo.py --mode stepwise   # same, the step-by-step agent -> results/preflight_stepwise.md
python src/scripts/investigate.py --plant tep --fault idv4 --run 1 --mode agent      # plan-then-test
python src/scripts/investigate.py --plant tep --fault idv4 --run 1 --mode stepwise   # tool by tool
python src/evals/run.py --agent                  # top-3 agent vs scripted, 3 runs/fault -> results/top3_agent.md
python src/evals/run.py --agent --second-round   # ... with SECOND_ROUND on
python src/scripts/fetch_tep.py --raw-dir D:/faultlab-data/raw   # rebuild data/tep
python src/app/web/server.py                  # the browser interface, http://127.0.0.1:8600
streamlit run src/app/operator.py             # the Streamlit operator screen
```

## Two plants

`cstr` (CLI: `--plant local`) is simulated; `tep` is the recorded Rieth et al.
(2017) data in `src/data/tep/`. The plant is read off the simulator
(`simulator.plant`) and carried on `Investigation.plant`; tools ask
`plant/catalog.py` for mechanisms and descriptions. On the recorded backend
(`simulator.recorded`) an experiment is a comparison against recorded runs,
never a simulation, and every output must say so.

## Where things live

| Want to change | File |
|---|---|
| plant physics, a new disturbance | `src/faultlab/plant/model.py` |
| what a measurement means | `src/faultlab/plant/dictionary.py`, `tep_dictionary.py` |
| which plant, its mechanisms | `src/faultlab/plant/catalog.py` |
| which TEP faults the agent knows (`KNOWN_FAULTS`, `SPLITS`) | `src/faultlab/plant/tep_dictionary.py` |
| recorded TEP runs, `tep2py` stub | `src/faultlab/plant/backends.py` |
| refetch / re-slice TEP data | `src/scripts/fetch_tep.py` |
| the alarm (dynamic PCA, fit 1-40 / limits 41-50) | `src/faultlab/science/detect.py`, `src/scripts/check_monitor.py` |
| the one-hour evidence window every method judges | `src/faultlab/science/evidence.py` |
| the xgboost baseline | `src/scripts/train_xgb.py`, `src/models/features.py` |
| how a hypothesis is scored | `src/faultlab/science/compare.py` |
| a new conservation check | `src/faultlab/science/physics.py` |
| which experiment to run next | `src/faultlab/science/design.py` |
| the reading list (one file per document) | `src/faultlab/knowledge/corpus/` |
| retrieval, quote check, literature priors | `src/faultlab/knowledge/corpus.py` |
| add a paper from arXiv or a URL | `src/scripts/add_paper.py` |
| a new tool | `src/faultlab/tools/*.py`, decorated with `define_tool` |
| operating limits (`low`, `high`, `limit_source`) | `plant/dictionary.py`, `tep_dictionary.py` |
| what a recommended action is predicted to do | `tools/fixes.py`, `REMEDIES[...]["effect"]` |
| "no known mechanism fits" thresholds and verdict | `src/faultlab/science/abstain.py` |
| the model's untested guess when nothing fits | `src/faultlab/tools/unknown.py` |
| the browser interface | `src/app/web/server.py`, `src/app/web/index.html` |
| the Streamlit operator screen | `src/app/operator.py` |
| agent instructions and its exact tool list (`AGENT_PROMPT`, `AGENT_TOOLS`) | `src/faultlab/agents.py` |
| the loops: `investigate_plan_then_test` (Agent mode: 5 hypotheses, code ranks by `PLAN_WEIGHTS`, tests `TOP_K`=3, `SECOND_ROUND` off, at most 3 model calls), `investigate_with_agent` (`--mode stepwise`, 14 calls), hand-over | `src/faultlab/orchestrator.py` |
| the plan-then-test prompts (`PLAN_GENERATE`, `PLAN_NEW_CAUSE`, `PLAN_REPORT`) | `src/faultlab/agents.py` |
| "no known mechanism fits", the agent's new cause and its predictions | `src/faultlab/tools/unknown.py` |
| the classifier's first ranking for the agent | `src/faultlab/tools/classify.py` |
| `.env` loading, the reply cache (`FAULTLAB_LLM_CACHE`) | `src/faultlab/llm/provider.py` |

## Adding a disturbance

1. Add a `Disturbance` to `DISTURBANCES` in `plant/model.py`.
2. Give it an effect in `_step` (process/actuator) or `_measure` (sensor).
3. Write a paragraph about it in a file in `knowledge/corpus/` (front-matter
   header, `plant: cstr`). Without a document the agent cannot cite it, so it
   cannot propose it. This is deliberate.
4. Add remedies to `tools/recommend.py:REMEDIES`.
5. Run the tests. The parametrised ones will pick it up automatically.
6. Check it is distinguishable: if it correlates above ~0.95 with an existing
   mechanism's signature, add a physics check that separates them, or say in
   the README that the pair cannot be separated from measurements alone.

## The reading list

- Every TEP excerpt in `knowledge/corpus/` was copied from the fetched source;
  only PDF line breaks, hyphenation and ligatures were undone. Never write a
  "quote" from memory. Store full text only when the license allows it, and
  record the license either way.
- The CSTR documents are fictional plant manuals written for this repo; the
  two `paper-*` ones are paraphrases, and their headers say so.
- A hypothesis's prior is `PRIOR_FLOOR + corpus.support(...)`
  (`tools/knowledge.literature_prior`), computed from the mechanism's own
  catalogue description and the alarm's top readings, never from model text.
  It sets the test order and enters Bayes as the prior.

## The operator screens

Keep scripts out of `src/app/` itself: `src/app/operator.py` shadows Python's own
`operator` module for anything started from that folder (that is why the web
server lives in `src/app/web/`).

`src/app/web/server.py` and `src/app/operator.py` only read the `Investigation` and calls tools through
`execute_tool`. Approve does `ctx.grant` -> `execute_tool` -> `ctx.revoke`, so
one click is one action. Never call a tool handler from the UI.

## Style

- Comments explain *why*, not *what*. The docstring at the top of each module
  should tell a reader what the file is for and what decision it owns.
- Deterministic code decides; the model explains. Never move a numerical
  judgement into a prompt.
- Tools return plain dicts of JSON-safe values.
- A broken tool or an unreachable model must not end an investigation.

## Known soft spots

- On TEP, `Comparator` compares evidence windows (mean, spread, slope, change
  over one hour), so it sees random variation and sticking. It sees only that
  hour: a fault that looks like another in its first hour (IDV 1 vs 8, IDV 5
  vs 12) is confused, and slow drifts (IDV 13) are judged early.
- Literature priors + a 5-experiment budget: a cause whose passage shares no
  words with the alarm's readings (TEP IDV 13) sorts last and is never tested.
  On the recorded backend comparisons are cheap; testing every candidate, or
  more excerpts per fault, would fix it. TEP condition 1 went 72% -> 64%.
- One global abstain threshold (`ABSTAIN_SIGMA` in `src/evals/run.py`; TEP's is
  calibrated on training runs by `calibrate_tep_abstain`). Per-fault
  thresholds would lift condition 1 without hurting condition 2.
- On the CSTR, `Comparator` still compares mean shifts (its 6-sigma abstain
  threshold was set for them), so it is blind to the *shape* of a
  transient. Fouling and a feed drift are separated by physics rather than by
  the fit. A shape term would help.
- The CSTR model holds steady for about a day: with no fault its pressure loop
  saturates somewhere after 24 h. `simulate_fix` stops there (`MAX_SIM_HOURS`).
  Several "remove the cause" predictions (A feed loss, sensor bias) do not
  return to normal within 8 h either; the pressure loop saturates there too,
  probably the same weakness, but this has not been traced.
- `check_sensor_health` is advice, not a physics check, on purpose. See its
  module docstring before promoting any of it to `physics.py`.
- `effective_n=3` in `Comparator` is a judgement call standing in for a real
  autocorrelation estimate.
