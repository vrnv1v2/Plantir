# FaultLab

An AI scientist for a chemical plant. When the plant starts behaving abnormally,
FaultLab finds candidate causes in the literature, tests each one against the
plant's data, and concludes which known cause the evidence supports. If no known
cause fits, it says so.

It runs on the Tennessee Eastman process (TEP), using the recorded runs published
by Rieth et al. (2017).

```
python src/scripts/investigate.py --plant tep --fault idv4 --run 3
```

---

## Motivation

A supervised classifier names only the faults it has labelled examples of, and it
always names one of them, even when the true cause is something new. An LLM that
reads the sensor statistics can explain what it sees, but nothing checks its
answer. FaultLab treats each candidate cause as a hypothesis and tests it against
data before concluding anything. This is what lets it answer "no known mechanism
fits" when the cause is new.

---

## Workflow

```
  alarm ──► evidence window ──► literature ──► hypotheses (cited, testable)
                                                      │
                                       physics checks rule some out
                                                      │
                                                      ▼
                          test each against recorded runs ──► belief
                                                      │
                          a known fault fits?  yes ──► conclude it
                                               no  ──► "no known mechanism fits"
                                                      │
                                    recommend actions ──► operator approves
```

1. **Alarm.** A dynamic PCA monitor watches the 52 recorded readings and alarms
   when the plant leaves normal operation.
2. **Evidence window.** The hour around the alarm, from 5 samples before it to
   14 after. Every method judges this same window.
3. **Literature.** Passages about the plant and its faults, retrieved by the
   readings the alarm blamed.
4. **Hypotheses.** A candidate cause is accepted only if it is a known fault the
   recorded library holds and it cites a verbatim quote from a real document.
5. **Physics checks.** Hypotheses that contradict the plant's cooling circuits
   are ruled out before testing.
6. **Experiments.** Each remaining hypothesis is compared with recorded training
   runs of that fault.
7. **Verdict.** If a tested fault fits within a calibrated cutoff, the best one
   is concluded. If none does, the verdict is "no known mechanism fits".
8. **Actions.** Recommended actions are listed. Anything that would change the
   plant needs an operator's approval.

---

## Approach

### Rules enforced in code

The model can be asked to follow rules, but these are enforced in code instead:

| Rule | Where |
|---|---|
| A hypothesis needs a testable mechanism and a verbatim quote from a real document | `src/faultlab/tools/knowledge.py` |
| A conclusion needs a hypothesis that was tested, fits within the cutoff, and was not ruled out by physics | `src/faultlab/tools/analysis.py` |
| "No known mechanism fits" needs tested known faults that all miss the cutoff | `src/faultlab/tools/unknown.py` |
| Anything that changes the plant needs operator approval | `src/faultlab/tools/registry.py` |

The model proposes and explains. Every numerical judgement is made by code.

### The data

`src/data/tep/` holds a slice of the Rieth et al. dataset
([doi:10.7910/DVN/6C3JR1](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/6C3JR1)).
The runs come from the TEP simulator, not from a real plant.

- **Fault-free training runs.** Used to fit the alarm and set its limits.
- **Faulty training runs.** 20 per fault (IDV 1-20), fault at 1 h. These form the
  experiment library.
- **Faulty testing runs.** 10 per fault, fault at 8 h. These are the cases that
  get investigated.

Training and testing runs are separate simulations, so the library never
contains the case being investigated. Names, units and descriptions for all 52
variables and 20 disturbances are in `src/faultlab/plant/tep_dictionary.py`. To
rebuild the slice from the raw files:

```bash
python src/scripts/fetch_tep.py --raw-dir D:/faultlab-data/raw
```

### The alarm (`src/faultlab/science/detect.py`)

- **Inputs:** each sample is placed beside the same readings one and two samples
  earlier.
- **Fit:** fault-free training runs 1-40.
- **Limits:** set on fault-free runs 41-50, which the fit never sees.
- **Firing:** the alarm fires after several consecutive samples exceed a limit.
- **No faulty run is used.** Neither the fit nor the limits sees a faulty or a
  testing run.

### The evidence window (`src/faultlab/science/evidence.py`)

Each reading in the window is standardised against normal operation and
summarised by four numbers: mean, spread, slope, and last value minus first.

- **The case:** cut at its own alarm. Its true fault start is never used.
- **Each recorded run it is compared with:** cut at that run's own alarm.

### Experiments on recorded data

A recording can't be rerun, so an experiment is a comparison, not a new
simulation:

- Every recorded training run of the hypothesised fault is aligned to the case's
  alarm.
- Each run is compared with the case on their evidence windows. The distance is
  measured in standard deviations of normal operation.
- The closest run is kept.
- The cutoff a true cause stays within is calibrated on training runs of the
  known faults.
- Every output says it was a comparison against recorded runs.

### Physics checks on TEP (`src/faultlab/science/physics.py`)

TEP records no cooling-water flows or inlet temperatures, so these checks reason
from each cooling circuit's valve and outlet temperature:

| Check | Rules out |
|---|---|
| reactor cooling circuit quiet | faults that act through the reactor cooling circuit |
| condenser cooling circuit quiet | faults that act through the condenser cooling circuit |
| reactor cooling valve keeps moving well after the alarm | a single step in the reactor cooling water (IDV 4) |

A check may never rule out the true cause. `src/tests/test_tep.py` enforces this
on every committed testing run of IDV 1-15.

### The literature (`src/faultlab/knowledge/`)

Each document is one file in `corpus/`. Its header records the source, the
license and the plant. Every excerpt was copied from the fetched source.

- A hypothesis's prior is computed from how closely the best passage about that
  fault matches the readings the alarm blamed.
- The prior sets the order of testing and enters the Bayesian update.
- To add a paper: `python src/scripts/add_paper.py <arXiv id or URL> --plant tep`.

### Known and unknown faults (the even split)

- **Known:** IDV 2, 4, 6, 8, 10, 12, 14. These are the only faults the system
  can propose or test. The experiment library serves only their training runs.
- **Unknown:** IDV 1, 5, 7, 11, 13. Their training runs are never opened. For
  their testing runs, the correct answer is "no known mechanism fits".
- **Left out:** IDV 3, 9, 15 are nearly undetectable. IDV 16-20 have
  undisclosed causes, so no document can be cited for them.

The investigator sees only a case's readings, never its file name, fault or
onset.

### The investigators (`src/faultlab/orchestrator.py`)

- **Scripted investigator** (no model). It proposes known faults in order of
  literature prior, screens them with the physics checks, tests up to five, and
  decides with the cutoff. It runs with no API key. It is the control condition
  the model is measured against.
- **Plan-then-test agent** (`--mode agent`, the default agent). Three model
  calls at most:
  - **Model call 1** proposes five known faults with reasons and quotes.
  - **Code then decides:** it ranks the five (`PLAN_WEIGHTS`), tests the top
    three (`TOP_K`), and gives the verdict.
  - **Model call 2** proposes a new cause, only if nothing known fits.
  - **Model call 3** writes the operator report.
- **Step-by-step agent** (`--mode stepwise`). The model chooses each tool call
  from `agents.AGENT_TOOLS`, up to 14 calls. Code runs every tool and decides
  when a verdict is allowed.

If the model errors or runs out of calls before a verdict, the scripted
investigator finishes the case, and the case is reported as a hand-over.

When nothing known fits, the model may propose a new cause with predicted
directions for 3-5 readings. Those predictions are checked against the same
window the model saw, so they are reported but never scored.

---

## Benchmark methods

`python src/evals/run.py --plant tep` runs every method on the same cases and the
same evidence window. The results are written to `src/results/even_split.md`.

| Method | What it does | Can it say "no known mechanism fits"? |
|---|---|---|
| random | picks a known fault at random | no |
| nearest-signature | matches the window against stored signatures of the known faults, with no experiments | no |
| xgboost | supervised classifier trained on the known faults' training windows (`src/scripts/train_xgb.py`) | no |
| llm-alone | the model reads the window's top readings and the known-fault list, and answers in one call, with no tools or experiments | yes |
| faultlab | the scripted investigator | yes |
| agent | the plan-then-test agent | yes |
| agent (stepwise) | the step-by-step agent (`--stepwise-agent`) | yes |

**Metrics** (defined in the docstring of `src/evals/run.py`):

- **Case:** one recorded testing run. There are 10 per fault.
- **Accuracy (recall per fault):** correct cases divided by cases.
  - Known fault: correct means naming the true fault.
  - Unknown fault: correct means answering "no known mechanism fits".
  - No answer is wrong in both conditions.
- **95% interval:** bootstrap over cases.
- **Paired table:** the same cases under two methods, counted as both right,
  only the first right, only the second right, or both wrong.
- **Hand-over rate:** the share of agent cases the scripted investigator
  finished.
- **Calls, refused calls and tokens:** counted per agent case.

The model methods run only with a model connected. Otherwise their rows are
skipped, and the report says why.

---

## Running it

```bash
pip install -r requirements.txt
python src/scripts/investigate.py --plant tep --fault idv4 --run 3
python src/evals/run.py --plant tep --quick        # one run per fault
python src/evals/run.py --plant tep                # the full even split
cd src && python -m pytest tests -q
```

To use a model, copy `.env.example` to `.env` and set `FAULTLAB_LLM=openai`,
`LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`. To check the connection without
printing any setting, run `python src/scripts/check_llm.py`. To store every reply
and replay it offline, set `FAULTLAB_LLM_CACHE=<folder>`.

The browser interface is `python src/app/web/server.py`, which serves
http://127.0.0.1:8600.
