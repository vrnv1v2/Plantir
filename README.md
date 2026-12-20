# FaultLab

An AI scientist for a chemical plant. Shown a unit behaving strangely, it reads
the literature to propose candidate causes, **runs experiments on a simulator of
the plant to test each one**, designs the experiment that best separates the
leading explanations, and concludes which mechanism the evidence supports —
including for faults it was never told about.

```
python src/scripts/investigate.py --fault reactor_temp_sensor_bias
```

No API key, no downloads, no network. Runs in about twenty seconds.

It also runs on the standard **Tennessee Eastman benchmark**: the published
recorded runs of Rieth et al. (2017), a slice of which is committed in this repo.
(Those runs come from the TEP simulator, a model of a real Eastman plant, not
from a plant historian.)

```
python src/scripts/investigate.py --plant tep --fault idv4 --run 3
```

On that data an "experiment" is a **comparison against recorded runs of the
fault, not a fresh simulation**. See [Real data](#real-data-tennessee-eastman).

---

## Why this is not another fault classifier

A supervised model recognises faults it has seen labelled examples of. An LLM
explainer reasons over statistics and can hallucinate. Recent zero-shot agents
diagnose without labelled faults but **never run an experiment** — they compare
the observation against stored statistics of normal operation.

FaultLab tests every hypothesis by simulating it and comparing the result with
what actually happened. That buys the one thing the others cannot do:

> When the true cause is withheld from its catalogue, FaultLab reports **"no
> known mechanism fits"**. A signature-matching method always returns its
> nearest neighbour, confidently and wrongly, 100% of the time.

That is the headline result in `src/evals/run.py`, and it is the scientific claim
the project stands on.

---

## The loop

```
  anomaly ──► read literature ──► propose hypotheses (cited, simulatable)
                                        │
                           physics checks rule some out
                                        │
                                        ▼
                      simulate each ──► compare with observation ──► belief
                                        │
                        two still close? design the experiment whose
                        outcome differs most between them, run it
                                        │
                                        ▼
                        conclude: mechanism, evidence, confidence
                                        │
                        recommend fixes ──► operator approves ──► act
```

Three rules are enforced in code, not asked of the model:

| Rule | Where |
|---|---|
| A hypothesis needs a runnable mechanism **and** a verbatim quote from a real document | `tools/knowledge.py` |
| A conclusion requires a hypothesis that was actually simulated and not ruled out | `tools/analysis.py` |
| Anything that changes the plant refuses to run without operator approval | `tools/registry.py` |

This is the lesson from [Saathi](https://github.com/vrnv1v2/saathi-public) applied
to a plant instead of a child: whatever can cause harm goes in code, never in a
prompt.

---

## The physics checks

Five pieces of arithmetic over the measurements, each with a known healthy
value. They outrank the model: an explanation that contradicts one is rejected
before anybody reads it.

| Check | What it computes | What it catches |
|---|---|---|
| `jacket_heat_transfer` | heat removed per degree of driving force, corrected for valve position | fouling, and only fouling |
| `reactor_energy_balance` | the feed temperature implied by closing the balance (there is no feed thermometer) | unexplained heat entering the reactor |
| `temperature_cross_check` | reactor thermometer against what the separator implies | a lying instrument, by its sign |
| `liquid_mass_balance` | level rate against net measured flow | inventory going somewhere unmeasured |
| `actuator_cycling` | valve swing and recrossings, noise and trend removed | a valve sticking, not a process upset |

The first two are what separate the project's hardest pair. Reactor fouling and
a feed temperature drift correlate at **0.99** in the raw measurements — both
drive the cooling valve open and raise the reactor temperature. The flow-
corrected heat-transfer estimate reads 0.70× nominal under fouling and 1.00×
under a feed change, which settles it.

---

## Layout

```
README.md             what it is, how to run it
requirements.txt      Python dependencies
.env.example          model setting names, no keys (copy to .env)
docs/                 pitch video, slides, write-up (what the judges score from)
src/                  all source code; run commands from the top of the repository
  faultlab/
    plant/
      model.py          the laboratory: a cooled CSTR + separator, PI control,
                        9 disturbance mechanisms, from first principles
      dictionary.py     what each measurement means, in words (CSTR)
      tep_dictionary.py the same for Tennessee Eastman: 52 variables, IDV 1-20
      catalog.py        which plant, and what it can do wrong
      backends.py       simulator adapter: local | recorded (TEP) | tep2py
    science/
      detect.py         dynamic PCA monitor (T2 / SPE) — the industry baseline
      evidence.py       the one-hour window around an alarm that every method judges
      hypothesis.py     a hypothesis: mechanism + prediction + citation
      compare.py        signature matching and the Bayesian belief update
      design.py         which experiment best separates two hypotheses
      physics.py        the conservation checks, per plant
      abstain.py        when to answer "no known mechanism fits"
    knowledge/
      corpus/           the reading list: one file per document, front-matter header
      corpus.py         loading, retrieval, quote verification, literature priors
    tools/              registry (single enforcement point) + the tools
    llm/provider.py     offline | OpenAI-compatible | mock
    agents.py           instructions and tool access
    orchestrator.py     scripted loop, plan-then-test agent, step-by-step agent
    report.py           the write-up
  evals/run.py          the evaluation (--plant local|tep)
  scripts/investigate.py the CLI (--plant local|tep)
  scripts/check_demos.py picks the three web demo runs
  scripts/fetch_tep.py  download + slice the Rieth TEP data
  scripts/add_paper.py  add a paper to the reading list from an arXiv id or URL
  app/web/              the browser interface (python src/app/web/server.py)
  app/operator.py       the Streamlit operator screen (streamlit run src/app/operator.py)
  tests/                pytest suite (python -m pytest src/tests -q)
  models/               fitted alarm, normalisation, optional xgboost model
  results/              evaluation and demo-check outputs
  demo_cache/           recorded model replies for the demos (no keys)
  data/tep/             the committed TEP slice
```

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/scripts/investigate.py --list                 # the mechanisms
python src/scripts/investigate.py --fault reactor_fouling
python src/evals/run.py --quick                          # fast evaluation
python src/scripts/investigate.py --plant tep --fault idv4 --run 3   # real data
python src/evals/run.py --plant tep --quick       # even split: known vs never-seen faults
python -m pytest tests -q
```

### Using a model

Optional. Everything runs without one; the scripted investigator is the control
condition the evaluation measures the model against.

```bash
cp .env.example .env     # fill in FAULTLAB_LLM=openai, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
python src/scripts/check_llm.py                      # connected / not connected; prints no setting
python src/scripts/investigate.py --plant tep --fault idv4 --run 1 --mode agent
```

`.env` is read by `src/faultlab/llm/provider.py`, and values already set in the
shell take precedence.

**The agent: plan, then test** (`orchestrator.investigate_plan_then_test`,
`--mode agent`, the web page's Agent mode). At most three model calls; code ranks,
tests and decides.

1. Code reads the alarm (top readings with their alarm-moment size, window mean
   and spread), runs the physics checks, the xgboost classifier and a literature
   search (hidden-fault numbers masked).
2. **Model call 1** proposes five known faults, each with a reason tied to gauges
   and a quote from a retrieved passage. Code drops unknown ids and repeats and
   makes up the five from the classifier's ranking ("added by code").
3. Code proposes all five (`propose_hypothesis`: a model quote that does not
   verify falls back to the best retrieved passage, and the record says so),
   screens them with the physics checks, and ranks them by `PLAN_WEIGHTS`:
   0.40 model rank + 0.30 classifier probability + 0.15 literature prior + 0.15
   share of the alarm's top readings on the fault's watch list, each scaled to
   0-1. A fault ruled out by physics goes last and is never tested.
4. Code tests the top `TOP_K = 3` testable faults with `run_experiment` (the
   next rank fills a gap). With `SECOND_ROUND` on, if all three fail, the other
   two are tested before deciding.
5. Code decides: the best tested fault within the cutoff is concluded;
   otherwise "no known mechanism fits".
6. **Model call 2**, only then: a new cause with 3-5 predictions (up, down or
   varies); code runs `test_predictions`.
7. **Model call 3** writes the operator report from the tool results; code calls
   `recommend_actions`.

A model error or unusable reply before the verdict hands the case to the
scripted investigator; after it, the verdict stands and the model's remaining
steps are skipped. Either way the report says so.
`python src/evals/run.py --agent` compares it with the scripted investigator on
3 testing runs per fault (`--second-round` for SECOND_ROUND on), written to
`src/results/top3_agent*.md`.

**The step-by-step agent** (`orchestrator.investigate_with_agent`,
`--mode stepwise`): the model chooses
the next tool and gives a one-sentence reason; code runs every tool and makes
every numerical decision.

- **The model's tools** are exactly the 12 in `agents.AGENT_TOOLS`: `get_alarm`,
  `classify` (an xgboost ranking, a suggestion only), the literature,
  proposing and testing known faults, `get_belief`, `conclude`,
  `declare_unknown`, `propose_new_cause`, `test_predictions` and
  `recommend_actions`. The registry enforces this list.
- **Physics and the plant stay out of its hands.** The loop runs the physics
  checks itself and screens every accepted hypothesis. `apply_action` is not
  in the list.
- **Code decides when a verdict is allowed.** `conclude` is refused for an
  untested fault, or one whose fit is past the abstain cutoff.
  `declare_unknown` is refused until at least 2 known faults are tested and
  all of them fail.
- **The model's own idea when nothing known fits.** After `declare_unknown`,
  the model may propose a new cause with 3-5 predictions (reading, up or
  down). `test_predictions` checks each against the evidence window: a
  prediction holds if the window mean moved that way by more than 2 sigma.
- **Limits.** The loop allows at most 14 tool calls (the last is kept for
  `recommend_actions`), temperature 0 and 2000 tokens per call, and counts the
  tokens per case.

If the model errors, times out, returns something that is not one tool call,
or runs out of calls, the scripted investigator finishes the case from where it
is, and the report says so.

Set `FAULTLAB_LLM_CACHE=<folder>` to store every reply by its prompt; the same
case then replays offline exactly, which is how a demo avoids depending on a
network.

---

## Real data: Tennessee Eastman

Two data sources sit side by side. Pick one with `--plant local|tep`.

| | `local` (default) | `tep` |
|---|---|---|
| Plant | the CSTR in `plant/model.py` | Tennessee Eastman (Downs and Vogel 1993) |
| Observation | a fresh simulation with a fault injected | a recorded Rieth *testing* run (fault at 8 h) |
| Backend | `LocalPlantSimulator`: simulated | `RecordedSimulator`: recorded |
| An "experiment" is | a new simulation of the hypothesis, fitted over 5 strengths | a **comparison** of the observation with the 20 recorded *training* runs of that fault; best fit kept. Nothing is re-simulated |
| Alarm fitted on | 30 simulated normal runs | the 50 recorded fault-free runs |
| Physics checks | the five CSTR balances | two cooling-circuit checks (below) |

### The data

`src/data/tep/` holds a 91 MB slice of the Rieth et al. dataset
([doi:10.7910/DVN/6C3JR1](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/6C3JR1)):
50 fault-free training runs, and for each IDV 1-20, 20 faulty training runs
(the experiment library) and 10 faulty testing runs (the observations). Each
run is a parquet file of the 52 recorded columns, indexed by hours
(`(sample - 1) * 3 / 60`). `src/data/tep/manifest.csv` records each run's fault
onset: 1 h for training runs, 8 h for testing runs. Training and testing runs
are different simulations, so the library never contains the observation.

To rebuild it from the raw files (~1.4 GB, kept out of git):

```bash
python src/scripts/fetch_tep.py --list                       # file names and sizes
python src/scripts/fetch_tep.py --raw-dir D:/faultlab-data/raw   # download + convert
```

Plain-English names, units and plant unit for all 52 variables, and the 20
disturbances with their published descriptions, are in
`src/faultlab/plant/tep_dictionary.py`. IDV 16-20 are marked "cause not disclosed";
IDV 3, 9 and 15 "known to be nearly undetectable".

### Using the data

**The alarm** is a dynamic PCA monitor (`science/detect.py`). Each sample is
put beside the same 52 readings 1 and 2 samples earlier. The monitor keeps the
smallest number of components that explains 90% of the variance (67 of 156).

- It is fitted only on fault-free training runs 1-40, with each run's first
  hour skipped. Their mean and standard deviation are saved to
  `src/models/norm.json`, and the fitted monitor to `src/models/monitor.pkl`.
- The T2 and SPE limits are the 99th percentiles on fault-free training runs
  41-50, which the fit never sees. No faulty or testing run is used for either.
- It alarms after 3 new samples in a row over either limit. A single noisy
  sample appears in 3 consecutive lagged rows, so this takes 3 + 2 lagged rows;
  requiring only 3 made single spikes alarm 48 of 120 normal stretches.

`python src/scripts/check_monitor.py --plant tep` compares it with the static
monitor (`src/results/monitor_check.md`). Both raise no false alarms before the
fault and detect every scored fault. The dynamic one is not faster on this
data: the same delay or up to 7 minutes slower.

**The evidence window** (`science/evidence.py`) is the hour every method judges:
the 20 samples from 5 before the alarm to 14 after it. They are standardised
with `norm.json` and summarised per variable as mean, spread, slope and
last-minus-first. A run is always cut at its own alarm:

- **The case:** at its alarm. Its true fault start is never used.
- **Each recorded run it is compared with:** at that run's alarm after its known
  fault start. An earlier alarm in its normal stretch is skipped as false.
- **xgboost training:** `src/scripts/train_xgb.py` cuts every training run of a
  known fault the same way, through `src/models/features.py`, which also cuts the
  cases at scoring time. All 140 known-fault training runs alarmed, so none
  was left out.

The same window feeds nearest-signature, the LLM-alone baseline, the prompt for
the untested hypothesis, and the shaded band on the web page's trend charts.
The CSTR keeps its older 6-hour mean-shift comparison, which its fixed abstain
threshold was set for.

### How a recorded run stands in for an experiment

- **Alignment.** Each recorded run is re-timed so its fault starts exactly when
  the investigation's alarm fired. It is then compared with the case on their
  two evidence windows, each cut at its own alarm (above). Nothing is padded.
- **Strength.** A recording cannot be re-run at a different magnitude, so the
  magnitude sweep is replaced by "score the hypothesis against every recorded
  run of that fault and keep the best fit".
- **Design.** No new experiment can be run on recordings, so the
  discriminating-experiment tool only reports which readings separate the two
  leaders' best recorded runs.

### Physics checks on TEP

The five CSTR checks use that plant's column names and are never run on TEP.
TEP records no cooling-water inlet temperatures or flows, so those balances
cannot be closed there. Two checks follow from the published process
description: the reactor and the condenser each have their own cooling-water
circuit, and a disturbance on a circuit has to act through that circuit's valve
and outlet temperature.

| Check | Reads | If the circuit stayed quiet, rules out |
|---|---|---|
| `reactor_cooling_circuit` | `xmv_10`, `xmeas_21` | IDV 4, 11, 14 |
| `condenser_cooling_circuit` | `xmv_11`, `xmeas_22` | IDV 5, 12 |

A busy circuit rules nothing out. IDV 15 (condenser valve sticking) is never
ruled out, because a quiet circuit is exactly what a nearly undetectable fault
looks like. Both checks pass the invariant on every committed testing run of
IDV 1-15 (`src/tests/test_tep.py`).

### Even/odd split

`python src/evals/run.py --plant tep` (`--split even`, the default). The agent knows
seven faults and nothing else:

- **Known:** IDV 2, 4, 6, 8, 10, 12, 14. These are the only TEP mechanisms in the
  catalogue. The recorded library serves only their training runs, and the
  abstain threshold is calibrated on them.
- **Hidden:** IDV 1, 5, 7, 11, 13. Their training runs are never opened (the
  library raises if asked, and `src/tests/test_known_split.py` patches the loader to
  check). Their testing runs are cases, and the right answer is "no known
  mechanism fits".
- **Undisclosed:** IDV 16-20, demo only. **Excluded:** IDV 3, 9, 15, which are
  nearly undetectable.

Why: the earlier evaluation (below, now `--split all`) withheld the true fault
only at scoring time. Here the hidden faults never reach the agent in any form,
which is the situation a plant engineer faces when something new happens. The
agent sees a case's 52 readings only, never its file name, fault or onset.

| method | known: names the fault | unknown: nothing known fits |
|---|---|---|
| random | 13% [6-21] (n=70) | 0% (n=50) |
| nearest-signature | 79% [69-87] (n=70) | 0% (n=50) |
| **faultlab** | **93% [86-99]** (n=70) | **50% [36-64]** (n=50) |
| xgboost | 96% [90-100] (n=70) | 0% (n=50) |

The full output is in `src/results/even_split.md`: 10 testing runs per fault, 95%
bootstrap intervals, an abstain threshold of 2.11 sigma, and an alarm on every
case. Every method judges the same one-hour evidence window (see "Using the
data"). The physics checks ruled out the true cause in 0 of 70 known cases.

- **xgboost** (`src/scripts/train_xgb.py`, trained on the 140 known-fault training
  windows) names known faults best, but it can only ever name a known fault.
- **IDV 11 vs IDV 4.** The physics check `reactor_cooling_step_settles` rules
  out IDV 4 when the reactor cooling valve is still moving more than 2.5x its
  normal amount 1-6 h after the alarm: a single step is absorbed by one valve
  move. Its limit was set from IDV 4 training runs (largest 1.36x). It lifted
  IDV 11 from 60% to 90% and the unknown condition from 44% to 50%; known
  faults were unchanged.
- **llm-alone** runs only with a model connected. Without one the row is
  skipped and the run says why.

**What the window changed.** Before it (static alarm, 6-hour mean-shift
comparison), faultlab scored 83% [73-91] on known faults and 60% [46-74] on
unknown ones; nearest-signature scored 50%.

- Spread and slope let it recognise the random-variation and sticking faults
  it used to miss.
- The same detail also lets some never-seen faults look like a known one in
  their first hour. IDV 1 is taken for IDV 8 and IDV 5 for IDV 12 in all 10
  runs each. IDV 11 is now right 6 times in 10, up from 1.

Per fault, known: IDV 2, 4, 6, 10, 14 at 100%, IDV 8 at 90%, and IDV 12 at 60%
(the misses abstain). Unknown: IDV 7 at 100%, IDV 11 at 90%, IDV 13 at 60%,
and IDV 1 and 5 at 0%.

The web page's demo runs were chosen by `src/scripts/check_demos.py`, with the
rules and per-run results in `src/results/demo_check.md`. When nothing known fits, an untested hypothesis from a connected model
is shown for the engineer (`tools/unknown.py`). It never changes the verdict or
the score.

### Results (`--split all`)

Measured before the dynamic alarm and the evidence window, with the static
monitor and the 6-hour mean-shift comparison; not yet rerun.

`python src/evals/run.py --plant tep --split all`: 10 recorded testing runs per IDV, candidates
IDV 1-15 for every method (no document describes 16-20), hypotheses tested in
order of literature support, at most 5 experiments. The abstain threshold
(1.24 sigma) is calibrated on training runs only. "Correct" in condition 2 means
answering "no known mechanism fits". Brackets are 95% bootstrap intervals.

**IDV 1-15 except 3, 9, 15** (120 cases per condition; alarm fired in 100%)

| method | condition 1: names true cause | condition 2: says nothing known fits |
|---|---|---|
| random | 11% [6-17] | 0% |
| nearest-signature | 56% [48-65] | 0% |
| faultlab, no physics | 64% [56-72] | 55% [46-64] |
| **faultlab** | **64% [56-72]** (top 3: 87%) | **55% [46-64]** |

**IDV 3, 9, 15, nearly undetectable** (30 cases; alarm fired in 37%)

| method | condition 1 | condition 2 |
|---|---|---|
| nearest-signature | 7% [0-17] | 0% |
| **faultlab** | 30% [13-47] | 0% |

Per fault (condition 1): IDV 1, 6, 7 at 100%; IDV 4 and 5 at 90%; IDV 9, 13
and 14 at 0%. The physics checks ruled out the true cause in 0 of 300 cases,
and did not change accuracy here.

**The literature priors cost accuracy on TEP.** Before them (test order set by
which readings sit on each fault's own loop, IDV 1-20 as candidates), FaultLab
scored **72% [64-80]** in condition 1 and 52% in condition 2. The drop is
mostly the 5-experiment budget. IDV 13's only passage ("Reaction Kinetics &
Slow Drift") shares no words with the readings that move, so it gets the floor
prior, sorts last and is never tested. On the CSTR the priors are neutral for
faultlab and help the no-physics ablation (75% -> 88%).

**What fails and why.** IDV 11 and 14 (random variation and sticking in the
reactor cooling circuit) are tested and fit well, but lose to their neighbours
IDV 4 and 3. The comparator scores only mean shifts, and these faults change
the spread of readings. AgentRCA reports the same confusion on TEP.

### `tep2py`

A live Fortran simulator would let new experiments be run on TEP.
`Tep2PySimulator` in `plant/backends.py` is still a stub.

---

## The browser interface (recommended)

```bash
python src/app/web/server.py         # then open http://127.0.0.1:8600
```

A plain HTML page over a standard-library Python server. No extra
dependencies, offline, and it listens on this computer only. Pick one of the
three **Demo cases** (a known fault, IDV 4 run 1; a fault the agent has never
seen, IDV 7 run 2; a new fault that looks like a known one, IDV 11 run 6), a recorded case, or a random hidden one, and
press **Run investigation**. The true fault appears only after **Reveal**. The
page offers the Tennessee Eastman plant only. The local reactor simulator still
runs from the command line and the API.

**Agent (LLM) or Scripted.** Agent is the default when a model is configured
in `.env`, or when `FAULTLAB_LLM_CACHE=demo_cache` points at recorded replies;
then the three demos replay offline exactly as `src/scripts/check_demos.py`
recorded them. Each timeline step shows the tool, the model's one-sentence
reason and the result in words; refused steps are marked in red. If the model
fails mid-case, the page says "Model unavailable, finished by the scripted
investigator" and the result is still complete. After the verdict,
**Classifier (XGBoost)** and **FaultLab** sit side by side on the same evidence
window; Reveal marks each right or wrong. On hidden cases, fault ids the model
writes (it has read about TEP) are replaced with "an uncatalogued fault" until
Reveal; its free-text reasoning is shown as written.

**What FaultLab is doing** shows the investigation one step at a time: alarm,
physics checks, each cause proposed with its source, what physics rules out,
each experiment and its result, the conclusion. Replay speed is adjustable.
**How likely each cause is** updates after every experiment. Below that come
the same sections as the Streamlit screen: alarm, trends, physics checks,
causes, evidence overlays, conclusion, actions with Approve buttons, and the
audit log. The server accepts Approve only for an action recommended for that
case. It grants one `apply_action`, calls it through `execute_tool`, and
revokes the grant. `src/tests/test_web.py` drives it over HTTP.

### Three operator tools

The scripted investigator also calls three tools. None of them can change the
plant or the diagnosis.

- **`time_to_limit`** (`src/faultlab/tools/limits.py`, read-only). For the alarm's
  top readings, a straight line through the hour after the alarm, and the
  minutes until it crosses the reading's operating limit (None unless the trend
  is clearly not noise). The most urgent one is the red banner at the top of
  the page. TEP limits are the normal operating limits of Downs and Vogel
  (1993), Table 6. The CSTR has no published limits, so its limits are design
  values for this simulated plant, and the dictionary says so. A straight line
  is a warning about direction, not a forecast: controllers bend trends, and a
  cycling valve (stiction) can fake a steady one.
- **`simulate_fix`** (`src/faultlab/tools/fixes.py`, simulation-only). Replays the
  concluded cause on the simulator at its best-fitting strength, applies a
  recommended action one hour after the alarm, and predicts the readings with
  and without it, the time back to normal, and the limits each path crosses.
  The prediction sits next to each Approve button. It starts from the
  simulator's own replay of the fault, not from the plant's measured state. On
  the recorded TEP backend it answers "not available for recorded data".
  Predictions stop at 24 h of simulated time, because the CSTR model with no
  fault at all drifts after about a day (its pressure loop saturates).
- **`check_sensor_health`** (`src/faultlab/tools/health.py`, read-only). Flags
  measurements that look frozen, flatlined, too noisy or physically out of
  range. When many readings freeze on the same sample, it reports that once,
  as the plant stopping. In every IDV 6 and IDV 18 testing run, all 22
  continuous TEP readings freeze on the sample where reactor pressure reaches
  3000 kPa. It is deliberately **not** a physics check. A sensor bias passes
  every health check, so a clean result says nothing against it. A flag says
  nothing against a process cause either: in IDV 6 the flag is the A feed flow
  reading, flatlined because the A feed really was lost.

## The operator screen (Streamlit)

```bash
pip install "streamlit>=1.30"  # optional: only the screen needs it
streamlit run src/app/operator.py
```

It runs offline with no API key, on the scripted investigator. The sidebar
picks the plant (local simulator or recorded Tennessee Eastman), a fault and
run, or **Random unknown case** with the answer hidden until you reveal it.
The top of the page always says which data source and backend are in use, and
whether an "experiment" means a fresh simulation or a recorded-run comparison.

Sections, in the order an operator reads them:

1. **Alarm**: when it fired, and the top readings by name.
2. **Trends**: those readings over time, with the alarm marked.
3. **Physics checks**: pass, fail or not applicable, with one line each.
4. **Possible causes**: source document, literature support, whether physics
   ruled it out, and a probability bar. The bars update live as each experiment
   finishes.
5. **Evidence**: what happened against the best-matching simulation or recorded
   run for the leading causes, on the readings that separate them.
6. **Conclusion**: cause, reasoning, confidence, experiment count, linked
   sources. If even the best match is poor, it says **no known cause fits**,
   using the same threshold as the evaluation.
7. **Recommended actions**: each marked *no plant change* or *needs operator
   approval*. **Approve** grants exactly one call of `apply_action`, makes it
   through `execute_tool`, and revokes the grant. The registry's gate stays the
   only path to the plant.
8. **Audit log**: every tool call, collapsed.

The fitted monitor, the recorded library and the TEP abstain threshold are
cached with `st.cache_resource`. The first TEP case takes about 20 s, later
ones a few seconds. `src/tests/test_app.py` drives the screen headless, Approve
button included.

---

## The reading list

Every document is one file in `src/faultlab/knowledge/corpus/` (`.md`, `.txt`, or
`.pdf` with a `<name>.pdf.meta` sidecar for the header):

```
---
id: faultexplainer
title: FaultExplainer: Leveraging Large Language Models for ...
authors: Abdullah Khan, Rahul Nahar, Hao Chen, Gonzalo E. Constante Flores, Can Li
year: 2024
url: https://arxiv.org/abs/2412.14492
license: CC BY-NC-ND 4.0
kind: paper                 # paper | manual | dataset-doc
plant: tep                  # cstr | tep | any
---
```

To add one, drop the file in and rerun. Or let the script fetch the title,
authors, year, license and abstract:

```bash
python src/scripts/add_paper.py 2412.14492 --plant tep
python src/scripts/add_paper.py https://some.journal/article --plant tep
```

It stores the abstract only. For a hypothesis to cite a passage, paste the
passage under an `## Excerpt: ...` heading, copied word for word.

**The TEP base set.** Every URL was checked, and every excerpt was copied from
the fetched paper.

| id | source | license | stored |
|---|---|---|---|
| `rieth-2017-dataset` | Rieth et al. 2017, Harvard Dataverse | public domain | full description |
| `faultexplainer` | Khan et al. 2024, arXiv 2412.14492 | CC BY-NC-ND 4.0 | abstract + excerpts, incl. the 15 fault descriptions of Table 1 |
| `agentrca` | Wei and Fink 2026, arXiv 2607.22385 | CC BY-NC-ND 4.0 | abstract + excerpts on TEP errors |
| `operaitor` | Vyas and Mercangöz 2026, arXiv 2611.05179 | CC BY 4.0 | abstract (not about TEP; see its header) |
| `enhanced-cnn-tep` | Lu and Al-Wahaibi 2022, arXiv 2210.01727 | arXiv non-exclusive | abstract + excerpts |
| `deep-ad-tep` | Hartung et al. 2023, arXiv 2303.05904 | arXiv non-exclusive | abstract + excerpts on the TEP data |

No fetched source describes IDV 16-20 (their causes were never disclosed). So
on TEP they cannot be cited, cannot be proposed, and are not candidates.

**The literature sets the priors.** For each hypothesis, FaultLab finds the
passage most about that mechanism (from its catalogue description) and scores
it against the plain-English names of the readings the alarm blamed. The prior
is `0.25 + score`, so a well-supported cause starts a few times ahead but never
excludes another. Hypotheses are tested in prior order, and the report lists
the priors with their source document. On an A-feed alarm, for example, the
literature ranks IDV 6 (A feed loss) first.

---

## What this is not

- Not validated on a real plant. The plant here is a simulation, and the
  recommendations are advisory.
- Not a replacement for a supervised classifier on faults you have labelled
  data for. On known faults, signature matching is competitive and cheaper.
  FaultLab trades a little accuracy there for the ability to say *I don't know*.
- Not autonomous. Nothing reaches a process without an operator approving it.

## Next

- [x] Run on real Tennessee Eastman data (recorded, Rieth et al. 2017)
- [ ] A variance term in `Comparator`: random-variation and sticking faults
      (IDV 8, 10-12, 14) change the spread, not the mean, and are missed
- [ ] `tep2py`, so new experiments can be run on TEP
- [ ] Richer TEP excerpts per fault, or test every candidate on the recorded
      backend, so a weakly-cited cause (IDV 13) is still tested
- [x] Real literature for TEP, in a folder anyone can add to
- [ ] Calibration: when it says 80% sure, is it right 80% of the time?
- [x] A Streamlit operator screen (`src/app/operator.py`)
- [ ] Per-fault abstain thresholds instead of one global sigma
