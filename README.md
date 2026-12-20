# FaultLab

An AI scientist for a chemical plant. When the plant starts behaving abnormally,
FaultLab proposes possible causes from the literature, tests each one against
data, and concludes which cause the evidence supports. If no known cause fits,
it says so instead of guessing.

It runs on the Tennessee Eastman process, a standard benchmark plant, using
published recorded runs (Rieth et al., 2017).

---

## Motivation

A fault classifier can name only faults it has seen before, and it always names
one of them, even when the real cause is new. An LLM can explain what the sensor
readings show, but nothing checks its answer. FaultLab treats each possible
cause as a hypothesis and tests it before concluding anything. That is what lets
it recognise a cause it does not know.

---

## Workflow

```
  alarm ──► read the literature ──► propose causes
                                          │
                              physics checks rule some out
                                          │
                                          ▼
                         test each cause against the data
                                          │
                    a known cause fits?  yes ──► conclude it
                                         no  ──► "no known mechanism fits"
                                          │
                       recommend actions ──► operator approves
```

1. **Detect.** A monitor watches the plant's readings and raises an alarm when
   they leave normal operation.
2. **Propose.** Possible causes are drawn from the literature. Each must cite a
   real document.
3. **Screen.** Physics checks rule out causes that contradict how the plant
   works.
4. **Test.** Each remaining cause is compared with recorded runs of that fault.
5. **Conclude.** If a tested cause fits closely enough, it is the answer.
   Otherwise the answer is "no known mechanism fits".
6. **Act.** Actions are recommended. Nothing changes the plant without an
   operator's approval.

A language model can drive the proposing and explaining. The decisions are made
by code: whether a cause was tested, whether it fits, and whether the plant may
be changed. The whole system also runs without a model.

---

## Benchmark

Every method is shown the same recorded cases and the same hour of readings
around the alarm. Some cases are faults the system knows. The rest are faults it
has never seen, and for those the correct answer is "no known mechanism fits".

The methods compared:

- **XGBoost.** A classifier trained on the known faults. It always names one of
  them.
- **LLM alone.** A language model reads the readings and the list of known
  faults, and answers directly, without running tests.
- **Agent with experiments.** The same language model works inside the FaultLab
  workflow. It proposes causes, code tests them, and code decides.

The comparison asks two questions. First, does testing hypotheses beat
recognising patterns? Second, does it let the system say when a cause is new?
The results are in `src/results/`.

---

## Running it

```bash
pip install -r requirements.txt
python src/scripts/investigate.py --plant tep --fault idv4 --run 3
python src/evals/run.py --plant tep
python src/app/web/server.py          # browser interface, http://127.0.0.1:8600
```

To connect a model, copy `.env.example` to `.env` and fill in the model
settings.
