# Investigation demo

`index.html` is a self-contained animated walkthrough of one investigation:
pick a run, play the timeline to the fault, and watch it go through Monitor ->
Agent (search, propose, keep the top 3) -> parallel sandboxes -> consolidation
in sigma -> report (label, why, and TODOs when a fix is documented).

Open it in a browser; there is no build step and no server. It needs network
only for its Google Fonts (it falls back to system fonts without them).

## Everything in it is scripted

The data is illustrative, not output from FaultLab:

| What | Where in `index.html` |
|---|---|
| sensors (name, unit, normal, sd) | `const SENS` |
| reading list (real corpus papers + a synthetic manual) | `const DOCS` |
| the five runs, their abnormal readings, hypotheses, predictions, why and TODOs | `const ROWS` |
| timeline curve | `makeSeries` (seeded random, not recorded data) |
| the stage sequence | `async function investigate(g)` |

The run layout follows the Rieth et al. (2017) TEP testing set (48 h, fault at
hour 8). The 3.0 sigma abstain line is made up; the real thresholds are in
`src/faultlab/science/abstain.py` and `src/evals/run.py`. Remedies are taken from
`src/faultlab/tools/recommend.py`, and the sandbox output says "comparison, not a
new simulation" as the recorded backend must.

## Wiring it to the real investigation

`src/app/web/server.py` already exposes what the stages need: `POST /api/run`
starts a job, `GET /api/events?job=...&since=N` streams `alarm`, `read`,
`propose`, `experiment` and `conclude` events, and `GET /api/result` gives the
final state and recommended actions. Replace the `ROWS` lookup in
`investigate()` with those calls and let each stage wait for its event instead
of a timer; keep the `gen` token so a reset still cancels a running replay.
Any approve button must go through `/api/approve`, never around it.

Differences to resolve then: the real loop runs up to 5 experiments one after
another (the demo shows 3 side by side), and the abstain line should come from
the calibrated threshold.
