## TEP even split: the top-3 agent (claude-haiku-4-5) vs the scripted investigator

- The first 3 testing runs of each fault: known IDV 2, 4, 6, 8, 10, 12, 14; unknown IDV 1, 5, 7, 11, 13 (correct = "no known mechanism fits").
- Same cases, same evidence window, same abstain cutoff (2.11 sigma, calibrated on training runs only), same physics checks. Code decides every verdict.
- Agent: the model proposes 5 known faults, code ranks them (orchestrator.PLAN_WEIGHTS) and tests the top 3, then the other 2 if all 3 fail (SECOND_ROUND on).
- A hand-over is a case the scripted investigator finished after a model failure; its verdict counts. Accuracy by run, 95% bootstrap interval.

| method | known: names the fault | unknown: nothing known fits |
|---|---|---|
| faultlab (scripted) | 95% [86%-100%] (n=21) | 53% [27%-80%] (n=15) |
| faultlab (top-3 agent, second round) | 95% [86%-100%] (n=21) | 53% [27%-80%] (n=15) |

Agent, per case: hand-overs 0 of 36; model calls 2.2; tokens 3588; hypotheses tested 3.3; model quotes that failed to verify and fell back to a retrieved passage 29 of 180.
Physics ruled out the true cause in 0 known cases (must be 0).

faultlab (scripted) per fault: IDV 2 100%; IDV 4 100%; IDV 6 100%; IDV 8 100%; IDV 10 100%; IDV 12 67% (said no known mechanism fits); IDV 14 100%; IDV 1 0% (said idv8, idv8, idv8); IDV 5 0% (said idv10, idv12, idv12); IDV 7 100%; IDV 11 100%; IDV 13 67% (said idv10)

faultlab (top-3 agent, second round) per fault: IDV 2 100%; IDV 4 100%; IDV 6 100%; IDV 8 100%; IDV 10 100%; IDV 12 67% (said no known mechanism fits); IDV 14 100%; IDV 1 0% (said idv8, idv8, idv8); IDV 5 0% (said idv10, idv12, idv12); IDV 7 100%; IDV 11 100%; IDV 13 67% (said idv10)
