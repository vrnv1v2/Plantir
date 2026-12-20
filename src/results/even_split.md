## TEP even split: known faults vs faults never seen

- Known (the agent learns from their training runs): IDV 2, 4, 6, 8, 10, 12, 14.
- Unknown (never opened while learning): IDV 1, 5, 7, 11, 13. Correct = "no known mechanism fits".
- Cases are recorded testing runs; each faultlab "experiment" is a comparison against recorded training runs of a known fault, not a fresh simulation.
- Every method judges the same evidence window: 5 samples before the alarm to 14 after (1 h), each run cut at its own dynamic-PCA alarm.
- Abstain threshold 2.11 sigma, calibrated on training runs of known faults only.
- Accuracy = correct cases / cases (known: names the true fault; unknown: says nothing known fits; no answer is wrong). 95% bootstrap interval over cases, n = cases per cell.
- Model rows: claude-haiku-5-5, temperature 0; the agent gets 8 tool calls per case, llm-alone one call.

| method | known: names the fault | unknown: nothing known fits |
|---|---|---|
| random | 9% [3%-16%] (n=70) | 0% [0%-0%] (n=50) |
| nearest-signature | 79% [69%-87%] (n=70) | 0% [0%-0%] (n=50) |
| faultlab | 93% [86%-99%] (n=70) | 50% [36%-64%] (n=50) |
| llm-alone | 60% [49%-71%] (n=70) | 42% [28%-56%] (n=50) |
| agent | 93% [86%-99%] (n=70) | 50% [36%-64%] (n=50) |
| xgboost | 96% [90%-100%] (n=70) | 0% [0%-0%] (n=50) |

Same cases, agent vs the scripted investigator (both run experiments on the same library):

| condition | both right | only agent | only faultlab | both wrong |
|---|---|---|---|---|
| known | 65 | 0 | 0 | 5 |
| unknown | 25 | 0 | 0 | 25 |

Same cases, agent (with experiments) vs llm-alone (same model, no experiments):

| condition | both right | only agent | only llm-alone | both wrong |
|---|---|---|---|---|
| known | 39 | 26 | 3 | 2 |
| unknown | 9 | 16 | 12 | 13 |

Total tokens: agent 4,693,610; llm-alone 190,472.

Agent: handed over to the scripted investigator in 60% of cases; accuracy on the cases it finished itself 85% (n=48). Median 8 tool calls, 0.4 refused per case, median 39738 tokens.

Alarm fired in 100% of cases. Physics checks ruled out the true cause in 0 of 70 known cases (must be 0).

faultlab per fault: IDV 2 100%; IDV 4 100%; IDV 6 100%; IDV 8 90% (often said idv10); IDV 10 100%; IDV 12 60% (often said no known mechanism fits); IDV 14 100%; IDV 1 0% (often said idv8); IDV 5 0% (often said idv12); IDV 7 100%; IDV 11 90% (often said idv10); IDV 13 60% (often said idv10)
