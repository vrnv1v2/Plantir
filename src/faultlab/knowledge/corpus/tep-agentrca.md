---
id: agentrca
title: Agentic Root Cause Analysis through Evidence-Grounded Reasoning without Fault Samples
authors: Amaury Wei, Olga Fink
year: 2026
url: https://arxiv.org/abs/2607.22385
license: CC BY-NC-ND 4.0
kind: paper
plant: tep
content: abstract and short verbatim excerpts (license does not allow derivatives; full text not stored)
---

## Abstract

Diagnosing the root cause of anomalies is essential for safe and reliable industrial operation. Despite extensive sensor instrumentation, identifying abnormal behavior and determining its underlying physical root cause remain challenging. Existing data-driven approaches aim to automate this process, but often provide limited justification for their diagnoses and rely on labeled examples of faulty operation that are scarce in industrial settings. To address this gap, we propose AgentRCA, an agentic framework for evidence-grounded root cause analysis. AgentRCA operates without labeled examples of faulty operation, using normal-operation data and natural-language descriptions of candidate fault mechanisms. Rather than learning fault-specific mappings, AgentRCA performs inference-time reasoning by combining a data-driven digital twin (modeling normal system behavior) with a tool-augmented large language model. The agent evaluates competing physical fault hypotheses using quantitative diagnostic evidence and engineering knowledge, producing ranked diagnoses with traceable, natural-language justifications. Evaluations on a real-world multiphase-flow facility and a large-scale chemical plant demonstrate competitive diagnostic performance when labeled fault data are scarce. Ablation studies highlight the importance of quantitative evidence and structured engineering knowledge. These results establish AgentRCA as a framework for diagnosing industrial faults from normal-operation data while making the evidence underlying each diagnosis explicit and inspectable. Code available at https://github.com/AmauryWEI/agentrca.

## Excerpt: errors on TEP (Section 5)

Fig. 9A shows that AgentRCA diagnoses step-type faults (Faults 1, 4, 7), Fault 10, and valve sticking (Fault 14) almost perfectly, while errors concentrate on faults involving random variations or slow drifts (Faults 8, 12, 13). These errors are also consistent across runs, with 72% of misdiagnoses occurring on windows incorrectly classified in every run. Normal operation is particularly difficult to identify, with only 27% Top-1 accuracy, indicating a tendency to predict faults even for normal windows. One possible explanation is the imbalance in the diagnosis-specific prompt, which devotes substantially more information to fault mechanisms than to normal operation. Top-2 accuracy recovers many errors, particularly for Fault 8 (47% to 90%) and Fault 11 (77% to 100%), but provides more limited improvement for Faults 12 and 13 and none for normal operation.

Fig. 9B shows a representative error. For a Fault 11 window, the agent identifies abnormal behavior in the reactor cooling circuit but attributes an upward trend in the cooling water flow setpoint to valve sticking (Fault 14), rather than a response to varying inlet temperature. Although the true fault is ranked second, the trace makes the competing physical interpretations and the evidence behind the incorrect ranking examinable. This example illustrates the difficulty of distinguishing fault mechanisms that produce similar responses under closed-loop control.
