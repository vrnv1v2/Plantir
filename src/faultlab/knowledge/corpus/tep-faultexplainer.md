---
id: faultexplainer
title: FaultExplainer: Leveraging Large Language Models for Interpretable Fault Detection and Diagnosis
authors: Abdullah Khan, Rahul Nahar, Hao Chen, Gonzalo E. Constante Flores, Can Li
year: 2024
url: https://arxiv.org/abs/2412.14492
license: CC BY-NC-ND 4.0
kind: paper
plant: tep
content: abstract and short verbatim excerpts (license does not allow derivatives; full text not stored)
---

## Abstract

Machine learning algorithms are increasingly being applied to fault detection and diagnosis (FDD) in chemical processes. However, existing data-driven FDD platforms often lack interpretability for process operators and struggle to identify root causes of previously unseen faults. This paper presents FaultExplainer, an interactive tool designed to improve fault detection, diagnosis, and explanation in the Tennessee Eastman Process (TEP). FaultExplainer integrates real-time sensor data visualization, Principal Component Analysis (PCA)-based fault detection, and identification of top contributing variables within an interactive user interface powered by large language models (LLMs). We evaluate the LLMs' reasoning capabilities in two scenarios: one where historical root causes are provided, and one where they are not to mimic the challenge of previously unseen faults. Experimental results using GPT-4o and o1-preview models demonstrate the system's strengths in generating plausible and actionable explanations, while also highlighting its limitations, including reliance on PCA-selected features and occasional hallucinations.

## Excerpt: the Tennessee Eastman process (Section 2)

We use the Tennessee Eastman Process (TEP)(Downs and Vogel, 1993) to demonstrate our method. TEP is a widely recognized benchmark for process control research and simulates an industrial plant with five major units and eight components. The process includes a reactor, condenser, compressor, separator, and stripper, producing liquid products through exothermic reactions. TEP features 41 measured and 12 manipulated variables, including feed rates, pressures, temperatures, and valve positions. Fault detection is critical in TEP, which has 21 preprogrammed faults, such as step changes in process variables or changes in reaction kinetics. Among these, 15 of the faults have known root causes. Faults are generated through a simulation program that operates under closed-loop conditions with a plant-wide control scheme. This setup allows for a realistic evaluation of fault detection methods, making TEP an ideal testbed for assessing various process monitoring techniques.

## Excerpt: the 15 root causes (Section 4)

The first prompt includes a predefined list of 15 root causes shown in the first column of Table 1, retrieved from the original TEP paper (Downs and Vogel, 1993). This list acts as a constrained search space for the LLM, mimicking the scenario where the faults lie within historically encountered faults.

## Excerpt: Table 1, fault descriptions as listed (first column only)

Fault 1 A/C Feed Ratio, B Composition Constant (Stream 4) & Step (alias 8)

Fault 2 B Composition, A/C Ratio Constant (Stream 4) & Step (alias 8)

Fault 3 D Feed Temperature (Stream 2) & Step (alias 9)

Fault 4 Reactor Cooling Water Inlet Temperature & Step (alias 11,14)

Fault 5 Condenser Cooling Water Inlet Temperature & Step (alias 12,15)

Fault 6 A Feed Loss (Stream 1) & Step

Fault 7 C Header Pressure Loss - Reduced Availability (Stream 4) & Step

Fault 8 A, B, C Feed Composition (Stream 4) & Random Variation (alias 1,2)

Fault 9 D Feed Temperature (Stream 2) & Random Variation (alias 3)

Fault 10 C Feed Temperature (Stream 4) & Random Variation

Fault 11 Reactor Cooling Water Inlet Temperature & Random Variation (alias 4,14)

Fault 12 Condenser Cooling Water Inlet Temperature & Random Variation (alias 5, 15)

Fault 13 Reaction Kinetics & Slow Drift

Fault 14 Reactor Cooling Water Valve & Sticking (alias 4, 11)

Fault 15 Condenser Cooling Water Valve & Sticking (alias 5, 15)
