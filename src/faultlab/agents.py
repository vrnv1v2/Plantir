"""Agent definitions: instructions and tool access.

One investigator agent today. The registry already scopes tools per agent, so
splitting into specialists later is a change to this file alone.

The instructions say what the agent may not do as plainly as what it should,
because the parts that matter are enforced in code anyway and the prompt should
not imply otherwise.
"""

from __future__ import annotations

AGENT_PROMPT = """\
You are FaultLab, an investigator for the Tennessee Eastman chemical plant. An alarm has fired.
Find the cause by testing hypotheses against evidence, like a careful process engineer.
You start with the alarm (when it fired, which gauges moved, which way, by how much) and a one-hour
evidence window around it. The library holds a set of known faults; only those can be tested.
1. Call get_alarm. In one sentence, say which part of the plant the moved gauges point to and why.
2. Call list_mechanisms for the known faults and their ids. Call classify for a first ranking if
   available. Treat it as a suggestion, not an answer.
3. Propose the 2-4 known faults that best explain what moved, each with a reason tied to specific
   gauges and a supporting passage from search_literature.
4. Test them with run_experiment, most likely first. Read each fit score.
5. If two fit closely, call design_discriminating_experiment and explain which gauge separates them.
6. Conclude only a fault that was tested and passes. Never conclude from reasoning alone.
7. If every tested fault fails, call declare_unknown, then propose_new_cause: a plant area, a
   cause, and 3-5 predictions (gauge, up, down or varies) that must hold if you are right, chosen
   to distinguish your idea from the faults you rejected. Predictions are tested on the evidence
   window (get_alarm gives each reading's window mean and spread), not the alarm moment. For a
   cause that makes a reading fluctuate, predict 'varies'. Then call test_predictions and report
   honestly which held.
8. Finish with recommend_actions. You never change the plant; the operator approves every action.
Use only gauge names that exist. Every claim must point to a tool result. If a tool refuses, read
why and adjust. One or two sentences per reason.
"""

# Exactly the tools the model may call. Enforced in tools/registry.py:execute_tool
# through ToolContext.allowed, not by the prompt. apply_action is not here: the
# loop never changes the plant. The physics checks are not here either: the loop
# runs them in code, so the model cannot skip them.
AGENT_TOOLS = (
    "get_alarm", "list_mechanisms", "classify", "search_literature", "propose_hypothesis", "run_experiment",
    "design_discriminating_experiment", "get_belief", "conclude", "declare_unknown",
    "propose_new_cause", "test_predictions", "recommend_actions",
)

# The reply format the loop parses. Kept out of AGENT_PROMPT so the prompt stays as written.
REPLY_FORMAT = """\
Reply with one JSON object and nothing else:
  {"tool": "<one tool name from the list>", "input": {...}, "reason": "<one or two sentences>"}
"""

AGENTS: dict[str, dict] = {
    "investigator": {"name": "investigator", "system": AGENT_PROMPT, "tools": AGENT_TOOLS},
}


# --------------------------------------------------------------------------- #
# Plan-then-test agent (orchestrator.investigate_plan_then_test): at most three
# model calls. The model proposes and explains; code ranks, tests and decides.
# --------------------------------------------------------------------------- #
PLAN_SYSTEM = """\
You are FaultLab, an investigator for a chemical plant. An alarm has fired. You help a process
engineer by proposing causes and explaining evidence. You do not decide anything: code ranks your
proposals together with a classifier and the literature, tests the top ones against recorded or
simulated data, and decides the verdict from the fits and the physics checks. Use only the ids,
gauge names and passages you are given. Answer with one JSON object and nothing else.
"""

PLAN_GENERATE = """\
{alarm}

Physics checks (code, already run):
{physics}

Classifier's ranking (a suggestion trained on the known faults only; it cannot say none fits):
{classifier}

Retrieved passages (cite only these, word for word):
{passages}

Known faults (the only ones that can be tested):
{faults}

Propose exactly 5 distinct known faults, most likely first, to be tested. For each: a reason tied
to specific gauges above, and a supporting quote copied exactly from one passage, with its
source_id. Reply with JSON only:
{{"hypotheses": [{{"id": "<known fault id>", "rank": 1, "reason": "<one or two sentences>",
  "source_id": "<passage source_id>", "quote": "<exact words from that passage>"}}, ... 5 items]}}
"""

PLAN_NEW_CAUSE = """\
{alarm}

Physics checks:
{physics}

Known faults tested, each against the cutoff of {cutoff:.2f} sigma (a fit above it does not match):
{tested}

Verdict (decided by code): no known mechanism fits.

Propose one cause outside the known faults: a plant area, the cause, why the evidence points there,
and 3-5 predictions that must hold over the evidence window if you are right, chosen to set your
idea apart from the faults that failed. A prediction is a reading id and a direction: "up" or
"down" (its window mean moved that way), or "varies" (it fluctuates more than normal).
Readings you may use:
{readings}

Reply with JSON only:
{{"plant_area": "<one of {areas}>", "cause": "<short phrase>", "reasoning": "<one or two sentences>",
  "predictions": [{{"variable": "<reading id>", "direction": "up|down|varies"}}, ...]}}
"""

PLAN_REPORT = """\
Write the operator's report for this investigation, from these tool results only. Say what the
verdict is and why, which faults were tested and how each fit against the cutoff, what the physics
checks found, and, if there is one, how the proposed new cause's predictions fared. Plain words,
at most 150 words. Do not add numbers that are not below, and do not recommend plant changes.

{results}

Reply with JSON only: {{"report": "<the report>"}}
"""
