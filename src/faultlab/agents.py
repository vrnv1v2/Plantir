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
2. Call classify for a first ranking if available. Treat it as a suggestion, not an answer.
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
    "get_alarm", "classify", "search_literature", "propose_hypothesis", "run_experiment",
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
