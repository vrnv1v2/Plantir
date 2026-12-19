"""Tool registry: the only way an agent reads or changes anything.

Lifted from Saathi, where the pattern earned its keep: a tool is declared once
with a schema and a handler, and `execute_tool` is the single place where input
is validated, permission is checked, approval is enforced and an audit record is
written. A model cannot reach past it, so "the model decided to" is never an
explanation for something that happened.

    @define_tool(name="run_experiment", description=..., inputs=RunExperiment,
                 agents=["experimenter"], mutates=True, requires_approval=True)
    def run_experiment(args, ctx): ...

Two rules this file enforces that the rest of the system relies on:

  * A tool marked `requires_approval` will not run unless the context carries an
    approval for that exact call. There is no flag a model can set to skip it.
  * Every call is recorded, inputs and outcome, whether it succeeded or not.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

_TOOLS: dict[str, "ToolDef"] = {}


@dataclass
class ToolDef:
    name: str
    description: str
    inputs: type[BaseModel]
    handler: Callable[[BaseModel, "ToolContext"], Any]
    agents: tuple[str, ...] = ()
    mutates: bool = False
    requires_approval: bool = False

    def available_to(self, agent: str) -> bool:
        return self.agents == ("*",) or agent in self.agents


@dataclass
class AuditRecord:
    id: str
    at: float
    actor: str
    tool: str
    inputs: dict
    outcome: str                     # ok | invalid | denied | error
    detail: str = ""

    def line(self) -> str:
        return f"[{self.outcome:7}] {self.actor:18} {self.tool:24} {json.dumps(self.inputs, default=str)[:90]}"


@dataclass
class ToolContext:
    """Everything a tool is allowed to touch. Handlers get no globals."""

    case: Any                                  # the Investigation being worked on
    actor: str = "agent:orchestrator"
    approvals: set[str] = field(default_factory=set)
    audit_log: list[AuditRecord] = field(default_factory=list)
    services: dict[str, Any] = field(default_factory=dict)
    # When set, the only tools this context may call (the model-driven loop sets
    # it from agents.AGENT_TOOLS). None means no limit beyond the tool's own.
    allowed: set[str] | None = None

    def audit(self, tool: str, inputs: dict, outcome: str, detail: str = "") -> AuditRecord:
        rec = AuditRecord(uuid.uuid4().hex[:8], time.time(), self.actor, tool, inputs, outcome, detail)
        self.audit_log.append(rec)
        return rec

    def grant(self, tool: str) -> None:
        """Record an operator's approval for one kind of action."""
        self.approvals.add(tool)

    def revoke(self, tool: str) -> None:
        """Withdraw an approval, so the next call of that tool needs a new one."""
        self.approvals.discard(tool)


class ToolError(Exception):
    pass


def define_tool(*, name: str, description: str, inputs: type[BaseModel],
                agents: list[str] | tuple[str, ...] = (), mutates: bool = False,
                requires_approval: bool = False):
    """Register a tool. Import-time; duplicates are a programming error."""
    if name in _TOOLS:
        raise ValueError(f"duplicate tool {name!r}")
    if requires_approval and not mutates:
        raise ValueError(f"tool {name!r}: approval only makes sense for a tool that changes something")

    def wrap(fn: Callable[[BaseModel, ToolContext], Any]) -> Callable:
        _TOOLS[name] = ToolDef(name, description, inputs, fn, tuple(agents), mutates, requires_approval)
        return fn

    return wrap


def get_tool(name: str) -> ToolDef | None:
    return _TOOLS.get(name)


def all_tools() -> list[ToolDef]:
    return list(_TOOLS.values())


def tools_for_agent(agent: str) -> list[ToolDef]:
    return [t for t in _TOOLS.values() if t.available_to(agent)]


def tool_schemas(agent: str) -> list[dict]:
    """OpenAI / Anthropic style function schemas for one agent's tools."""
    out = []
    for t in tools_for_agent(agent):
        schema = t.inputs.model_json_schema()
        schema.pop("title", None)
        out.append({"name": t.name, "description": t.description, "input_schema": schema})
    return out


def execute_tool(name: str, raw: dict, ctx: ToolContext) -> dict:
    """Run a tool with full enforcement. Never raises for an expected failure.

    Returns {"ok": True, "data": ...} or {"ok": False, "error": {...}}.
    """
    tool = _TOOLS.get(name)
    if tool is None:
        ctx.audit(name, raw, "invalid", "unknown tool")
        return _fail("unknown_tool", f"There is no tool called {name!r}.")

    agent = ctx.actor.split(":", 1)[-1]
    if ctx.allowed is not None and name not in ctx.allowed:
        ctx.audit(name, raw, "denied", "not in this agent's tool list")
        return _fail("not_permitted", f"{name!r} is not one of your tools. You may call: "
                                      + ", ".join(sorted(ctx.allowed)) + ".")
    if not tool.available_to(agent):
        ctx.audit(name, raw, "denied", f"{agent} may not call this tool")
        return _fail("not_permitted", f"The {agent} agent may not call {name!r}.")

    try:
        args = tool.inputs.model_validate(raw or {})
    except ValidationError as exc:
        ctx.audit(name, raw, "invalid", exc.errors()[0].get("msg", "invalid input"))
        return _fail("invalid_input", f"{name}: {exc.errors()[0].get('msg', 'invalid input')}")

    # Approval gate. Deliberately checked here and nowhere else, so no caller
    # can route around it and no model can argue its way past it.
    if tool.requires_approval and name not in ctx.approvals:
        ctx.audit(name, raw, "denied", "awaiting operator approval")
        return _fail(
            "approval_required",
            f"{name} changes the plant and needs an operator's approval before it runs.",
        )

    try:
        data = tool.handler(args, ctx)
    except ToolError as exc:
        ctx.audit(name, args.model_dump(), "error", str(exc))
        return _fail("tool_error", str(exc))
    except Exception as exc:  # noqa: BLE001 - a broken tool must not kill the run
        ctx.audit(name, args.model_dump(), "error", repr(exc))
        return _fail("tool_error", f"{name} failed: {exc}")

    ctx.audit(name, args.model_dump(), "ok")
    return {"ok": True, "data": data}


def _fail(code: str, message: str) -> dict:
    return {"ok": False, "error": {"code": code, "message": message}}


def load_tools() -> None:
    """Import every tool module so their decorators run."""
    from faultlab.tools import (  # noqa: F401
        analysis, classify, experiments, fixes, health, knowledge, limits, observation, recommend, unknown,
    )
