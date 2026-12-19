"""A hypothesis is a claim with a citation, a simulatable mechanism, and a prediction.

Nothing enters the belief set without all three. That rule is what stops the
agent from "explaining" an anomaly with a plausible story it cannot test.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Where a claim came from. Checked against the corpus before it is accepted."""
    source_id: str = Field(description="id of a document in the knowledge corpus")
    quote: str = Field(description="verbatim span from that document")


class Hypothesis(BaseModel):
    """One candidate mechanism for the observed anomaly."""

    id: str = Field(description="disturbance key the simulator understands, e.g. reactor_fouling")
    mechanism: str = Field(description="one sentence: the physical cause and how it propagates")
    prediction: str = Field(description="what else must be true if this is the cause")
    kind: str = Field(default="process", description="process | sensor | actuator")
    citations: list[Citation] = Field(default_factory=list)
    prior: float = Field(default=0.0, ge=0.0, description="unnormalised prior weight")
    prior_source: str = Field(default="", description="document whose support set the prior")

    def label(self) -> str:
        return self.id.replace("_", " ")


@dataclass
class Belief:
    """Posterior over hypotheses, plus the evidence that produced it."""

    probabilities: dict[str, float] = field(default_factory=dict)
    log_likelihood: dict[str, float] = field(default_factory=dict)
    experiments: int = 0
    rejected: dict[str, str] = field(default_factory=dict)   # id -> reason

    def ranked(self) -> list[tuple[str, float]]:
        return sorted(self.probabilities.items(), key=lambda kv: -kv[1])

    def top(self) -> tuple[str, float] | None:
        r = self.ranked()
        return r[0] if r else None

    def margin(self) -> float:
        """Gap between the leader and the runner-up. Small means keep experimenting."""
        r = self.ranked()
        if len(r) < 2:
            return 1.0 if r else 0.0
        return r[0][1] - r[1][1]

    def contenders(self, k: int = 2) -> list[str]:
        return [h for h, _ in self.ranked()[:k]]
