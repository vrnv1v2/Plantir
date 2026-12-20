"""The investigation: everything known about one anomaly, and how it was learned.

One object carries the case from alarm to conclusion. Tools read and write it
through the registry, never directly, so the notebook below is a complete and
honest record of how the conclusion was reached.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from faultlab.science.compare import Comparator
from faultlab.science.detect import Alarm, PCAMonitor
from faultlab.science.hypothesis import Belief, Hypothesis
from faultlab.science.physics import CheckResult


@dataclass
class NotebookEntry:
    step: str                 # detect | read | screen | experiment | discriminate | conclude
    text: str
    data: dict = field(default_factory=dict)


@dataclass
class Investigation:
    """State of one anomaly investigation."""

    observed: pd.DataFrame
    monitor: PCAMonitor
    baseline: pd.DataFrame
    corpus: Any                                   # knowledge.corpus.Corpus
    simulator: Any                                # plant.backends.Simulator
    truth: str | None = None                      # only set in evaluation
    plant: str = "cstr"                           # cstr | tep, see plant/catalog.py

    alarm: Alarm | None = None
    checks: list[CheckResult] = field(default_factory=list)
    hypotheses: dict[str, Hypothesis] = field(default_factory=dict)
    belief: Belief = field(default_factory=Belief)
    simulations: dict[str, pd.DataFrame] = field(default_factory=dict)
    fits: dict[str, Any] = field(default_factory=dict)
    notebook: list[NotebookEntry] = field(default_factory=list)
    experiments_run: int = 0
    conclusion: dict | None = None
    # "No known mechanism fits" (tools/unknown.py:declare_unknown), then the
    # agent's own idea and how its predictions fared. Never a conclusion.
    unknown: dict | None = None
    new_cause: dict | None = None
    abstain_sigma: float | None = None            # the cutoff; science/abstain.py:cutoff
    agent_steps: list[dict] = field(default_factory=list)   # model-driven runs only
    tokens: int = 0
    fallback: str | None = None                   # why the scripted investigator took over
    model: str = ""                               # the model's name, model-driven runs only
    replies: dict[str, int] = field(default_factory=dict)   # reply origin (live | cache) -> count
    # Plan-then-test runs only: the ranked hypotheses with every score component,
    # and the operator report the model wrote from the tool results.
    plan: list[dict] = field(default_factory=list)
    model_report: str = ""
    _comparator: Comparator | None = None

    # ------------------------------------------------------------------ #
    def note(self, step: str, text: str, **data) -> None:
        self.notebook.append(NotebookEntry(step, text, data))

    @property
    def onset_hours(self) -> float:
        if self.alarm and self.alarm.onset_hours is not None:
            return self.alarm.onset_hours
        return float(self.observed.index[len(self.observed) // 3])

    def comparator(self) -> Comparator:
        if self._comparator is None:
            weights = self.alarm.contributions if self.alarm else None
            # Recorded runs are compared on evidence windows. The CSTR keeps the
            # mean-shift comparison its fixed abstain threshold was set for.
            windowed = getattr(self.simulator, "recorded", False)
            self._comparator = Comparator(self.baseline, weights=weights,
                                          monitor=self.monitor if windowed else None)
        return self._comparator

    @property
    def sigma(self) -> pd.Series:
        return self.comparator().sigma

    def live_hypotheses(self) -> list[str]:
        """Hypotheses still in contention: proposed and not ruled out."""
        return [h for h in self.hypotheses if h not in self.belief.rejected]

    @property
    def model_source(self) -> str:
        """Where the model's part of this case came from, for every report and trace.

        Handed over beats replayed beats live: a case the scripted investigator
        finished is reported as that, whatever the model did before it.
        """
        if self.fallback:
            return "handed over to scripted"
        if not self.agent_steps:
            return "scripted (no model)"
        if self.replies.get("cache"):
            if self.replies.get("live"):
                return f"live: {self.model}, partly replayed from cache"
            return "replayed from cache"
        return f"live: {self.model}"

    def transcript(self) -> str:
        lines = []
        for e in self.notebook:
            lines.append(f"[{e.step}] {e.text}")
        return "\n".join(lines)
