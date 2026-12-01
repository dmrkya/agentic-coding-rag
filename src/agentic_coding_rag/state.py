"""Shared state and typed records for the agent workflow."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievedPassage:
    """A documentation excerpt and the metadata needed to cite it."""

    text: str
    source: str
    section: str | None = None
    page: int | None = None
    score: float | None = None


@dataclass
class AgentState:
    """Data carried between model and tool steps in one task."""

    task: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[RetrievedPassage] = field(default_factory=list)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    final_answer: str | None = None
