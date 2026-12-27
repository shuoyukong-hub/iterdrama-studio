from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class AgentEvent:
    agent: str
    action: str
    input_summary: str
    output_summary: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CollaborationTrace:
    """Structured trace for the multi-model/agentic ATTS pipeline."""

    def __init__(self, objective: str = "multi-character narrative generation"):
        self.objective = objective
        self.events: List[AgentEvent] = []

    def record(
        self,
        agent: str,
        action: str,
        input_summary: str,
        output_summary: str,
        **metadata: Any,
    ) -> None:
        self.events.append(
            AgentEvent(
                agent=agent,
                action=action,
                input_summary=input_summary,
                output_summary=output_summary,
                metadata=metadata,
            )
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "objective": self.objective,
            "event_count": len(self.events),
            "agents": sorted({event.agent for event in self.events}),
            "events": [event.as_dict() for event in self.events],
        }

    def save(self, path: str | Path) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.as_dict(), f, ensure_ascii=False, indent=2)
        return str(path)


class AgentRole:
    WRITER = "WriterAgent"
    EVALUATOR = "EvaluatorAgent"
    EMOTION_PLANNER = "EmotionPlannerAgent"
    CASTING = "CastingAgent"
    SYNTHESIS = "SynthesisTool"


def summarize_story(story: Any) -> str:
    title = getattr(story, "title", "untitled")
    characters = getattr(story, "characters", [])
    segments = getattr(story, "segments", [])
    dialogue_ratio = getattr(story, "dialogue_ratio", 0.0)
    return (
        f"title={title}; characters={len(characters)}; "
        f"segments={len(segments)}; dialogue_ratio={dialogue_ratio:.0%}"
    )


def summarize_evaluation(evaluation: Any) -> str:
    score = getattr(evaluation, "overall_score", None)
    threshold = getattr(evaluation, "pass_threshold", None)
    passed = getattr(evaluation, "passed", None)
    return f"score={score}; threshold={threshold}; passed={passed}"
