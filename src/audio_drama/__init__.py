from ._version import __version__
from .generator import generate_story, refine_story, Story, Segment, CharacterSpec
from .evaluator import evaluate_story, Evaluation, EvaluationIssue
from .orchestrator import run_loop, OrchestratorResult
from .voice_binder import bind_voices
from .agents import AgentRole, CollaborationTrace, AgentEvent

def _get_synthesize_story():
    from .atts_bridge import synthesize_story as _synth, SynthesisResult as _SR
    return _synth, _SR

__all__ = [
    "generate_story",
    "refine_story",
    "Story",
    "Segment",
    "CharacterSpec",
    "evaluate_story",
    "Evaluation",
    "EvaluationIssue",
    "run_loop",
    "OrchestratorResult",
    "bind_voices",
    "AgentRole",
    "CollaborationTrace",
    "AgentEvent",
]
