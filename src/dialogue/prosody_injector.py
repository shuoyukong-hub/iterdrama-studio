"""
韵律注入器：根据语义分析结果，在合成文本中插入 CV3 韵律标记。

支持的 CV3 标记：
  [breath]      — 换气停顿
  [quick_breath]— 快速换气
  [laughter]    — 笑声
  [sigh]        — 叹息
  [cry]         — 哭腔抽泣
  [sniffle]     — 吸鼻子
  <strong>...</strong> — 重读强调

输入：语义分析结果 (emotion, intensity, speech_rate, tone, context_note) + 原始文本
输出：嵌入了韵律标记的文本

用法：
    from prosody_injector import inject_prosody
    rich_text, applied = inject_prosody(segment.text, semantic)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, TYPE_CHECKING

if TYPE_CHECKING:
    from .Dialogue_Parser import SemanticAnalysisResult


# ── 韵律规则定义 ────────────────────────────────────────────

@dataclass
class ProsodyRule:
    """单条韵律规则：条件匹配 → 标记注入"""
    name: str
    marker: str                           # 要插入的标记，如 "[breath]", "<strong>"
    condition_tone_words: List[str] = field(default_factory=list)
    condition_context_words: List[str] = field(default_factory=list)
    condition_emotions: List[str] = field(default_factory=list)
    condition_speech_rates: List[str] = field(default_factory=list)
    min_intensity: float = 0.0
    placement: str = "pre"                # "pre" | "post" | "wrap" | "replace_punct"

    def matches(self, semantic: "SemanticAnalysisResult") -> bool:
        """检查语义分析结果是否满足此规则的所有条件。"""
        tone_lower = semantic.tone.lower()
        context_lower = semantic.context_note.lower()
        emotion_lower = semantic.emotion.lower()

        if self.condition_tone_words:
            if not any(w in tone_lower for w in self.condition_tone_words):
                return False
        if self.condition_context_words:
            if not any(w in context_lower for w in self.condition_context_words):
                return False
        if self.condition_emotions:
            if not any(e in emotion_lower for e in self.condition_emotions):
                return False
        if self.condition_speech_rates:
            if semantic.speech_rate not in self.condition_speech_rates:
                return False
        if semantic.emotion_intensity < self.min_intensity:
            return False
        return True


# ── 核心规则集 ──────────────────────────────────────────────

PROSODY_RULES: List[ProsodyRule] = [
    # ═══ 换气 / 停顿 ═══
    ProsodyRule(
        name="hesitation_breath",
        marker="[breath]",
        condition_context_words=["迟疑", "犹豫", "支吾"],
        placement="pre",
    ),
    ProsodyRule(
        name="sob_breath",
        marker="[breath]",
        condition_context_words=["哽咽", "抽泣", "呜咽"],
        placement="pre",
    ),
    ProsodyRule(
        name="sigh_emotion",
        marker="[sigh]",
        condition_emotions=["sad", "悲伤", "伤心", "suppressed_sadness", "压抑悲伤"],
        min_intensity=0.4,
        placement="pre",
    ),
    ProsodyRule(
        name="sigh_tired",
        marker="[sigh]",
        condition_context_words=["叹气", "叹息", "疲惫", "无奈"],
        placement="pre",
    ),
    ProsodyRule(
        name="cry_intense",
        marker="[cry]",
        condition_emotions=["sad", "悲伤", "伤心"],
        min_intensity=0.75,
        placement="pre",
    ),
    ProsodyRule(
        name="quick_breath_excited",
        marker="[quick_breath]",
        condition_emotions=["excited", "兴奋", "happy", "开心"],
        min_intensity=0.6,
        placement="pre",
    ),

    # ═══ 笑声 ═══
    ProsodyRule(
        name="laughter_happy",
        marker="[laughter]",
        condition_emotions=["happy", "开心", "excited", "兴奋"],
        min_intensity=0.5,
        placement="pre",
    ),
    ProsodyRule(
        name="laughter_teasing",
        marker="[laughter]",
        condition_context_words=["戏谑", "调笑", "逗", "玩味"],
        placement="pre",
    ),
    ProsodyRule(
        name="laughter_awkward",
        marker="[laughter]",
        condition_context_words=["干笑", "尬笑", "讪笑"],
        placement="pre",
    ),

    # ═══ 重读强调 ═══
    ProsodyRule(
        name="strong_intense",
        marker="<strong>",
        condition_emotions=["angry", "生气", "愤怒", "excited", "兴奋"],
        min_intensity=0.7,
        placement="wrap",
    ),
    ProsodyRule(
        name="strong_deliberate",
        marker="<strong>",
        condition_context_words=["强调", "斩钉截铁", "一字一顿", "郑重"],
        placement="wrap",
    ),

    # ═══ 语速感知 ═══
    ProsodyRule(
        name="fast_breath",
        marker="[quick_breath]",
        condition_speech_rates=["fast"],
        condition_context_words=["急促", "慌张", "慌乱", "急"],
        placement="pre",
    ),
    ProsodyRule(
        name="slow_breath",
        marker="[breath]",
        condition_speech_rates=["slow"],
        min_intensity=0.7,
        placement="pre",
    ),

    # ═══ 特殊情绪 ═══
    ProsodyRule(
        name="sniffle_suppressed",
        marker="[sniffle]",
        condition_emotions=["suppressed_sadness", "压抑悲伤"],
        min_intensity=0.5,
        placement="pre",
    ),
    ProsodyRule(
        name="sniffle_held_back",
        marker="[sniffle]",
        condition_context_words=["忍住", "憋着", "委屈"],
        placement="pre",
    ),
    ProsodyRule(
        name="sigh_tender",
        marker="[sigh]",
        condition_emotions=["tender", "温柔"],
        condition_context_words=["感慨", "感伤", "怀念"],
        placement="pre",
    ),
    ProsodyRule(
        name="anger_cutoff",
        marker="<strong>",
        condition_emotions=["angry", "生气", "愤怒"],
        condition_context_words=["打断", "打断", "制止", "喝止"],
        placement="wrap",
    ),
    ProsodyRule(
        name="fear_breath",
        marker="[quick_breath]",
        condition_emotions=["fearful", "害怕", "anxious", "焦虑"],
        min_intensity=0.6,
        placement="pre",
    ),
    ProsodyRule(
        name="surprise_breath",
        marker="[quick_breath]",
        condition_emotions=["surprised", "惊讶"],
        min_intensity=0.5,
        placement="pre",
    ),
    ProsodyRule(
        name="tender_doting",
        marker="[sigh]",
        condition_emotions=["宠溺", "温柔", "tender"],
        condition_context_words=["宠", "疼"],
        placement="pre",
    ),
    ProsodyRule(
        name="grievance_cry",
        marker="[sniffle]",
        condition_emotions=["委屈"],
        min_intensity=0.4,
        placement="pre",
    ),
    ProsodyRule(
        name="coquettish_breath",
        marker="[quick_breath]",
        condition_emotions=["撒娇"],
        placement="pre",
    ),
    ProsodyRule(
        name="gratitude_warmth",
        marker="[sigh]",
        condition_emotions=["感激"],
        min_intensity=0.5,
        placement="pre",
    ),
    ProsodyRule(
        name="solemn_breath",
        marker="[breath]",
        condition_emotions=["严肃"],
        condition_context_words=["宣布", "宣告", "郑重"],
        placement="pre",
    ),
    ProsodyRule(
        name="disgust_sniff",
        marker="[quick_breath]",
        condition_emotions=["厌恶"],
        condition_context_words=["恶心", "嫌弃"],
        placement="pre",
    ),
    ProsodyRule(
        name="mocking_laugh",
        marker="[laughter]",
        condition_emotions=["嘲讽", "轻蔑"],
        condition_context_words=["哼", "讥", "耻"],
        placement="pre",
    ),
    ProsodyRule(
        name="proud_declare",
        marker="[breath]",
        condition_emotions=["得意"],
        condition_context_words=["宣布", "宣告"],
        placement="pre",
    ),
    ProsodyRule(
        name="tired_sigh",
        marker="[sigh]",
        condition_emotions=["疲惫"],
        placement="pre",
    ),
    ProsodyRule(
        name="perplexed_breath",
        marker="[breath]",
        condition_emotions=["疑惑"],
        condition_context_words=["不解", "困惑"],
        placement="pre",
    ),
]

# ── 公共 API ────────────────────────────────────────────────

def inject_prosody(
    text: str,
    semantic: Any,  # SemanticAnalysisResult (避免循环导入)
    *,
    max_markers: int = 3,
) -> tuple[str, List[str]]:
    """在文本中注入 CV3 韵律标记。

    Args:
        text: 原始合成文本
        semantic: 语义分析结果 (SemanticAnalysisResult)
        max_markers: 最多注入的标记数量（防止过度标记）

    Returns:
        (rich_text, applied_markers): 注入后的文本和应用了的标记名列表
    """
    applied: List[ProsodyRule] = []
    text_stripped = text.strip()

    # 匹配规则（按优先级，最多 max_markers 条）
    for rule in PROSODY_RULES:
        if len(applied) >= max_markers:
            break
        if rule.matches(semantic):
            # 去重：同一类标记只应用一次
            if not any(r.marker == rule.marker for r in applied):
                applied.append(rule)

    if not applied:
        if _should_inject_tail_punctuation(text_stripped, semantic):
            return (_apply_tail_punctuation(text_stripped, semantic), ["tail_punctuation"])
        return (text, [])

    result = text_stripped
    marker_names = []

    for rule in applied:
        marker_names.append(rule.name)

        if rule.placement == "pre":
            result = f"{rule.marker}{result}"
        elif rule.placement == "post":
            result = f"{result}{rule.marker}"
        elif rule.placement == "wrap":
            result = f"{rule.marker}{result}{rule.marker.replace('<', '</')}"
        elif rule.placement == "replace_punct":
            # 替换句末标点
            result = re.sub(r'[。！？.!?…]+$', rule.marker, result)

    # 尾音处理
    result = _apply_tail_punctuation(result, semantic)

    return (result, marker_names)


def _should_inject_tail_punctuation(
    text: str,
    semantic: Any,
) -> bool:
    """判断是否需要对文本做尾音处理。"""
    emotion_lower = semantic.emotion.lower()
    context_lower = semantic.context_note.lower()

    # 疑问句 → 自然处理
    if text.rstrip().endswith("？"):
        return False
    if "问" in context_lower or "疑问" in context_lower:
        if not text.rstrip().endswith("？"):
            return True

    # 感叹 → 自然保持
    if text.rstrip().endswith("！") or text.rstrip().endswith("!"):
        return False

    return False


def _apply_tail_punctuation(text: str, semantic: Any) -> str:
    """对文本末尾标点做智能处理。"""
    emotion_lower = semantic.emotion.lower()
    context_lower = semantic.context_note.lower()

    # 去掉末尾的 HTML 标记，检查真正的文本末尾
    text_for_check = re.sub(r'</?[^>]+>$', '', text)

    # 感叹情绪 → 确保以感叹号结尾
    excite_emotions = {"excited", "兴奋", "angry", "生气", "愤怒",
                       "surprised", "惊讶", "开心"}
    if emotion_lower in excite_emotions and semantic.emotion_intensity > 0.5:
        if not text_for_check.rstrip()[-1:] in {"！", "!", "？", "?"}:
            return text + "！"

    # 疑问情绪 → 确保以问号结尾
    if "问" in context_lower or "疑问" in context_lower:
        if not text_for_check.rstrip()[-1:] in {"？", "?"}:
            return text + "？"

    return text


def has_prosody_markers(text: str) -> bool:
    """检查文本是否已经包含韵律标记。"""
    markers = [
        r"\[breath\]", r"\[quick_breath\]", r"\[laughter\]",
        r"\[sigh\]", r"\[cry\]", r"\[sniffle\]",
        r"<strong>", r"</strong>",
    ]
    for m in markers:
        if re.search(m, text):
            return True
    return False
