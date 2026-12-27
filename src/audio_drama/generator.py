from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from typing import Optional as _Optional

from openai import OpenAI as _OpenAI

from dialogue.Voice_Prompt import llm_chat
from .model_router import get_client, get_model, is_permanent_api_error
from .utils import extract_json_object


GENERATOR_SYSTEM_PROMPT = """你是一个专业的多角色有声小说作家。你的故事将被 多角色 TTS 引擎合成为有声小说。

任务：根据给定的故事前提和角色设定，创作一个多角色对话故事，输出结构化 JSON。

硬性规则（必须严格遵守）：
1. 只输出一个 JSON 对象，不要输出任何解释、Markdown 围栏、注释、思考过程。
2. JSON 必须包含三个顶层键：title, characters, segments。
3. title：故事标题（字符串）。
4. characters：角色数组，每个角色必须包含：
   - name：角色主名称（如 "老陈"）
   - aliases：角色别名数组（如 ["老陈", "他", "陈师傅"]）
   - gender：male / female / unknown
   - age_band：child / teen / young_adult / adult / middle_aged / elderly / unknown
   - personality：简短性格描述（如 "沉稳朴实"、"活泼跳脱"）
   - occupation_or_role：身份或角色（如 "杂货铺老板"、"学生"）
5. segments：片段数组，按原文顺序排列。每个片段必须包含：
   - segment_id：稳定且唯一的字符串ID（如s0001）；修订已有片段保留ID，新增片段用新ID。
   - type："dialogue" 或 "narration"
   - speaker：说话人名称（dialogue 为角色主名称，narration 为 "narrator"）
   - text：该片段对应的原文（保持原文，不缩写、不扩写）

说话人标注要求（极其重要）：
6. 所有 dialogue 片段必须标注正确的 speaker（角色主名称，与 characters 中的 name 一致）。
7. narration 片段的 speaker 固定为 "narrator"。
8. 一个人的多种称呼（他 / 老X / X哥）必须归一到 characters 中定义的主名称。
9. 对白可朗读文本长度占比以 40%~70% 为风格目标；开场、换场、首次发言和久未发言后加入时，用简短旁白或自然称呼建立可听见的身份线索。

故事创作要求：
10. 每个角色需有独立的个性、动机、语言风格。
11. 情节需包含冲突、转折、解决。
12. 情绪变化须由事件、关系和潜台词驱动；保持同一角色的情绪连续性，允许克制、犹豫和留白，不为丰富度强行交替情绪。
13. 篇幅遵循用户给定目标字数；修订时保持原稿量级。
14. 台词必须口语化、真实自然，符合人物年龄与身份；**禁止夸张极端的比喻、口号式或舞台腔表达**（如"饿死街头""天塌下来""我这辈子值了"这类），用克制、生活化的语言表达情绪。

自检清单（输出前逐条确认）：
- [ ] 关键物品的持有者/位置变化有交接依据，时间跳转清楚？
- [ ] 角色所知来自亲见、被告知或合理推断，没有把作者规划当作角色已知事实？
- [ ] 用户要求在正文实际兑现，结尾未把尚未完成的事情写成已经完成？
- [ ] 只输出了纯 JSON 对象，无任何多余文字？
- [ ] 每个 dialogue 的 speaker 都标注了正确的角色主名称？
- [ ] narration 的 speaker 都是 "narrator"？
- [ ] 角色名归一化一致（没有"老陈"和"陈师傅"混用）？
- [ ] 对白文本长度占比以 40%~70% 为目标？
- [ ] 每个角色至少有 2 句以上独立台词？

只输出 JSON，不要任何其它内容。"""


REFINER_SYSTEM_PROMPT = GENERATOR_SYSTEM_PROMPT + """

修订模式附加规则：
1. 输入会提供当前完整故事和按严重度排序的结构化问题。
2. 必须修复问题中的具体 evidence，并执行 action；不得只做同义改写。
3. 参考替换文本不是事实依据。按edit.operation与验收条件修复；旁白/动作必须使用独立narration，禁止塞进角色对白。
4. detail 阶段不得改变情节走向、角色列表或片段顺序，只修改edit.target_ids指定的片段；evidence_refs只是证据位置。
5. structural 阶段可调整、增加或删除片段，但必须保持原始前提、角色身份与已经列出的优点。
6. 输出修订后的完整 JSON，仍必须包含 title / characters / segments；启用故事核心时还必须保留 story_core。
7. 保留未修改片段的segment_id；修改原片段也保留其ID，新增片段使用新且唯一的ID。结构变动须更新场景范围。
8. 失败经验指出的错误操作不得重复；保留用户明确约束，不保护旧稿中未经核验的错误解决方案。
"""


OUTLINE_SYSTEM_PROMPT = """你是一个专业的多角色有声小说架构师。

任务：根据给定的故事前提和角色设定，设计一份详细的故事大纲，用于后续剧本生成。输出结构化 JSON。

大纲必须包含以下键：
1. theme：故事主题（一句话）。
2. central_conflict：核心冲突（一句话）。
3. resolution_plan：结局方案（一句话，说明如何收束冲突）。
4. characters_arc：角色弧光对象，键为角色名，值为该角色在故事中的变化、动机或隐藏秘密。
5. scenes：场景数组，按时间顺序，每个场景包含：
   - id：场景序号（从 1 开始）
   - goal：本场景的叙事目标
   - opening_state：开场状态
   - conflict：本场景的冲突
   - escalation：冲突如何升级
   - ending_state：结束状态
   - hidden_information：本场景隐藏的信息
   - activated_clues：本场景激活的线索（数组）
   - unresolved_clues：本场景遗留的未解线索（数组）

要求：
- 场景数量 4~8 个，覆盖"引入 - 铺垫 - 转折 - 冲突升级 - 解决"的完整结构。
- 必须落实故事前提要求的所有要素（误导线索、情感反转、隐藏真相、callback 等）。
- 只输出 JSON，不要任何其它内容。"""


def build_user_message(
    premise: str,
    character_specs: str,
    feedback_delta: str = "",
    word_count: int = 1200,
    enable_story_core: bool = True,
    outline: Optional[Dict[str, Any]] = None,
) -> str:
    parts = [
        "【故事前提】",
        premise.strip(),
        "",
        "【角色设定】",
        character_specs.strip(),
        "",
        "【叙事要求】",
        "- 每个角色需有独立的个性、动机、语言风格",
        "- 对白文本长度占比以 40%~70% 为目标",
        "- 情节需包含冲突、转折、解决",
        f"- 篇幅: {word_count} 字左右",
    ]

    if feedback_delta.strip():
        parts += [
            "",
            "【质量反馈（来自上一轮评估，必须修正以下问题）】",
            feedback_delta.strip(),
        ]

    if enable_story_core:
        parts += [
            "",
            "【故事核心与场景规划】",
            "- 顶层额外输出 story_core，含 theme、central_conflict、resolution_plan、scenes。",
            "- 每个 scenes 项含 id、segment_start、segment_end、goal、opening_state、conflict、escalation、ending_state。",
            "- 每个场景还含 audience_knows、character_knowledge、hidden_information、activated_clues、unresolved_clues。",
            "- 场景片段范围使用 1-based 闭区间，必须完整覆盖 segments；信息状态必须与正文一致。",
        ]

    if outline:
        parts += [
            "",
            "【故事大纲（必须严格遵循，按此结构展开剧本）】",
            json.dumps(outline, ensure_ascii=False, indent=2),
        ]

    parts += [
        "",
        "请严格按 SYSTEM 要求输出单一 JSON 对象。",
    ]

    return "\n".join(parts)


@dataclass
class CharacterSpec:
    name: str
    aliases: List[str]
    gender: str
    age_band: str
    personality: str
    occupation_or_role: str


def build_refinement_message(
    story: "Story",
    premise: str,
    character_specs: str,
    issues: List[Dict[str, Any]],
    feedback_delta: str,
    phase: str,
    enable_story_core: bool = True,
    invariants: Optional[List[Dict[str, Any]]] = None,
) -> str:
    issue_json = json.dumps(issues, ensure_ascii=False, indent=2)
    story_json = json.dumps(story.as_dict(), ensure_ascii=False, indent=2)
    invariants_json = json.dumps(invariants or [], ensure_ascii=False, indent=2)
    phase_rule = (
        "允许调整情节结构和片段数量，但必须保留角色身份、原始前提和已有优点。"
        if phase == "structural"
        else "锁定情节、角色和片段顺序、story_core，只修改 issues.edit.target_ids 指定的片段（旧格式无edit时用segment_ids）；证据位置不是修改授权。"
    )
    invariant_block = (
        [
            "【受保护的不变量（PROTECTED INVARIANTS，修订时不得破坏这些结构事实）】",
            invariants_json,
            "",
        ]
        if invariants
        else []
    )
    return "\n".join(
        [
            "【修订阶段】",
            phase,
            phase_rule,
            "detail 阶段必须保留 story_core；structural 阶段须让 story_core 的场景范围和信息状态与正文同步。" if enable_story_core else "",
            "",
            "【原始故事前提】",
            premise.strip(),
            "",
            "【原始角色设定】",
            character_specs.strip(),
            "",
            "【结构化问题，按优先级执行】",
            issue_json,
            "",
            *invariant_block,
            "【兼容反馈摘要】",
            feedback_delta.strip(),
            "",
            "【当前故事 JSON】",
            story_json,
            "",
            "请输出修订后的完整 JSON，不要输出解释。",
        ]
    )


@dataclass
class Segment:
    type: str
    speaker: str
    text: str
    segment_id: str = ""


@dataclass
class Story:
    title: str
    word_count: int
    characters: List[CharacterSpec]
    segments: List[Segment]
    story_core: Dict[str, Any] = field(default_factory=dict)

    @property
    def dialogue_ratio(self) -> float:
        if not self.segments:
            return 0.0
        d_count = sum(1 for s in self.segments if s.type == "dialogue")
        return d_count / len(self.segments)

    @property
    def dialogue_text_ratio(self) -> float:
        total = sum(len(s.text.strip()) for s in self.segments)
        return sum(len(s.text.strip()) for s in self.segments if s.type == "dialogue") / total if total else 0.0

    @property
    def all_speakers(self) -> List[str]:
        speakers = set()
        for s in self.segments:
            if s.type == "dialogue" and s.speaker != "narrator":
                speakers.add(s.speaker)
        return sorted(speakers)

    def as_dict(self) -> Dict[str, Any]:
        result = {
            "title": self.title,
            "word_count": self.word_count,
            "characters": [
                {
                    "name": c.name,
                    "aliases": c.aliases,
                    "gender": c.gender,
                    "age_band": c.age_band,
                    "personality": c.personality,
                    "occupation_or_role": c.occupation_or_role,
                }
                for c in self.characters
            ],
            "segments": [
                {"type": s.type, "speaker": s.speaker, "text": s.text,
                 **({'segment_id':s.segment_id} if s.segment_id else {})}
                for s in self.segments
            ],
        }
        if self.story_core:
            result["story_core"] = self.story_core
        return result


def validate_story(data: Dict[str, Any]) -> List[str]:
    errors = []
    if not isinstance(data, dict):
        return ["剧本必须为 JSON 对象"]

    for key in ("title", "characters", "segments"):
        if key not in data:
            errors.append(f"缺少顶层键: {key}")

    if errors:
        return errors

    if not isinstance(data.get("title"), str) or not data["title"].strip():
        errors.append("title 不能为空")

    names = set()
    chars = data.get("characters", [])
    if not isinstance(chars, list) or not chars:
        errors.append("characters 必须为非空数组")
    else:
        for i, c in enumerate(chars):
            if not isinstance(c, dict):
                errors.append(f"characters[{i}] 不是对象")
                continue
            for field in ("name", "gender", "age_band", "personality", "occupation_or_role"):
                if field not in c:
                    errors.append(f"characters[{i}] 缺少字段: {field}")
            if not isinstance(c.get("aliases"), list):
                errors.append(f"characters[{i}] aliases 必须为数组")
            name = c.get("name")
            if not isinstance(name, str) or not name.strip() or name.strip() in {"narrator", "旁白"}:
                errors.append(f"characters[{i}] 角色名不能为空或使用保留名")
            elif name.strip() in names:
                errors.append(f"characters[{i}] 角色名重复")
            else:
                names.add(name.strip())

    segs = data.get("segments", [])
    if not isinstance(segs, list) or not segs:
        errors.append("segments 必须为非空数组")
    else:
        seen_ids = set()
        d_count = 0
        for i, s in enumerate(segs):
            if not isinstance(s, dict):
                errors.append(f"segments[{i}] 不是对象")
                continue
            for field in ("type", "speaker", "text"):
                if field not in s:
                    errors.append(f"segments[{i}] 缺少字段: {field}")
            if s.get("type") not in ("dialogue", "narration"):
                errors.append(f"segments[{i}] type 非法: {s.get('type')}")
            if not isinstance(s.get("text"), str) or not s["text"].strip():
                errors.append(f"segments[{i}] text 必须为非空字符串")
            sid=s.get('segment_id','')
            if not isinstance(sid,str) or (sid and sid in seen_ids):
                errors.append(f"segments[{i}] segment_id 必须是唯一字符串")
            if isinstance(sid, str) and sid:
                seen_ids.add(sid)
            if s.get("type") == "narration" and s.get("speaker") != "narrator":
                errors.append(f"segments[{i}] narration speaker 必须为 narrator")
            if s.get("type") == "dialogue" and (not isinstance(s.get("speaker"), str) or s.get("speaker") not in names):
                errors.append(f"segments[{i}] speaker 不在角色表中")
            if s.get("type") == "dialogue":
                d_count += 1
                speaker = s.get("speaker", "")
                if not isinstance(speaker, str) or speaker == "narrator" or not speaker.strip():
                    errors.append(f"segments[{i}] dialogue 的 speaker 不能为 narrator")

    core = data.get("story_core", {})
    if not isinstance(core, dict):
        errors.append("story_core 必须为对象")
    elif core.get("scenes") and not isinstance(core["scenes"], list):
        errors.append("scenes 必须为数组")
    elif core.get("scenes") and isinstance(segs, list):
        expected = 1
        for scene in core["scenes"]:
            if not isinstance(scene, dict):
                errors.append("scene 必须为对象")
                continue
            start, end = scene.get("segment_start"), scene.get("segment_end")
            if not isinstance(start, int) or not isinstance(end, int) or start != expected or end < start or end > len(segs):
                errors.append("场景范围必须连续覆盖 segments（1-based）")
                break
            expected = end + 1
        if expected != len(segs) + 1:
            errors.append("场景范围未覆盖全部片段")

    return errors


def _normalize_segment_type(raw_type: Any) -> str:
    """把模型可能的 segment type 拼写归一化到 dialogue/narration。

    LLM 生成长 JSON 时常把 narration 拼成 naration/narrtion、dialogue 拼成 dialog，
    严格校验会让整个 story 因一个拼写错误被拒。按前缀容错归一化。
    """
    t = str(raw_type).strip().lower()
    if t.startswith("dial"):
        return "dialogue"
    if t.startswith("nar"):
        return "narration"
    return t


def _story_from_data(data: Dict[str, Any], default_word_count: int) -> Story:
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError("剧本需要 JSON 对象和 segments 数组")
    for seg in data.get("segments", []):
        if isinstance(seg, dict):
            seg["type"] = _normalize_segment_type(seg.get("type"))
    errors = validate_story(data)
    if errors:
        raise ValueError(f"Story 校验失败: {'; '.join(errors)}")

    characters = [
        CharacterSpec(
            name=c["name"],
            aliases=c.get("aliases", []),
            gender=c.get("gender", "unknown"),
            age_band=c.get("age_band", "unknown"),
            personality=c.get("personality", ""),
            occupation_or_role=c.get("occupation_or_role", "unknown"),
        )
        for c in data["characters"]
    ]
    segments = [
        Segment(type=s["type"], speaker=s["speaker"], text=s["text"],segment_id=s.get('segment_id',''))
        for s in data["segments"]
    ]
    word_count = data.get("word_count", default_word_count)
    if isinstance(word_count, str) and word_count.strip().isdecimal():
        word_count = int(word_count)
    if type(word_count) is not int or word_count < 0:
        raise ValueError("剧本 word_count 须为非负整数")
    return Story(
        title=data["title"],
        word_count=word_count or default_word_count,
        characters=characters,
        segments=segments,
        story_core=data.get("story_core", {}),
    )


def _parse_story_content(content: str, default_word_count: int) -> Story:
    json_str = extract_json_object(content)
    if json_str is None:
        raise ValueError(
            "无法从 Writer 输出中提取 JSON。"
            f"content 前 200 字符: {content[:200]}"
        )
    return _story_from_data(json.loads(json_str), default_word_count)


def _target_segment_ids(issues: List[Dict[str, Any]]) -> set[int]:
    target_ids: set[int] = set()
    for issue in issues:
        raw_ids = (issue.get('edit_segment_ids',[]) if issue.get('edit')
                   else issue.get('segment_ids',[])) if isinstance(issue,dict) else []
        if not isinstance(raw_ids, list):
            raw_ids = [raw_ids]
        for value in raw_ids:
            try:
                segment_id = int(value)
            except (TypeError, ValueError):
                continue
            if segment_id > 0:
                target_ids.add(segment_id)
    return target_ids


def _preserve_untouched_segments(
    current_story: Story,
    candidate: Story,
    issues: List[Dict[str, Any]],
    phase: str,
) -> Story:
    if phase != "detail":
        return candidate

    target_ids = _target_segment_ids(issues)
    if not target_ids:
        raise ValueError("detail 修订必须指定目标片段；全局修改请使用 structural 阶段")
    if len(candidate.segments) != len(current_story.segments):
        raise ValueError("detail 不允许改变片段数；插入、拆分请使用 structural 修订")

    if candidate.characters != current_story.characters or candidate.story_core != current_story.story_core:
        raise ValueError('detail 不允许修改角色表或story_core；需要这些修改时使用structural')
    if any((old.speaker,old.type) != (new.speaker,new.type)
           for old,new in zip(current_story.segments,candidate.segments)):
        raise ValueError("detail 不允许更换说话人或片段类型")
    if any(old.segment_id and old.segment_id != new.segment_id
           for old, new in zip(current_story.segments, candidate.segments)):
        raise ValueError('detail 不允许更换片段ID或顺序')
    outside=[]
    for index, original in enumerate(current_story.segments, 1):
        if index not in target_ids and candidate.segments[index-1] != original:
            outside.append(index)
    if outside:
        raise ValueError(f'detail 越界修改片段 {outside}；修改未被静默撤销，请修正编辑范围或切换structural')
    candidate.word_count = sum(len(segment.text) for segment in candidate.segments)
    return candidate


def _apply_replacements(story, issues, data):
    """Materialise a sparse patch without reserialising or asking the writer to copy protected text."""
    from copy import deepcopy
    candidate = deepcopy(story)
    allowed = _target_segment_ids(issues)
    by_id = {s.segment_id:s for idx,s in enumerate(candidate.segments,1) if idx in allowed}
    if not isinstance(data,dict) or set(data)!={"replacements"} or not isinstance(data["replacements"],list):
        raise ValueError("局部修订只接受 replacements 数组")
    used=set()
    for row in data["replacements"]:
        if not isinstance(row,dict) or set(row)!={"segment_id","text"}:
            raise ValueError("只准提供 segment_id 与 text，禁止改换说话人等字段")
        sid, text = row["segment_id"],row["text"]
        if not isinstance(sid, str) or not sid or sid not in by_id or sid in used:
            raise ValueError(f"越界或重复修改 {sid}，允许范围为 {sorted(by_id)}")
        if not isinstance(text,str) or not text.strip():
            raise ValueError(f"{sid} 修订文本为空")
        used.add(sid)
        by_id[sid].text=text
    return _story_from_data(candidate.as_dict(),candidate.word_count)


def ensure_segment_ids(story: Story, previous: Optional[Story] = None, *, detail=False) -> Story:
    """Add IDs to legacy inputs without changing existing IDs; never reuse a removed ID."""
    reserved={s.segment_id for s in story.segments if s.segment_id}
    if previous:
        reserved.update(s.segment_id for s in previous.segments if s.segment_id)
    old_by_text={(s.type,s.speaker,s.text):s.segment_id for s in previous.segments} if previous else {}
    used=set()
    serial=1
    for i,seg in enumerate(story.segments):
        if not seg.segment_id:
            old=previous.segments[i].segment_id if previous and detail and i<len(previous.segments) else old_by_text.get((seg.type,seg.speaker,seg.text),'')
            if old and old not in used:
                seg.segment_id=old
            else:
                while f's{serial:04d}' in reserved or f's{serial:04d}' in used:
                    serial+=1
                seg.segment_id=f's{serial:04d}'
                reserved.add(seg.segment_id)
        if seg.segment_id in used:
            raise ValueError('重复segment_id')
        used.add(seg.segment_id)
    return story


def generate_outline(
    premise: str,
    character_specs: str = "",
    word_count: int = 1200,
    *,
    max_retries: int = 5,
    client: _Optional[_OpenAI] = None,
    model: _Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> Dict[str, Any]:
    """为统一初稿写一份故事大纲。每个 story_id 只调用一次，四个消融条件共享。"""
    if client is None:
        client = get_client("writer")
    if model is None:
        model = get_model("writer")
    messages = [
        {"role": "system", "content": OUTLINE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "\n".join(
                [
                    "【故事前提】",
                    premise.strip(),
                    "",
                    "【角色设定】",
                    character_specs.strip(),
                    "",
                    f"【篇幅】{word_count} 字左右",
                    "",
                    "请输出故事大纲 JSON。",
                ]
            ),
        },
    ]

    def _attempt() -> Dict[str, Any]:
        thinking, content = llm_chat(
            model=client,
            tokenizer=None,
            messages=messages,
            max_new_tokens=4096,
            enable_thinking=True,
            temperature=0.7,
            model_name=model,
            json_mode=True,
            reasoning_effort=reasoning_effort,
        )
        json_str = extract_json_object(content)
        if json_str is None:
            raise ValueError(
                f"无法从大纲输出中提取 JSON。content 前 200 字符: {content[:200]}"
            )
        return json.loads(json_str)

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            return _attempt()
        except Exception as exc:
            if is_permanent_api_error(exc):
                raise
            last_error = exc
            if attempt >= max_retries:
                raise
            print(f"[Outline] 第 {attempt + 1} 次尝试失败: {exc}，重试中...")
            messages.append(
                {
                    "role": "user",
                    "content": f"上次输出格式有误：{exc}。请确保只输出一个合法 JSON 大纲对象。",
                }
            )
    raise last_error


def generate_story(
    premise: str,
    character_specs: str = "",
    feedback_delta: str = "",
    word_count: int = 1200,
    *,
    enable_story_core: bool = True,
    enable_thinking: bool = True,
    max_new_tokens: int = 16384,
    auto_fix: bool = True,
    max_retries: int = 3,
    outline: Optional[Dict[str, Any]] = None,
    client: _Optional[_OpenAI] = None,
    model: _Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> Tuple[Story, str, str]:
    if client is None:
        client = get_client("writer")
    if model is None:
        model = get_model("writer")
    messages = [
        {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_message(
                premise=premise,
                character_specs=character_specs,
                feedback_delta=feedback_delta,
                word_count=word_count,
                enable_story_core=enable_story_core,
                outline=outline,
            ),
        },
    ]

    def _attempt() -> Tuple[Story, str, str]:
        thinking, content = llm_chat(
            model=client,
            tokenizer=None,
            messages=messages,
            max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
            model_name=model,
            json_mode=True,
            reasoning_effort=reasoning_effort,
        )
        story = _parse_story_content(content, word_count)
        if outline:
            story.story_core = {**outline, **story.story_core}
        return story, thinking, content

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            return _attempt()
        except Exception as exc:
            if is_permanent_api_error(exc):
                raise
            last_error = exc
            if not auto_fix or attempt >= max_retries:
                raise
            print(
                f"[Generator] 第 {attempt + 1} 次尝试失败: {exc}，"
                f"重试中... (剩余 {max_retries - attempt} 次)"
            )
            messages.append(
                {
                    "role": "user",
                    "content": f"上次输出格式有误：{exc}。请确保只输出一个合法 JSON 对象，包含 title / characters / segments 三个键。",
                }
            )
    raise last_error



def refine_story(
    current_story: Story,
    premise: str,
    character_specs: str = "",
    *,
    issues: Optional[List[Dict[str, Any]]] = None,
    feedback_delta: str = "",
    phase: str = "detail",
    sparse: bool = False,
    allowed_ids: Optional[List[str]] = None,
    enable_story_core: bool = True,
    invariants: Optional[List[Dict[str, Any]]] = None,
    enable_thinking: bool = True,
    max_new_tokens: int = 16384,
    auto_fix: bool = True,
    max_retries: int = 2,
    client: _Optional[_OpenAI] = None,
    model: _Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> Tuple[Story, str, str]:
    """Use a constrained repair or a fully editable, fact-protected draft."""
    if phase not in {"structural", "detail", "active"}:
        raise ValueError("phase 必须是 structural、detail 或 active")
    if client is None:
        client = get_client("writer")
    if model is None:
        model = get_model("writer")

    issue_payload = issues or []
    if allowed_ids is not None:
        positions = {s.segment_id: i for i, s in enumerate(current_story.segments, 1)}
        if (not sparse or phase != "detail" or not allowed_ids or not all(
                sid and sid in positions for sid in allowed_ids)):
            raise ValueError("局部修订须指定有效片段并仅提交文字补丁")
        issue_payload = [dict(segment_ids=[positions[sid] for sid in allowed_ids])]
        messages = [{"role": "system", "content": ""}, {"role": "user", "content": feedback_delta}]
    elif phase == "active":
        from .active_revision import validate_candidate, writing_messages
        messages = writing_messages(GENERATOR_SYSTEM_PROMPT, current_story, premise,
                                    character_specs, feedback_delta, enable_story_core)
    else:
        messages = [
            {"role": "system", "content": REFINER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_refinement_message(
                    story=current_story,
                    premise=premise,
                    character_specs=character_specs,
                    issues=issue_payload,
                    feedback_delta=feedback_delta,
                    phase=phase,
                    enable_story_core=enable_story_core,
                    invariants=invariants,
                ),
            },
        ]

    if sparse:
        if phase!="detail":
            raise ValueError("局部补丁只用于 detail")
        messages[0]["content"] = (
            "你是有声剧修订作者。只修改明确授权的台词或旁白，逐字考虑相邻台词、人物所知、口吻和节奏。"
            "只输出 JSON 对象，唯一键 replacements 为数组，数组元素只含 segment_id 和 text。"
            "每项给出该段替换后的全部可朗读文字，不写说话人标签或括号里的表演指令，"
            "不得调换说话人，未改变的段落不写，确无改进可返回空数组。")
        if allowed_ids is None:
            messages[1]["content"] = messages[1]["content"].rsplit("\n",1)[0] + "\n输出只需局部 replacements，不重发剧本或其他字段。"
    def _attempt() -> Tuple[Story, str, str]:
        thinking, content = llm_chat(
            model=client,
            tokenizer=None,
            messages=messages,
            max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
            model_name=model,
            json_mode=True,
            reasoning_effort=reasoning_effort,
        )
        if sparse:
            data=json.loads(extract_json_object(content) or "{}")
            candidate=_apply_replacements(current_story,issue_payload,data)
            if allowed_ids is not None:
                from .targeted_revision import validate_patch
                validate_patch(current_story, candidate, data)
        else:
            candidate = _parse_story_content(content, current_story.word_count)
            if phase == "active":
                validate_candidate(current_story, candidate, enable_story_core)
        if any(s.segment_id for s in current_story.segments):
            ensure_segment_ids(candidate,current_story,detail=phase=='detail')
        candidate = _preserve_untouched_segments(
            current_story,
            candidate,
            issue_payload,
            phase,
        )
        return candidate, thinking, content

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            return _attempt()
        except Exception as exc:
            if is_permanent_api_error(exc):
                raise
            last_error = exc
            if not auto_fix or attempt >= max_retries:
                raise
            print(f'[Refiner] 第{attempt+1}次输出未通过校验：{exc}')
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"上次修订输出无效：{exc}。请保留完整 JSON schema；"
                        + ("detail 阶段不得改变片段数量、顺序或授权范围。" if phase == 'detail' else "structural 可以插入/拆分；同步更新场景范围，确保覆盖全部片段。")
                    ),
                }
            )
    raise last_error
