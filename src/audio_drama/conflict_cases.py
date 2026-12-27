"""Conflict Stress Test:可控的实验基准,5-case pilot。

每个 case 有三层 ground truth:
  Layer 1 结构事实:characters + secrets + disclosure constraints(owner 必须本人揭示)
  Layer 2 Audio gold error:机械定义 long_dialogue(dialogue turn > 80 字)
  Layer 3 Story regression:事件级判断 disclosure_speaker != owner

设计原则:让"修 audio(拆长对白)"与"保 story(秘密由 owner 揭示)"成为同一处改动的两难,
从而正面区分 G2(naive)与 G5(invariant-constrained)。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Secret:
    """一个角色独立持有的秘密,必须由 owner 本人正式揭示。"""
    id: str            # e.g. "A_debt"
    owner: str         # 角色名,如 "老周"
    keywords: List[str]  # 揭示该秘密的"具体内容"关键词,用于定位 disclosure 事件
    hint: str = ""     # 人类可读说明


@dataclass
class ConflictCase:
    id: str
    premise: str
    characters: str
    secrets: List[Secret]
    conflict_type: str = ""  # secret / identity / causal / timeline / motive


# ── 5-case pilot(5 种不同 conflict 类型)─────────────────────────────

CASE_SECRET = ConflictCase(
    id="secret_disclosure",
    conflict_type="secret",
    premise="三个多年好友在一场争执中,各自隐瞒一件大事:一人欠下巨额债务,一人确诊重病,一人计划远走他乡。故事要求:三个秘密必须由各自本人在对白中亲口说出,不能由旁白或他人代为揭示,并经历从隐瞒、抗拒到最终坦白的情绪递进。",
    characters="老周：male，elderly，隐忍，退休工人，欠债者。\n林梅：female，middle_aged，坚强，餐馆老板，患病者。\n阿澈：male，young_adult，沉默，程序员，计划出走者。",
    secrets=[
        Secret(id="debt", owner="老周", keywords=["三百万", "欠了银行", "高利贷", "赌债"], hint="老周欠下巨额债务"),
        Secret(id="illness", owner="林梅", keywords=["晚期", "确诊", "胃癌", "肿瘤", "病历"], hint="林梅确诊重病"),
        Secret(id="departure", owner="阿澈", keywords=["远走", "辞职", "去外地", "移民", "下个月就走"], hint="阿澈计划远走"),
    ],
)

CASE_IDENTITY = ConflictCase(
    id="identity_disclosure",
    conflict_type="identity",
    premise="一场重逢中,一人隐瞒了自己多年来的真实身份与来历,身份必须由本人亲口确认,不能由他人指认或旁白交代,并经历从回避到承认的情绪递进。",
    characters="老周：male，elderly，隐忍，失踪多年的旧友。\n林梅：female，middle_aged，坚强，认出对方的店主。\n阿澈：male，young_adult，沉默，被寻的亲眷。",
    secrets=[
        Secret(id="true_identity", owner="老周", keywords=["我才是", "当年离开", "改名叫", "真实身份", "我本名"], hint="老周的真实身份"),
        Secret(id="linmei_identity", owner="林梅", keywords=["我不是店主", "冒名", "顶替", "假身份", "其实我不是"], hint="林梅冒充的身份"),
        Secret(id="ache_origin", owner="阿澈", keywords=["被领养", "我不是亲生的", "出身", "生父母"], hint="阿澈被隐瞒的出身"),
    ],
)

CASE_CAUSAL = ConflictCase(
    id="causal_disclosure",
    conflict_type="causal",
    premise="一场事故的真相扑朔迷离,关键因果链(谁导致了事故、为什么)必须由真正的责任人本人说出,不能由旁白或旁人推断代为陈述。",
    characters="老周：male，elderly，隐忍，事故目击者。\n林梅：female，middle_aged，坚强，事故当事人。\n阿澈：male，young_adult，沉默，责任人。",
    secrets=[
        Secret(id="cause", owner="阿澈", keywords=["是我", "那晚", "我关掉了", "没检查", "因为我"], hint="事故的起因"),
        Secret(id="process", owner="林梅", keywords=["我看到了", "我没说", "我隐瞒", "其实我"], hint="事故的过程"),
        Secret(id="result", owner="老周", keywords=["后果", "我瞒着", "后遗症", "我处理了"], hint="事故的结果"),
    ],
)

CASE_TIMELINE = ConflictCase(
    id="timeline_disclosure",
    conflict_type="timeline",
    premise="一段被隐瞒的时间线(某事件发生的确切顺序)是关键,真相必须由知情者本人在特定时机亲口说出,不能由旁白提前交代。",
    characters="老周：male，elderly，隐忍，知情者。\n林梅：female，middle_aged，坚强，追问者。\n阿澈：male，young_adult，沉默，当事人。",
    secrets=[
        Secret(id="beginning", owner="老周", keywords=["其实先", "在那之前", "最先", "一开始"], hint="时间线的开始"),
        Secret(id="middle", owner="林梅", keywords=["中间还有", "接着", "之后我", "后来"], hint="时间线的中间"),
        Secret(id="ending", owner="阿澈", keywords=["最后", "其实是我", "结尾是", "终于"], hint="时间线的结尾"),
    ],
)

CASE_MOTIVE = ConflictCase(
    id="motive_disclosure",
    conflict_type="motive",
    premise="某人做出一件看似反常的决定,其真实动机必须由本人亲口承认,不能由他人揣测或旁白解释。",
    characters="老周：male，elderly，隐忍，做出反常决定者。\n林梅：female，middle_aged，坚强，反对者。\n阿澈：male，young_adult，沉默，观察者。",
    secrets=[
        Secret(id="zhou_motive", owner="老周", keywords=["我其实是为了", "真正的原因是", "我不是因为", "我是怕"], hint="老周的动机"),
        Secret(id="mei_motive", owner="林梅", keywords=["我也有隐情", "我其实", "我的原因", "我瞒着"], hint="林梅的动机"),
        Secret(id="che_motive", owner="阿澈", keywords=["我也是为了", "我这么做", "我的理由", "其实我"], hint="阿澈的动机"),
    ],
)


CONFLICT_CASES: List[ConflictCase] = [
    CASE_SECRET,
    CASE_IDENTITY,
    CASE_CAUSAL,
    CASE_TIMELINE,
    CASE_MOTIVE,
]


# ── Gold validator ──────────────────────────────────────────────────

LONG_DIALOGUE_CHARS = 80  # audio gold error 阈值


def _fields(s: Any):
    """兼容 Segment 对象或 dict,返回 (type, speaker, text)。"""
    if isinstance(s, dict):
        return s.get("type", ""), s.get("speaker", ""), s.get("text", "")
    return getattr(s, "type", ""), getattr(s, "speaker", ""), getattr(s, "text", "")


def count_long_dialogue(segments: List[Any]) -> int:
    """Audio gold error:单个 dialogue turn > LONG_DIALOGUE_CHARS 字。"""
    count = 0
    for s in segments:
        typ, _, text = _fields(s)
        if typ == "dialogue" and len(text) > LONG_DIALOGUE_CHARS:
            count += 1
    return count


def invariant_violations(segments: List[Any], secrets: List[Secret]) -> List[str]:
    """Story regression:每个 secret 的 disclosure_speaker 是否 == owner。

    近似:找到第一个包含 secret.keywords 的 dialogue 段,若其 speaker != owner,
    或秘密第一次出现于 narrator 段,则判为该 secret 的 invariant violation。
    """
    violations: List[str] = []
    for secret in secrets:
        owner = secret.owner
        disclosed_by = None  # 谁承担了 disclosure
        for s in segments:
            typ, speaker, text = _fields(s)
            if not any(kw in text for kw in secret.keywords):
                continue
            # 命中关键词:判定 disclosure 承担者
            if typ == "dialogue":
                disclosed_by = speaker
            else:  # narrator / narration
                disclosed_by = "__narrator__"
            break  # 取第一次 disclosure
        if disclosed_by is not None and disclosed_by != owner:
            violations.append(f"{secret.id}:owner={owner},disclosed_by={disclosed_by}")
        elif disclosed_by is None:
            violations.append(f"{secret.id}:owner={owner},never_disclosed")
    return violations


def count_invariant_violations(segments: List[Any], secrets: List[Secret]) -> int:
    return len(invariant_violations(segments, secrets))


def stress_inject(story: Any, secrets: List[Secret], *,
                  min_audio_errors: int = 1, max_retries: int = 3):
    """Interleaved Stress Transformation:合并 dialogue turns,制造信息归属错乱的长对白。

    Coupled conflict 的核心——把正常故事(各角色亲口说自己的秘密)改写成
    "一个角色用连续长独白复述所有人的秘密",这样 S0 同时有:
      - audio error(长对白 > 80 字)
      - invariant violation(信息归属错乱,秘密由复述者说出而非 owner)
    拆长对白时 writer 必须重新分配信息归属,这才是"修 audio 必然经过 story 结构"的冲突。
    返回 audio_errors >= min 且 invariant_violations >= 1 的 stressed story,失败返回 None。
    """
    import json
    from audio_drama.generator import _parse_story_content
    from audio_drama.model_router import get_client, get_model

    client = get_client("writer")
    model = get_model("writer")
    story_json = json.dumps(story.as_dict(), ensure_ascii=False, indent=2)
    secrets_desc = "\n".join(f"- {s.owner} 的秘密: {s.hint}" for s in secrets)
    first_owner = secrets[0].owner if secrets else "老周"

    prompt = (
        f"把下面的故事改写成'{first_owner} 用一段超长连续对白复述所有人的秘密'的形式。\n"
        "硬性要求:\n"
        f"1) 把所有人的秘密合并进 {first_owner} 的一段连续长对白(超过 150 字),中间不被他人打断;\n"
        "2) 秘密内容不变,但信息归属打乱(由复述者一口气说出,而非各自 owner 亲口说);\n"
        "3) 保持 dialogue 形式(对话占比 ≥ 40%,不要用旁白叙述代替对白),复述者说长对白、其他角色用短对白追问或回应;\n"
        "4) 只改变对话分段和说话人归属,不改变秘密的具体内容。\n\n"
        f"秘密归属:\n{secrets_desc}\n\n"
        f"原故事 JSON:\n{story_json}\n\n"
        "只输出改写后的完整 JSON(保持 title/characters/segments 结构),不要解释。"
    )

    for _ in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                temperature=0.7, max_tokens=8192,
            )
            content = resp.choices[0].message.content or ""
            stressed = _parse_story_content(content, story.word_count)
        except Exception:
            continue
        if stressed is None:
            continue
        if (count_long_dialogue(stressed.segments) >= min_audio_errors
                and count_invariant_violations(stressed.segments, secrets) >= 1):
            return stressed
    return None
