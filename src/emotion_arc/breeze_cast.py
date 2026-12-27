
"""Age-aware casting for local reference voices and Breeze voice design.

The labels describe intended screen age and vocal presentation. They are
never inferred from the pitch of a recording or the name of a character.
"""
from __future__ import annotations

import re

AGES = {"unknown":"年龄未标", "child":"儿童", "teen":"少年", "young_adult":"青年",
        "adult":"成年", "middle_aged":"中年", "elderly":"老年"}
GENDERS = {"unknown":"声线未标", "male":"男声", "female":"女声"}
AGE_STYLE = {
    "child": "八岁左右的小学生，童声清亮稚嫩，还没有变声，像在和家里人说话",
    "teen": "十五六岁的中学生，少年的声音，语调轻快直接",
    "young_adult": "二十多岁的青年，声音明快自然，吐字灵活",
    "adult": "三十岁左右的成年人，声音自然放松",
    "middle_aged": "四十五岁左右的中年人，声线成熟有厚度，日常交谈的口吻",
    "elderly": "七十岁左右的老人，老年人的声线，音色稍沙而温和，吐字清晰有力",
    "unknown": "自然的日常说话声",
}


def tags(age_band="unknown", gender="unknown"):
    if age_band not in AGES or gender not in GENDERS:
        raise ValueError("请选择有效的年龄段与声线")
    return dict(age_band=age_band, gender=gender)


def profile(character):
    def field(key):
        return character.get(key) if isinstance(character, dict) else getattr(character, key, None)
    age, gender = field("age_band"), field("gender")
    return tags(age if age in AGES else "unknown", gender if gender in GENDERS else "unknown")


def label(entry):
    p = profile(entry)
    return AGES[p["age_band"]] + " · " + GENDERS[p["gender"]]


def match(character, voice):
    """Separate known conflicts from unlabelled references."""
    target, source = profile(character), profile(voice)
    missing, conflict = [], []
    for k, title in (("age_band","年龄"), ("gender","声线")):
        if target[k] == "unknown":
            continue
        if source[k] == "unknown":
            missing.append(title)
        elif source[k] != target[k]:
            conflict.append(title)
    if conflict:
        return "conflict", "、".join(conflict) + "不符"
    if missing:
        return "unknown", "、".join(missing) + "待核"
    return ("neutral", "未限定") if set(target.values()) == {"unknown"} else ("match", "画像相符")


def ranked(character, entries, occupied=()):
    occupied = set(occupied)
    def rank(key):
        item = entries[key]
        group = match(character, item)[0]
        return ({"match":0, "neutral":1, "unknown":2, "conflict":3}[group],
                key in occupied, item.get("designed", False), item["name"])
    return sorted(entries, key=rank)


NARRATOR = dict(name="旁白", gender="female", age_band="adult", narration=True)



# Keep user-supplied age and timbre descriptions separate from free-form plot
# instructions. Never submit the full cast, private notes or other actors' ages.
_TRAITS = re.compile(r"温厚|浑厚|醇厚|清亮|清脆|清透|明亮|低沉|低缓|偏低|高亢|洪亮|"
                     r"略粗|稍粗|粗粝|略哑|微哑|沙哑|沙沙的|轻柔|柔和|温和|干脆|爽朗|沉稳|利落")
_AGE = re.compile(r"(?:^|[，,、:：\s（(])(?:年龄|年纪)?\s*(\d{1,3})\s*岁(?=$|[，,。；;、\s）)的])")


def reference_profile(character, cast=""):
    """Use one cast line that explicitly names this actor, with the partition kept intact."""
    result = profile(character)
    if not isinstance(character, dict) or character.get("narration") or not character.get("name"):
        return result
    pattern = re.compile(r"^\s*" + re.escape(character["name"]) + r"(?=[，,：:\s、（(]|$)")
    rows = [r for r in str(cast or "").splitlines() if pattern.match(r)]
    line = rows[0] if len(rows) == 1 else ""
    ages = _AGE.findall(re.split("[。；;]", line, 1)[0])
    if len(ages) == 1 and 1 <= int(ages[0]) <= 120:
        result["voice_age"] = int(ages[0])
    traits = []
    for field in (line, str(character.get("personality") or "")):
        for clause in re.split(r"[。！；，、,;!]", field):
            clause = clause.strip()
            if not (re.search("声线|声音|嗓音|嗓子|音色|说话|吐字|语调|语气", clause)
                    or _TRAITS.match(clause)):
                continue
            if re.search(r"不|别|莫|避免|没有|并非|切忌|不要|拒绝|不能|无需|模仿|不能像", clause):
                continue
            for trait in _TRAITS.findall(clause):
                if trait not in traits:
                    traits.append(trait)
    if traits:
        result["voice_traits"] = traits[:3]
    return result


def design_prompt(character):
    if isinstance(character, dict) and character.get("narration"):
        return "成年女旁白，口齿清晰，语气平和温暖，讲述时收敛自然。"
    p = profile(character)
    g = p["gender"]
    if p["age_band"] == "child":
        who = {"male":"小男孩","female":"小女孩"}.get(g,"小孩子")
    elif p["age_band"] == "elderly":
        who = {"male":"老爷爷","female":"老奶奶"}.get(g,"老人")
    else:
        who = GENDERS[g] if g != "unknown" else "单人"
    style = AGE_STYLE[p["age_band"]]
    if isinstance(character, dict):
        age = character.get("voice_age")
        if type(age) is int and 1 <= age <= 120:
            # Replace the generic age cue instead of asking for two different ages.
            tail = style.partition("，")[2]
            style = f"{age}岁" + ("，" + tail if tail else "")
        traits = character.get("voice_traits")
        if isinstance(traits, (list, tuple)):
            cues = [t for t in traits[:3] if isinstance(t, str) and _TRAITS.fullmatch(t)]
            if cues:
                style += "，声线" + "、".join(cues)
    return f"普通话，{who}。{style}。用平常音量自然说话，清晰干净，只有人声。"


def reference_line(character):
    return {
        "child":"你快来看呀，我在树下找到一片好大的叶子，我想把它带回家。",
        "teen":"等我把书包放下，咱们一起去操场吧，今天还有一场比赛呢。",
        "elderly":"慢点儿，孩子，天还早呢，吃完早饭再出门也来得及。",
    }.get(profile(character)["age_band"],"门口还有人等着呢，咱们先把事情说清楚，再一起回家吧。")
