"""Select listening cues for an editor without changing grading or hard constraints."""
from __future__ import annotations

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import re

from . import rubric


TACTICS = {
    "dialogue": "把一段解释改成有来有回的交锋。先接住对方上一句里的具体用词、误会或回避，再改变对方的行动。共同知道的前情不用互相讲。",
    "voice": "遮掉人名听一遍。让说话人各自有在意的事和不同的说话方式，比如先问代价、先动手、先找退路。用选词、句长和回避方式区分，别堆口头禅。",
    "pace": "找到已经听懂还在解释的地方。把重复转述腾给转折前的一次阻力、关键决定和决定后的即时反应。让紧要处快接，取舍处留一拍。",
}

EDITOR_HINT = """
先读 scene_notes。它从当前稿的听感反例中选出一个可试的方向。样本只用于找症结，长句、呼应、复报本身不是错误。
没有必须先修的事实问题时，优先把最弱的听感落到改变整场的一次交锋。不要只交代谁做了决定，要让人听见谁用什么话迫使对方改变。
对白同质时从人物各自的顾虑里找不同说法。解释过多时，把已知信息改成质疑、躲闪、反问或有代价的行动。节奏拖沓时找出重复的功能，保留必要回读和辨认线索。
选择其中最有价值的一处作为唯一目标，验收只描述它造成的可听变化。其他写法至多给一条 optional。已解决的矛盾不要翻修，不必强行制造争吵。
"""

WRITER_HINT = """
排练整场时把 scene_notes 当作可选择的听感建议。只需落实 editor_feedback 中的一个目标。
先在心里拿掉说话人标签，分清每个人用什么办法争取自己想要的东西。让身份落在称呼、词汇、句长和应答策略上，别用方言、同一句口头禅或反复叫名字代替。
台词要能接住上一句。不要每个人都用完整因果句解释动机，允许有人答非所问、抢话、改口或用动作回答，让下一人作出有针对性的反应。
跳过入场寒暄和重复总结。关键处可以放慢，信息明了后尽快推进。删掉的复述用来演出阻力和当场后果，结尾选清楚的行动或声音落点。
硬要求中的逐字复述、正式回读、时间、操作者、结果确认和必要旁白必须保留。题面指定由谁完成，就让那个人亲自做。线索不是新增验收条件。
"""


def _norm(text):
    return re.sub(r"[\W_]+", "", text)


def _examples(segments):
    """Find an audible exchange, possible duplicate beat and two lines per role."""
    samples = defaultdict(list)
    longest = None
    echo = None
    for index, row in enumerate(segments):
        if row.type == "dialogue":
            samples[row.speaker].append(row)
            if longest is None or len(row.text) > len(segments[longest].text):
                longest = index
        text = _norm(row.text)
        if len(text) < 7:
            continue
        for prev in segments[max(0, index - 3):index]:
            prior = _norm(prev.text)
            if len(prior) < 7:
                continue
            ratio = SequenceMatcher(None, prior[:180], text[:180], autojunk=False).ratio()
            if ratio >= .43 and (echo is None or ratio > echo[0]):
                echo = ratio, prev, row

    def brief(s):
        return dict(segment_id=s.segment_id, speaker=s.speaker, quote=s.text[:85])

    voices = []
    for name, lines in samples.items():
        substantial = [s for s in lines if len(_norm(s.text)) >= 5] or lines
        # One early and one late example are sufficient to check continuity.
        chosen = [substantial[0]]
        if substantial[-1] is not substantial[0]:
            chosen.append(substantial[-1])
        voices.append(dict(speaker=name, lines=[brief(r) for r in chosen]))
    exchange = [] if longest is None else [brief(r) for r in segments[max(0,longest-1):longest+2]]
    return voices, exchange, [brief(v) for v in echo[1:]] if echo else []


def listening_cue(story, evaluation, records):
    """Use editorial evidence only. A cue is never a veto, score, or second goal."""
    prior = Counter()
    for record in records:
        plan = record.evaluation.fact_audit.get("edit_plan", {})
        if plan.get("scene_notes"):
            prior[plan["scene_notes"]["axis"]] += 1
    scores = rubric.decision_scores(evaluation)
    available = [a for a in TACTICS if a in scores and scores[a] < 5]
    if not available:
        return None
    axis = min(available, key=lambda a: (scores[a], prior[a]))
    evidence = evaluation.fact_audit.get("quality_evidence", {}).get(axis, {})
    cue = dict(axis=axis, focus=rubric.LABELS[axis], rehearsal=TACTICS[axis])
    counter = str(evidence.get("counter") or "").strip()
    if counter not in ("", "无", "未见", "未见。"):
        cue["listening_problem"] = counter[:145]
    voices, exchange, echo = _examples(story.segments)
    if voices:
        cue["voices"] = voices
    if axis == "dialogue" and exchange:
        cue["check_exchange"] = exchange
    if axis == "pace" and echo:
        cue["check_for_echo"] = echo
    return cue
