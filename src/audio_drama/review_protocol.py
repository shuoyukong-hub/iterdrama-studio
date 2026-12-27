"""Evidence-based narrative review and revision verification.

Quotes and IDs are mechanically checked; semantic judgments remain model judgments.
This module never treats the writer's outline as proof of what happened in the text.
"""
from __future__ import annotations

import hashlib
import json

PROTOCOL = "narrative_evidence_v2.1"
ISSUE_SCHEMA = '''{
 "issue_id":"short_unique_id", "status":"confirmed|uncertain|preference",
 "severity":"critical|major|minor", "scope":"global|scene|segment",
 "dimension":"premise_adherence|logic_coherence|plot_structure|character_consistency|dialogue_quality|prose_quality|creativity",
 "issue_class":"story_critical|audio_critical|text_only", "audio_blocking":false,
 "evidence":"诊断：具体冲突或影响，不是笼统评价",
 "evidence_refs":[{"segment_id":"s0001","quote":"该片段中的原文摘录"}],
 "action":"明确修复目标", "acceptance_check":"如何判断此问题已修复",
 "edit":{"operation":"replace|insert_before|insert_after|split|merge|structural|none",
         "target_ids":["s0001"],"instruction":"执行位置及操作"},
 "replacement":"可选参考文本，复杂因果问题可为空", "impact":"high|medium|low|preference"
}'''

AUDIT_START = '''你是剧本事实与完整性核查员。只输出JSON。
先逐段阅读正文，跟踪人物、关键物品、时间、知情来源、因果和用户硬要求。
剧情问题是核心；配音只检查会实质读错的结构缺陷：说话人缺失/错配、一段混入多人台词、
把动作或旁白写进角色要读出的text。长句、语气平淡、没有额外动作、数字如何发音，
都不能仅凭猜测判成配音阻断。不要为了丰富表演而要求每句补旁白。
忽略未经正文兑现的作者规划，不把“计划已解决”当作证据。允许合理省略、潜台词和明确时间跳转。
“刚知道”不是“一直知道”；人物说“我看了”不需要再补一遍查看动作。
每项缺陷必须给原文证据和影响；没有证据时用uncertain，风格偏好用preference。
critical=破坏主线/关键因果/核心身份或无法正确读出；major=明显影响理解、人物动机或任务完成；
minor=有证据的局部缺陷。不可凭情绪词数量、字数阈值和个人品味决定严重性。
检测清单不限五条；改稿预算稍后再决定。复杂缺陷可以给结构方案，不强求一句替换文本。
只使用输入中的稳定segment_id；quote必须逐字来自该ID，不能把邻段的文字挂在此段。
证据所在段和应该修改的段可能不同，分别填写evidence_refs和edit.target_ids。
所有确证问题填写可执行action和acceptance_check；插入/拆分必须明确operation，不能冒充replace。
如果有明确的跨片段矛盾，至少引用冲突两端；缺失某事件时引用需要该事件才能成立的前后事实。
不要遗漏物品交接：在甲手中却在乙处直接出现，必须有合理交接或时间/空间说明。
输出对象：
{"checks":[{"category":"object_flow|knowledge|timeline|causality|requirements|speakability",
 "subject":"具体人物/物品/关系", "status":"consistent|contradiction|unknown",
 "evidence_refs":[{"segment_id":"s0001","quote":"原文"}],"reason":"事实链与核查结论"}],
 "requirements":[{"requirement":"用户要求的逐字摘录","status":"satisfied|violated|uncertain",
 "evidence_refs":[{"segment_id":"s0001","quote":"原文"}],"reason":"是否兑现及依据，说明关联问题如何违反本条要求","issue_id":"violated时必填，填写对应问题ID"}],
 "issues":[ISSUE_SCHEMA]}
要求指定主动交付、知情或完成时，应核实动作主体与授权。双方自愿、连续、归属清楚的等义交接可以成立，不强求特定动词。
判断“才知道”时分别列出推测、按其采取的行动、真正获知的渠道和时点。若事前已经照该信息行动，要核对是否违反了题目另行限定的顺序。
状态持续且没有离场、转移或切换的证据时，允许合理延续；不得凭空假设存在未写出的交接或执行。
忽略纯说明行、字段名和标题式提示语。不要给“以下四条均为必须满足的要求”等提示行编造问题。
对mandatory_requirements中的复合要求，在该行附parts数组，按实际涉及的子项分别判断。
各项含aspect（例如顺序、知情、实际动作、归属，重名时补充对象）、status（同整条枚举）、evidence_refs（逐字引用），违反时写issue_id。
每条只附相关子项。整条取最差状态，违反优先于待核，再优先于满足。不得因一个事件发生就认定全部完成。
每个contradiction和violated要求必须对应confirmed的具体issue；无法确证则unknown/uncertain。
违反硬要求时，issue_id须指向同一事实缺陷的可修订major或critical问题，并引用共同的证据片段；
在该问题的acceptance_check中说明怎样判定这项要求得到满足。局部风格偏好不属于硬要求。
checks 至少分别包含 causality、knowledge、requirements、speakability 四个 category 行。每个 checks 及 requirements 行的 evidence_refs 必须非空，题名或篇幅行也应引用相关片段。violated 须关联本次 issues 数组中已确证且非 text_only 的 major 或 critical 问题，若仅为风格偏好不得标为 violated。
checks应覆盖实际相关的类别；无物品故事不必虚构物品，至少检查因果、知情、要求和可读结构。
'''
SIGNAL_AUDIT = '''对每项要求先判断是否指定“某个原因必须导致某个动作或结果”。对这种要求额外输出
在requirements数组对应行内的嵌套字段；requirement可以直接复制requirement_excerpts中的原句。
示例字段："causal_test":{"expected_trigger":"指定诱因","actual_trigger":"实际驱动行动的线索",
"effect":"具体动作","relation":"supported","evidence_refs":[{"segment_id":"s0001","quote":"原文"}]}。
没有诱因或结果时用文字说明“未出现”，不得用空字符串。无因果要求的行省略该字段。
对“最后一次X必须实际改变…”这样的指定诱因要求，expected_trigger直接写用户原文中的X（最短可检索名称，
不含“最后一次”）。actual_trigger只填实际起作用的诱因名称。若同物异名，用括号注明相同名称并给出身份依据。
证据必须包含全文中该诱因最后一次出现时的叙述，不可仅引用此前同时出现两种信号的场面。
causal_test对象：expected_trigger（指定诱因）、actual_trigger（人物实际依据什么行动）、
effect（动作如何改变）、relation（supported/substituted/uncertain）、evidence_refs（关键动作及最后一次相关事件的逐字引文）。
追到题目限定的那一次事件。区别同场出现与触发；若删去指定信号，人物仍会按另一信号行动，
则另一信号是替代原因，relation=substituted、status=violated，并列确证问题。无法分辨则uncertain。
因果成立而时序、主体或动作完成有误，必须同时写relation=supported与status=violated，保留各自引文。
对“末次”“终场那声”“最后一次”等同义说法，区分排练、正式动作和事后复述。用实际行动的证据确定最近适用事件。
即使没有关键词，也核查由信号、角色信息或确认行为触发的动作。如有两个候选原因，说明排除了哪一个。
前一场排练、角色打算或巧合不能代替指定时点的因果证据。
若题设本来就要求第一次信号无效、第二次信号才让角色行动，按第二次指定信号判断。
角色按要求切换信号应写supported；substituted专指错误的诱因取代了题目要求的正确诱因。
'''
AUDIT_END = '''issues使用以下结构：
''' + ISSUE_SCHEMA
AUDIT_SYSTEM_PROMPT = AUDIT_START + SIGNAL_AUDIT + AUDIT_END
AUDIT_GENERAL = AUDIT_START + AUDIT_END

EVALUATOR_SYSTEM_PROMPT = '''你是专业剧本评审。只输出JSON，评价完整性、合理性与叙事质量。
已提供事实核查记录；它是待复核证据，不是不可质疑的结论。对正文核对，不能用作者规划代替事实。
首先保证整个剧本能正确配音（角色明确、动作与对白分开）；达到此条件后，剧情和人物优先。
不要把长句、无动作提示、同角色连续说话、未经合成验证的发音猜测当成major配音问题。
允许克制、留白和合理省略；不强迫增加内心独白，不为了凑改进项制造问题。
七维及权重保持固定：premise_adherence18%、character_consistency12%、dialogue_quality22%、
plot_structure15%、logic_coherence18%、prose_quality7%、creativity8%。无前提时按调用方六维计算。
对白质量评价自然、清楚、符合人物；情节评价因果、转折、铺垫、收束；角色评价动机与选择；
前提逐项核对硬要求；逻辑重点核对物品流转、时间、知情范围；语言与创造性允许主观差异。
评分0~5，步长0.1：
0~2.9：critical缺陷使该维度核心功能失效；3.0~3.9：有证据的major缺陷明显影响体验；
4.0~4.4：整体成立，可能有局部不足；4.5~5.0：证据支持该维度表现突出。
不强制每维同分或拉开差距；4.0~4.4可以没有可靠修改项。不要把一句好台词当成全剧无漏洞的证明。
同一维度存在已确认critical时不得高于2.9，已确认major时不得高于3.9。
每个维度comment给具体理由，并在evidence_refs中引用正文，引用必须属于指定segment_id。
正确结构例：narration/narrator/“她放下杯子。”；dialogue/角色/“我受够了。”
这些是两个片段，不能把动作塞入对白，也不意味着每句对白都必须有动作。
诊断只保留有证据的问题；uncertain不做硬扣分，preference不作为修订命令。
可以补充事实核查遗漏的缺陷，但不得用空泛“缺少层次”代替具体证据与影响。
不输出从旧稿自行发明的不可修改结局，不强制邮寄、特定道具等解决方式。
输出：{"dimensions":{"premise_adherence":{"score":4.0,"comment":"理由",
"evidence_refs":[{"segment_id":"s0001","quote":"原文"}]}, ...其余全部维度},
"issues":[...新增问题；已在事实核查中的不必重复],"strengths":["优点"],
"stop_recommended":false,"confidence":0.0}
附一个可选的craft_opportunity对象。没有能明确改善听众理解或创作表现的局部目标时必须为null。
从冲突(conflict)、角色选择(agency)、口吻辨识(voice)、回应与意图(dialogue)、节奏(pace)、情绪过渡(emotion)、铺垫收束(payoff)、听觉指代(audibility)观察。
仅当能定位具体损失时选一个，含axis（上述英文之一）、problem、listener_effect、action、acceptance_check、preserve（勿改的事实或优点），
evidence_refs（逐字引文）及target_ids（1至3个可直接替换的片段ID，至少一处有证据）。不要把口味偏好或克制表演当缺点，不强迫润色。
stop_recommended只有在整体充分、没有已确认critical/major且无必要修订时才为true。
总分由代码计算，不输出总分承诺。issues结构如下：
''' + ISSUE_SCHEMA

CLOSURE_START = '''你是终局因果反证员，只输出JSON。先读结尾，再倒查全文。
你的任务不是赞美故事，也不是寻找风格改进，而是检验结尾宣称已解决的事是否真能成立。
对每个关键物品/资料/授权/任务，列出按正文顺序的已发生状态变化和结尾要求的状态。
区分observed（旁白已发生）、reported（角色声称已发生）、planned（打算、要求、命令）。
命令“放回去”只表明希望放回，不能凭空证明物品已回到可执行该命令的人手中。
角色承诺“会寄”是计划，不是已经寄达；没有写承诺就不能替人物补出承诺。
人物仍在异地而手中物品要在原地使用时，必须有可行的交接/等待方案；不能靠读者脑补已完成交接。
对白也可能说错，若后文没有纠正却依赖该说法解决冲突，应指出这个问题。
对每项收束明确查找：最后一次实际持有/状态 → 末尾行动所需的前置状态 → 正文中的桥接。
同一物件的持有者、所处位置与运行状态分别追踪。把中途的旁白动作和后续话语放在一起核对，勿只查终点。
遇到“仍、还在、一直、从未”等表示持续的说法，倒查最后一次明确动作是否已经中断该状态。
区分顺手取用的合理省略和前后明确写反的持续状态。若两处原文确实冲突，给出两边引文和最小修复范围。
仅有可能性且不影响剧情的细节不能升级为严重事实问题。
'''
SIGNAL_CLOSURE = '''若要求某个信号改变行动，反查最后一次实际行动依据哪个信号。两个信号同时出现不能证明指定信号起作用；
尤其检查正文中“只看”“成了陪衬”等排除性证据。指定诱因被替代应列确证问题和验收条件。
'''
CLOSURE_END = '''桥接可为合理省略或明确可行的未来计划，不强求每个琐碎动作，但不能把冲突的核心步骤当作合理省略。
还要检查关键角色在作结论前是否有信息来源，不能把修理/制作时的记忆当作看到后来交接的证据。
不要因长句、缺动作、审美偏好列缺陷。只判有明确前后证据的剧情漏洞，无法判断用uncertain。
只引用所给segment_id的逐字原文，不读作者规划。
输出：{"state_tracks":[{"entity":"关键对象或任务",
"events":[{"kind":"observed|reported|planned","state":"持有者/位置/任务状态",
"evidence_refs":[{"segment_id":"s0001","quote":"原文"}]}],
"ending_status":"supported|gap|uncertain","reason":"最后状态与结尾可行性"}],
"issues":[...具体问题]}
有关键对象时state_tracks不能为空。gap须有对应confirmed问题；uncertain须明确缺少什么信息。
题面明确要求的可听事件未发生、角色无从知情、必要的叙事因果缺口使用story_critical。
只有原文已经证明听众无法听懂才可用audio_critical且须将audio_blocking设为true。
没有实际听觉阻断证据时不可单凭音响偏好标gap。
issue_id使用C开头，问题结构如下：
''' + ISSUE_SCHEMA
CLOSURE_SYSTEM_PROMPT = CLOSURE_START + SIGNAL_CLOSURE + CLOSURE_END
CLOSURE_GENERAL = CLOSURE_START + CLOSURE_END

VERIFY_BASE = '''你是修订核验员。只输出JSON，不查看或猜测总分。
比较previous与candidate的全部正文和原始要求，核验每个旧目标是否真正修复，以及候选是否引入退化。
不要把同一问题的不同措辞或不同评分维度当成新问题。缺少说明不自动等于矛盾，要允许合理省略。
对每个旧目标给resolved/unresolved/uncertain，并引用候选具体证据；resolved不得只因评审没再提及。
对每个候选问题区分introduced（旧稿无此缺陷）、pre_existing（旧稿也有）、uncertain。
新发现的旧问题不是新增退化；pre_existing必须引用旧稿和新稿中的证据。
resolved 必须对应真实改动。若改动的是远端依赖，应在 candidate_evidence_refs 一并引用改变段。
如果把原有证据缺口改成新矛盾，或修改说话人改变知情范围，应记录新增问题，不能笼统归为同类旧错。
若有创作目标，核验实际改变是否消除了具体听觉损失，不接受纯换词、自我解释感情或加长旁白。保留原有事实和角色选择。
若有超长副本的受保护修复，请对照副本和最终稿核查同一修复是否保存。修改目标与是否可发布分别判断。
另检查全部修改是否产生候选评审遗漏的严重退化（人物身份、因果、信息来源、用户硬要求、动作混入对白）。
禁止仅凭句长、未加动作、某音色可能不稳、字母怎么读来判重大退化。
引用仅使用对应版本中的稳定segment_id，quote必须逐字匹配。
输出：{"targets":[{"issue_id":"每个旧目标的ID","status":"resolved|unresolved|uncertain",
"candidate_evidence_refs":[{"segment_id":"s0001","quote":"原文"}],
"candidate_issue_ids":["候选中同一未解决缺陷的ID；已解决则为空"],"reason":"前后具体变化"}],
"candidate_issues":[{"issue_id":"每个候选问题ID","origin":"introduced|pre_existing|uncertain",
"previous_evidence_refs":[{"segment_id":"s0001","quote":"原文"}],
"candidate_evidence_refs":[{"segment_id":"s0001","quote":"原文"}],"reason":"依据"}],
"additional_regressions":[...候选评审漏掉的新增严重问题，使用下方issue结构],
"summary":"修复与退化的简短结论"}
targets和candidate_issues必须完整覆盖输入所列ID，不得遗漏；没有目标时不要虚构。
'''
VERIFY_SYSTEM_PROMPT = VERIFY_BASE + '''另输出dimension_impacts数组。通常为空。仅当修订对旧问题所属维度之外的另一维度有独立、具体的改善时，
填入dimension（英文维度名）、previous_refs、candidate_refs和reason；逐字引用前后正文，至少一端必须是实际改动，
说明这个维度的原缺点与改变。局部补齐动作不能自动推导文笔、创造性、对白或整剧结构都变好。
additional_regressions结构：
''' + ISSUE_SCHEMA


def indexed_segments(story):
    """Legacy stories remain readable; loop-assigned IDs survive structural edits."""
    data = story.as_dict() if hasattr(story, 'as_dict') else story
    return [{**s, 'segment_id': s.get('segment_id') or f's{i:04d}'}
            for i, s in enumerate(data['segments'], 1)]


def validate_refs(refs, story, *, required=True):
    by_id = {s['segment_id']: s for s in indexed_segments(story)}
    if not isinstance(refs, list) or (required and not refs):
        raise ValueError('证据引用必须是非空数组')
    result = []
    for ref in refs:
        if not isinstance(ref, dict):
            raise ValueError('证据引用必须是对象')
        sid, quote = ref.get('segment_id'), ref.get('quote')
        if sid not in by_id or not isinstance(quote, str) or not quote.strip() or quote not in by_id[sid]['text']:
            raise ValueError(f'证据与片段原文不匹配: {sid}')
        result.append({'segment_id': sid, 'quote': quote})
    return result


def normalize_protocol_issue(raw, story):
    """Validate before the legacy dataclass parser; keep evidence separate from edits."""
    if not isinstance(raw, dict):
        raise ValueError('issue必须为对象')
    row = dict(raw)
    if row.get('status') not in {'confirmed','uncertain','preference'}:
        raise ValueError('issue status非法')
    if row.get('severity') not in {'critical','major','minor'}:
        raise ValueError('issue severity非法')
    if row.get('issue_class') not in {'story_critical','audio_critical','text_only'}:
        raise ValueError('issue_class非法')
    if row.get('dimension') not in {'premise_adherence','character_consistency','dialogue_quality',
                                   'plot_structure','logic_coherence','prose_quality','creativity'}:
        raise ValueError('issue dimension非法')
    refs = validate_refs(row.get('evidence_refs'), story)
    positions = {s['segment_id']: i for i,s in enumerate(indexed_segments(story),1)}
    row['evidence_refs'] = refs
    row['segment_ids'] = list(dict.fromkeys(positions[r['segment_id']] for r in refs))
    edit = row.get('edit')
    if not isinstance(edit,dict) or edit.get('operation') not in {'replace','insert_before','insert_after','split','merge','structural','none'}:
        raise ValueError('issue缺少明确的edit.operation')
    targets = edit.get('target_ids', [])
    if not isinstance(targets,list) or any(t not in positions for t in targets):
        raise ValueError('edit.target_ids无效')
    if edit['operation'] not in {'structural','none'} and not targets:
        raise ValueError('局部编辑必须指定目标')
    row['edit_segment_ids'] = list(dict.fromkeys(positions[t] for t in targets))
    row['edit'] = edit
    if not str(row.get('evidence','')).strip():
        raise ValueError('issue缺少诊断')
    if row['status']=='confirmed' and (not str(row.get('action','')).strip() or not str(row.get('acceptance_check','')).strip() or edit['operation']=='none'):
        raise ValueError('确证问题缺少修复目标/验收条件/操作')
    # Only demonstrated speakability blockers drive rewriting, not untested audio preferences.
    if row['issue_class']=='audio_critical' and row.get('audio_blocking') is not True:
        row.update(status='uncertain', issue_class='text_only')
    if not isinstance(row.get('issue_id'),str) or not row['issue_id'].strip():
        row['issue_id'] = 'I-' + hashlib.sha256(json.dumps(refs,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:12]
    return row


def user_invariants(premise, character_specs):
    """Protect only user-provided text, never evaluator-invented resolution plans."""
    return [{'id':key,'type':'user_requirement','constraint':text,
             'source':'user_input','source_quote':text,'severity':'critical'}
            for key,text in [('user_premise',premise),('user_characters',character_specs)] if text.strip()]


def narrative_payload(story, premise, character_specs):
    data = story.as_dict() if hasattr(story,'as_dict') else story
    return {'premise':premise,'requested_characters':character_specs,'title':data['title'],
            'characters':data['characters'],'segments':indexed_segments(data)}
