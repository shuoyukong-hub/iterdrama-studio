#!/usr/bin/env python3
"""Prepare, render and review a controlled voice audition; see --help."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from audio_drama import audition


def indices(value):
    result = set()
    for part in value.split(','):
        if '-' in part:
            start,end = map(int,part.split('-'))
            if end < start or end-start > 10000:
                raise ValueError('Invalid index range')
            result.update(range(start,end+1))
        else:
            result.add(int(part))
    return sorted(result)


def main():
    parser=argparse.ArgumentParser(description='同剧本后端对比、多候选试听与锁定导出')
    commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('prepare',help='固定剧本、表演计划、音色与对照条件；默认调用 LLM 规划')
    p.add_argument('--source',required=True)
    p.add_argument('--segments',required=True,help='原剧本 1-based 编号，如 14-22 或 14,15,18,20')
    p.add_argument('--key-segments',help='只为这些关键句生成多份演绎候选，默认全部对白')
    p.add_argument('--takes',type=int,default=3)
    p.add_argument('--plan',help='已有完整演绎计划 JSON，提供后不调用 LLM')
    p.add_argument('--offline',action='store_true',help='仅用中性计划创建测试项目，不代表有情绪的导演规划')
    p.add_argument('--voices',help='JSON: {minimax:{角色:ID},doubao:{角色:ID}}')
    p=commands.add_parser('configure',help='配置后端音色；锁定后拒绝变更')
    p.add_argument('--backend',required=True,choices=['minimax','doubao'])
    p.add_argument('--voices',required=True,help='JSON: {角色:ID}')
    p=commands.add_parser('render',help='调用已配置 API，保留成功候选并续跑；可能产生费用')
    p.add_argument('--backend',choices=['minimax','doubao'])
    p.add_argument('--max-calls',type=int,default=100)
    p.add_argument('--retry-failed',action='store_true',help='明确重试失败或中断的调用')
    p=commands.add_parser('serve',help='打开本机试听工作台')
    p.add_argument('--port',type=int,default=8765)
    p=commands.add_parser('select')
    p.add_argument('--candidate',required=True)
    p.add_argument('--lock',action='store_true')
    p=commands.add_parser('unlock')
    p.add_argument('--backend',required=True,choices=['minimax','doubao'])
    p.add_argument('--segment',type=int,required=True)
    p=commands.add_parser('export',help='全部句子锁定后导出；--preview 为未验收预览')
    p.add_argument('--backend',required=True,choices=['minimax','doubao'])
    p.add_argument('--preview',action='store_true')
    commands.add_parser('report')
    for p in commands.choices.values():
        p.add_argument('--session',required=True,help='试听项目目录')
    a=parser.parse_args()
    try:
        if a.command=='prepare':
            voices=json.loads(Path(a.voices).read_text(encoding='utf-8')) if a.voices else None
            result=audition.prepare(a.source,a.session,indices(a.segments),takes=a.takes,
                key_indices=indices(a.key_segments) if a.key_segments else None,
                plan_path=a.plan,contextual=not a.offline,voices=voices)
        elif a.command=='configure':
            result=audition.configure(a.session,a.backend,json.loads(Path(a.voices).read_text(encoding='utf-8')))
        elif a.command=='render':
            result=audition.render(a.session,backend=a.backend,max_calls=a.max_calls,retry_failed=a.retry_failed)
        elif a.command=='serve':
            from audio_drama.audition_server import serve
            serve(a.session,a.port)
            return
        elif a.command=='select':
            audition.select(a.session,a.candidate,locked=a.lock)
            result=audition.report(a.session)
        elif a.command=='unlock':
            audition.unlock(a.session,a.backend,a.segment)
            result=audition.report(a.session)
        elif a.command=='export':
            result={'output':audition.export(a.session,a.backend,preview=a.preview)}
        else:
            result=audition.report(a.session)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except (ValueError,RuntimeError,OSError) as exc:
        parser.exit(1,f'错误：{exc}\n')


if __name__=='__main__':
    main()
