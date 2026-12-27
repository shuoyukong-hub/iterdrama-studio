#!/usr/bin/env python3
"""Generate/review a fresh script, plan acting, then render with Doubao.

Secrets are environment/.env values or hidden input, never CLI arguments.
Task JSON contains premise, characters, target_word_count and voice_map.
All outputs and iteration evidence are isolated in --out.
"""
import argparse
import dataclasses
import getpass
import html
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--stage', choices=['all', 'text', 'render'], default='all')
    p.add_argument('--llm-role', choices=['writer', 'evaluator'], default=None, help='Explicit legacy single-role mode')
    p.add_argument('--prompt-key', action='store_true')
    p.add_argument('--retry-failed', action='store_true')
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / '.pipeline.lock').open('a')
    from dialogue.file_lock import exclusive
    exclusive(lock)
    task = json.loads(args.task.read_text(encoding='utf-8'))
    from dialogue.minimax_tts import _atomic_json as save_json
    from audio_drama.model_router import get_client, get_model
    writer_role = args.llm_role or 'writer'
    evaluator_role = args.llm_role or 'evaluator'
    model = get_model(writer_role)
    config = dict(task=task, llm_role=args.llm_role, model=model, tts='seed-tts-2.0')
    if not args.llm_role:
        config.update(evaluator_model=get_model(evaluator_role), director='global_arc')
    config_file = out / 'run_config.json'
    if config_file.exists() and json.loads(config_file.read_text(encoding='utf-8')) != config:
        raise ValueError('实验配置已变化，请使用新输出目录。')
    save_json(config_file, config)
    # Capture final responses and usage-neutral call metadata, never hidden reasoning/credentials.
    import dialogue.Voice_Prompt as vp
    original = vp.llm_chat
    calls = out / 'llm_calls'
    calls.mkdir(exist_ok=True)
    counter = len(list(calls.glob('*.json')))
    def tracked(*a, **kw):
        nonlocal counter
        counter += 1
        path = calls / f'{counter:03d}.json'
        record = {'model': kw.get('model_name', vp.DS_MODEL), 'status': 'running'}
        save_json(path, record)
        start = time.monotonic()
        print(f'[LLM {counter}] {record["model"]} 开始', flush=True)
        try:
            result = original(*a, **kw)
            record.update(status='complete', content=result[1])
            return result
        except Exception as exc:
            record.update(status='failed', error_type=type(exc).__name__, http_status=getattr(exc,'status_code',None))
            raise
        finally:
            record['elapsed_s'] = round(time.monotonic()-start, 2)
            save_json(path, record)
            print(f'[LLM {counter}] {record["status"]} {record["elapsed_s"]}秒', flush=True)
    vp.llm_chat = tracked
    # audio_drama.__init__ imports these modules eagerly, before installing the tracer.
    from audio_drama import generator, evaluator
    original_bound = (generator.llm_chat, evaluator.llm_chat)
    generator.llm_chat = evaluator.llm_chat = tracked
    from audio_drama.generator import _story_from_data
    from audio_drama.orchestrator import run_loop
    from emotion_arc.performance_plan import build_performance_plan, validate_plan
    accepted = out / 'accepted_story.json'
    def callback(record):
        folder = out / 'iterations' / f'round_{record.iteration:02d}'
        save_json(folder / 'story.json', record.story.as_dict())
        save_json(folder / 'evaluation.json', record.evaluation.as_dict())
        save_json(folder / 'decision.json', {k:v for k,v in dataclasses.asdict(record).items() if k not in ('story','evaluation')})
        print(f'[ROUND {record.iteration}] score={record.evaluation.overall_score} accepted={record.accepted}', flush=True)
    try:
        if not accepted.exists():
            if args.stage == 'render':
                raise ValueError('缺少已接受剧本，先运行 text 或 all。')
            client = get_client(writer_role)
            result = run_loop(premise=task['premise'], character_specs=task['characters'],
                word_count=task.get('target_word_count',1000), quality_threshold=task.get('quality_threshold',4.0),
                active_revision=task.get('active_revision', True),
                whole_revision=task.get('whole_revision', True),
                max_iterations=task.get('max_iterations',5), on_iteration=callback, verbose=True,
                writer_client=client, writer_model=model, evaluator_client=get_client(evaluator_role), evaluator_model=get_model(evaluator_role))
            save_json(accepted, {'story':result.story.as_dict(),'evaluation':result.evaluation.as_dict(),
                'score':result.final_score,'passed':result.passed,'stop_reason':result.stop_reason,
                'iteration_count':len(result.iterations)})
        saved = json.loads(accepted.read_text(encoding='utf-8'))
        story = _story_from_data(saved['story'],task.get('target_word_count',1000))
        (out / 'final_story.md').write_text('# '+story.title+'\n\n'+'\n\n'.join(
            f'**{s.speaker if s.type=="dialogue" else "旁白"}：** {s.text}' for s in story.segments), encoding='utf-8')
        plan_file = out / 'performance_plan.json'
        voices = task['voice_map']
        if plan_file.exists():
            plan = validate_plan(story, voices, json.loads(plan_file.read_text(encoding='utf-8')))
        else:
            from emotion_arc.arc_predictor import predict_emotion_arc, EmotionArc
            arc_path = out / 'emotion_arc.json'
            director = get_client(writer_role)
            if arc_path.exists():
                arc = EmotionArc.from_dict(json.loads(arc_path.read_text(encoding='utf-8')))
            else:
                text = '\n'.join(seg.speaker + '：' + seg.text for seg in story.segments)
                arc = predict_emotion_arc(text, story.title, client=director, model_name=model)
                save_json(arc_path, arc.as_dict())
            plan = build_performance_plan(story, voices, contextual=True, arc=arc, client=director, model=model)
            save_json(plan_file, plan)
        if args.stage == 'text':
            save_json(out/'completion.json',{'status':'text_and_plan_complete','audio_generated':False,'score':saved['score']})
            return
        if args.prompt_key:
            os.environ['DOUBAO_API_KEY'] = getpass.getpass('豆包 API Key（隐藏输入）: ').strip()
        from audio_drama.atts_bridge import synthesize_story
        audio = synthesize_story(story, voices, str(out/'drama.wav'), tts_backend='doubao',
            performance_plan=plan, use_emotion_arc=True, retry_failed=args.retry_failed)
        save_json(out/'synthesis_result.json',audio.as_dict())
        paragraphs = ''.join('<p><b>'+html.escape(s.speaker if s.type=='dialogue' else '旁白')+
                             '：</b>'+html.escape(s.text)+'</p>' for s in story.segments)
        (out/'listen.html').write_text('<!doctype html><meta charset="utf-8"><title>'+html.escape(story.title)+
            '</title><style>body{font:18px sans-serif;max-width:880px;margin:40px auto;line-height:1.8}audio{width:100%;position:sticky;top:0}</style><h1>'+html.escape(story.title)+
            '</h1><audio controls src="drama.wav"></audio>'+paragraphs,encoding='utf-8')
        save_json(out/'completion.json',{'status':'complete','audio_generated':True,'score':saved['score'],
            'passed':saved['passed'],'duration_s':audio.duration_s,'segments':audio.rendered_count,
            'listening_review':'pending'})
        print('[COMPLETE]',out,flush=True)
    except Exception as exc:
        save_json(out/'last_error.json',{'type':type(exc).__name__,'http_status':getattr(exc,'status_code',None)})
        print('[FAILED]',type(exc).__name__,getattr(exc,'status_code',''),flush=True)
        return 1
    finally:
        vp.llm_chat = original
        generator.llm_chat, evaluator.llm_chat = original_bound
        lock.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
