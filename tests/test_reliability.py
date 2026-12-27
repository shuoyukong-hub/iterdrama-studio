"""Offline regressions; all LLM/TTS calls are mocked, no credentials consumed."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from test_refinement_loop import make_story, make_evaluation
from audio_drama.orchestrator import run_loop, _accept_revision
from audio_drama.evaluator import _parse_evaluation, DIMENSION_WEIGHTS
from audio_drama.generator import Segment, CharacterSpec, _preserve_untouched_segments, validate_story
from dialogue.Voice_Prompt import llm_chat, LLMOutputError
from dialogue.minimax_tts import synthesize_story_minimax, synthesize_minimax_line
from emotion_arc.arc_predictor import EmotionArc, ArcPoint
from emotion_arc.performance_plan import _constrain, build_performance_plan, validate_plan


def clean_eval(score=4.5):
    ev = make_evaluation(score)
    ev.issues = []
    ev.critical_issues = []
    return ev


class LoopRegressionTests(unittest.TestCase):
    def test_accepted_revision_is_returned_even_when_heuristics_tie(self):
        old, new = make_story('old'), make_story('new')
        with patch('audio_drama.orchestrator.generate_story',return_value=(old,'','')), \
             patch('audio_drama.orchestrator.refine_story',return_value=(new,'','')), \
             patch('audio_drama.orchestrator.evaluate_story',side_effect=[make_evaluation(3),clean_eval()]):
            result = run_loop('p',verbose=False,max_iterations=2)
        self.assertIs(result.story,new)
        self.assertEqual(result.final_score,result.evaluation.overall_score)
        self.assertTrue(result.passed)
        self.assertTrue(result.evaluation.passed)

    def test_rejected_candidate_with_better_heuristic_never_escapes(self):
        old, new = make_story('old'),make_story('new')
        old.segments[0].text='很长的句子'*20
        with patch('audio_drama.orchestrator.generate_story',return_value=(old,'','')), \
             patch('audio_drama.orchestrator.refine_story',return_value=(new,'','')), \
             patch('audio_drama.orchestrator.evaluate_story',side_effect=[make_evaluation(3),make_evaluation(4)]):
            result=run_loop('p',verbose=False,max_iterations=2)
        self.assertIs(result.story,old)
        self.assertFalse(result.iterations[-1].accepted)

    def test_critical_increase_not_offset_by_major_decrease(self):
        old=make_evaluation(3)
        old.critical_issues=[]
        old.issues=old.issues*3
        new=copy.deepcopy(old)
        new.issues=new.issues[:1]
        new.issues[0].severity='critical'
        self.assertFalse(_accept_revision(old,new)[0])

    def test_detail_length_change_fails_instead_of_bypassing_protection(self):
        old,new=make_story('old'),make_story('new')
        new.segments.append(Segment('narration','narrator','新增'))
        with self.assertRaisesRegex(ValueError,'片段数'):
            _preserve_untouched_segments(old,new,[{'segment_ids':[2]}],'detail')


class LLMTests(unittest.TestCase):
    def client(self, content='{}', finish='stop', host='https://api.deepseek.com/v1'):
        create=Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish,
            message=SimpleNamespace(content=content,reasoning_content='private reasoning'))]))
        return SimpleNamespace(base_url=host, chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    def test_disable_thinking_and_json_are_sent(self):
        c=self.client()
        llm_chat(c,None,[],enable_thinking=False,model_name='deepseek-v4-pro',json_mode=True)
        args=c.chat.completions.create.call_args.kwargs
        self.assertEqual(args['extra_body'],{'thinking':{'type':'disabled'}})
        self.assertEqual(args['response_format'],{'type':'json_object'})

    def test_other_provider_gets_no_deepseek_option(self):
        c=self.client(host='https://example.test/v1')
        with patch.dict('os.environ',{'LLM_JSON_MODE':'0'}):
            llm_chat(c,None,[],enable_thinking=False,model_name='claude-test',json_mode=True)
        self.assertNotIn('extra_body',c.chat.completions.create.call_args.kwargs)
        self.assertNotIn('response_format',c.chat.completions.create.call_args.kwargs)

    def test_truncated_or_empty_completion_never_returns_reasoning(self):
        for content,finish in [('', 'length'),('  ','stop'),('{}','content_filter')]:
            with self.subTest(finish=finish),self.assertRaises(LLMOutputError):
                llm_chat(self.client(content,finish),None,[])

    def test_invalid_evaluation_rejected(self):
        valid={'dimensions':{k:{'score':4} for k in DIMENSION_WEIGHTS}}
        for value in (6,-1,float('nan'),float('inf'),'N/A'):
            bad=copy.deepcopy(valid)
            bad['dimensions']['creativity']['score']=value
            with self.subTest(value=value),self.assertRaises(ValueError):
                _parse_evaluation(bad,4,DIMENSION_WEIGHTS)
        del valid['dimensions']['creativity']
        with self.assertRaisesRegex(ValueError,'缺失'):
            _parse_evaluation(valid,4,DIMENSION_WEIGHTS)


class PlanTests(unittest.TestCase):
    def test_arc_roundtrip_and_legacy(self):
        arc=EmotionArc('t',[ArcPoint(0,'neutral',.2,'normal'),ArcPoint(1,'sad',.8,'slow')],'s')
        self.assertEqual(arc,EmotionArc.from_dict(arc.as_dict()))
        old=arc.as_dict()
        for p in old['arc']:
            p['position']=p.pop('position_pct')
        self.assertEqual(arc,EmotionArc.from_dict(old))
        for value in [float('nan'),2]:
            bad=arc.as_dict();bad['arc'][0]['intensity']=value
            with self.assertRaises(ValueError):EmotionArc.from_dict(bad)

    def test_actor_state_is_isolated_and_narration_is_stable(self):
        story=make_story('p')
        story.segments=[Segment('dialogue','甲','甲一'),Segment('dialogue','乙','乙一'),
                        Segment('dialogue','甲','甲二'),Segment('narration','narrator','旁白')]
        raw=[dict(index=1,emotion='sad',intensity=.3,speed=.9),
             dict(index=2,emotion='angry',intensity=.9,speed=1.1),
             dict(index=3,emotion='happy',intensity=.9,speed=1.1),
             dict(index=4,emotion='angry',intensity=1,speed=1.1,action='gasps',reason='测试')]
        plan=_constrain(story,{'甲':'a','乙':'b','narrator':'n'},raw)
        self.assertEqual(plan[2]['emotion'],'sad')
        self.assertLessEqual(plan[2]['speed'],.94)
        self.assertLessEqual(plan[2]['intensity'],.48)
        self.assertEqual((plan[3]['emotion'],plan[3]['speed'],plan[3]['action']),('neutral',1.,''))

    def test_event_permits_category_transition(self):
        story=make_story('p')
        raw=[dict(index=i+1,emotion=e,intensity=.5,speed=1,event='得知真相' if i else '')
             for i,e in enumerate(['sad','happy','happy'])]
        plan=_constrain(story,{'甲':'a'},raw)
        self.assertEqual(plan[1]['emotion'],'happy')

    def test_plan_cannot_be_reused_for_changed_text(self):
        story=make_story('p');voices={'甲':'a'}
        plan=build_performance_plan(story,voices,contextual=False)
        story.segments[1].text='changed'
        with self.assertRaises(ValueError):validate_plan(story,voices,plan)

    def test_contextual_plan_contains_speakers_and_uses_validated_output(self):
        story=make_story('p')
        payload={'segments':[dict(index=i+1,emotion='sad',speed=.96,intensity=.4,
                  event='得知离别',reason='压住情绪',action='',pause_after_s=.2) for i in range(3)]}
        with patch('dialogue.Voice_Prompt.load_model_and_tokenizer',return_value=(None,None)), \
             patch('dialogue.Voice_Prompt.llm_chat',return_value=('',json.dumps(payload))) as call:
            plan=build_performance_plan(story,{'甲':'a'})
        self.assertEqual(plan[0]['emotion'],'sad')
        sent=json.loads(call.call_args.args[2][1]['content'])
        self.assertEqual(sent['context'][0]['speaker'],'甲')


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output=Path(self.temp.name)/'story.wav'
        self.story=make_story('p')
        self.voice={'甲':'a'}
        self.audio=np.ones(3200,dtype=np.float32)*.1

    def render(self,**kwargs):
        return synthesize_story_minimax(self.story,self.voice,str(self.output),
            use_emotion_arc=False,verbose=False,**kwargs)

    def test_failure_preserves_final_and_resume_calls_only_failed_line(self):
        self.output.write_bytes(b'old final')
        with patch('dialogue.minimax_tts.synthesize_minimax_line',
                   side_effect=[(self.audio,32000),RuntimeError('fail'),(self.audio,32000)]):
            with self.assertRaisesRegex(RuntimeError,'未替换成品'):self.render()
        self.assertEqual(self.output.read_bytes(),b'old final')
        pending=Path(str(self.output)+'.pending.json')
        self.assertEqual(json.loads(pending.read_text())['status'],'incomplete')
        with patch('dialogue.minimax_tts.synthesize_minimax_line',return_value=(self.audio,32000)) as call:
            result=self.render()
        self.assertEqual(call.call_count,1)
        self.assertEqual(result['rendered'],3)
        self.assertFalse(pending.exists())
        saved=json.loads(Path(result['manifest_path']).read_text())
        self.assertEqual(saved['audio_sha256'],hashlib.sha256(self.output.read_bytes()).hexdigest())
        self.assertEqual(saved['performance_plan'],result['performance_plan'])

    def test_bad_samplerate_or_empty_audio_never_exports(self):
        for audio,rate in [(self.audio,24000),(np.array([],dtype=np.float32),32000)]:
            with patch('dialogue.minimax_tts.synthesize_minimax_line',return_value=(audio,rate)):
                with self.assertRaises(RuntimeError):self.render(resume=False)
            self.assertFalse(self.output.exists())

    def test_voice_binding_is_required_before_api_call(self):
        with patch('dialogue.minimax_tts.synthesize_minimax_line') as call:
            with self.assertRaises(ValueError):
                synthesize_story_minimax(self.story,{},str(self.output),use_emotion_arc=False)
        call.assert_not_called()

    def test_changed_voice_does_not_reuse_audio_cache(self):
        with patch('dialogue.minimax_tts.synthesize_minimax_line',return_value=(self.audio,32000)) as call:
            self.render()
            self.voice={'甲':'different'}
            self.render()
        self.assertEqual(call.call_count,6)

    def test_minimax_bridge_does_not_load_local_registry(self):
        from audio_drama.atts_bridge import synthesize_story
        with patch('audio_drama.atts_bridge.load_registry',side_effect=AssertionError('local registry loaded')), \
             patch('dialogue.minimax_tts.synthesize_minimax_line',return_value=(self.audio,32000)):
            result=synthesize_story(self.story,voice_map=self.voice,output_path=str(self.output),
                                    tts_backend='minimax',use_emotion_arc=False,verbose=False)
        self.assertEqual(result.rendered_count,3)
        self.assertTrue(result.manifest_path)

    def test_request_has_fixed_identity_parameters_and_no_automatic_gasp(self):
        with patch('dialogue.minimax_tts._call_t2a',return_value={'data':{'audio':'00'}}) as call, \
             patch('soundfile.read',return_value=(self.audio,32000)):
            synthesize_minimax_line('别走！','a',emotion='angry',intensity=1,speed=.963)
        body=json.loads(call.call_args.args[0])
        self.assertEqual(body['text'],'别走！')
        self.assertEqual(body['voice_setting']['vol'],1)
        self.assertEqual(body['voice_setting']['pitch'],0)
        self.assertEqual(body['voice_setting']['speed'],.963)


if __name__=='__main__':unittest.main()
