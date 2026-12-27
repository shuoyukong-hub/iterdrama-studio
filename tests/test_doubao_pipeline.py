"""No network: completeness, casting, restart integrity, and routing regressions."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from test_refinement_loop import make_story
from dialogue.doubao_tts import synthesize_story_doubao
from emotion_arc.performance_plan import build_performance_plan


class DoubaoPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)/'story.wav'
        self.story = make_story('sample')
        self.voices = {'甲':'test-voice'}
        self.audio = np.sin(np.arange(3200)*.1).astype(np.float32)*.1
        self.key = patch('dialogue.audition_backends.setting',return_value='test-only')
        self.key.start()
        self.addCleanup(self.key.stop)

    def render(self, **kw):
        return synthesize_story_doubao(self.story,self.voices,self.output,
                                     use_emotion_arc=False,verbose=False,**kw)

    def test_failed_line_preserves_existing_output_and_resume_only_missing(self):
        self.output.write_bytes(b'old-complete-output')
        with patch('dialogue.audition_backends.synthesize',side_effect=[(self.audio,32000),RuntimeError('sensitive-provider-error')]) as synth:
            with self.assertRaises(RuntimeError):self.render()
            self.assertEqual(synth.call_count,2)
        self.assertEqual(self.output.read_bytes(),b'old-complete-output')
        pending=Path(str(self.output)+'.pending.json')
        self.assertNotIn('sensitive-provider-error',pending.read_text())
        with patch('dialogue.audition_backends.synthesize',return_value=(self.audio,32000)) as synth:
            with self.assertRaises(RuntimeError):self.render()
            synth.assert_not_called()
            result=self.render(retry_failed=True)
            self.assertEqual(synth.call_count,2)
        self.assertEqual(result['rendered'],3)
        self.assertFalse(pending.exists())

    def test_finished_run_makes_no_more_calls_and_matches_manifest(self):
        with patch('dialogue.audition_backends.synthesize',return_value=(self.audio,32000)) as synth:
            first=self.render()
            second=self.render()
            self.assertEqual(synth.call_count,3)
        self.assertEqual(first['audio_sha256'],second['audio_sha256'])
        self.assertTrue(all(r['cached'] for r in second['segment_records']))

    def test_voice_change_invalidates_audio_cache(self):
        with patch('dialogue.audition_backends.synthesize',return_value=(self.audio,32000)) as synth:
            self.render()
            self.voices={'甲':'other-voice'}
            self.render()
            self.assertEqual(synth.call_count,6)

    def test_silence_and_wrong_rate_cannot_publish(self):
        for audio,rate in [(np.zeros(100),32000),(self.audio,24000)]:
            with self.subTest(rate=rate),patch('dialogue.audition_backends.synthesize',return_value=(audio,rate)):
                with self.assertRaises(RuntimeError):self.render(retry_failed=True)
                self.assertFalse(self.output.exists())

    def test_tampered_cache_rejected_without_charge(self):
        with patch('dialogue.audition_backends.synthesize',return_value=(self.audio,32000)):
            result=self.render()
        Path(result['segment_records'][0]['wav']).write_bytes(b'corrupt')
        with patch('dialogue.audition_backends.synthesize') as synth:
            with self.assertRaises(RuntimeError):self.render()
            synth.assert_not_called()

    def test_missing_or_duplicate_binding_fails_before_network(self):
        from audio_drama.generator import Segment
        self.story.segments.append(Segment('narration','narrator','旁白内容'))
        for voices in ({'甲':'a'},{'甲':'a','narrator':'a'}):
            self.voices=voices
            with patch('dialogue.audition_backends.synthesize') as synth:
                with self.assertRaises(ValueError):self.render()
                synth.assert_not_called()

    def test_bridge_never_loads_local_registry(self):
        from audio_drama.atts_bridge import synthesize_story
        with patch('audio_drama.atts_bridge.load_registry',side_effect=AssertionError('local registry')), \
             patch('dialogue.audition_backends.synthesize',return_value=(self.audio,32000)):
            result=synthesize_story(self.story,self.voices,str(self.output),tts_backend='doubao',verbose=False)
        self.assertEqual(result.rendered_count,3)

    def test_director_uses_explicit_model_and_keeps_instructions_out_of_text(self):
        client=object()
        rows=[dict(index=i+1,emotion='neutral',delivery='轻声说话') for i in range(3)]
        with patch('dialogue.Voice_Prompt.llm_chat',return_value=('',json.dumps({'segments':rows}))) as call:
            plan=build_performance_plan(self.story,self.voices,client=client,model='configured-model')
        self.assertIs(call.call_args.args[0],client)
        self.assertEqual(call.call_args.kwargs['model_name'],'configured-model')
        from dialogue.audition_backends import compile_request
        request=compile_request(plan[0],'doubao','test-voice')
        self.assertEqual(request['payload']['req_params']['text'],self.story.segments[0].text)
        self.assertIn('轻声说话',request['payload']['req_params']['additions'])


if __name__=='__main__':unittest.main()
