import copy
import json
import tempfile
import unittest
from pathlib import Path
import soundfile as sf
import numpy as np
from audio_drama.voice_library import build_local_catalog, import_doubao, filter_voices, declared_gender, declared_age


def page(voice='test-only-voice',resource='seed-tts-2.0'):
    return {'Result':{'Speakers':[{'VoiceType':voice,'ResourceID':resource,
        'Name':'测试音色','Gender':'女','Age':'青年','Description':'测试人物描述',
        'TrialURL':'https://example.test/sample.wav','Languages':[{'Language':'zh-cn','Text':'测试文本'}],
        'Emotions':[{'Value':'angry'}]}]}}


class LibraryTests(unittest.TestCase):
    def test_conflicting_gender_is_unknown(self):
        self.assertEqual(declared_gender('女性，青年','aishell3, male'),'unknown')
        self.assertEqual(declared_gender('female，young_adult'),'female')
        self.assertEqual(declared_age('男，35-45；沉稳'),'35-45')
        self.assertEqual(declared_age('沉稳磁性'),'unknown')

    def test_local_recovery_never_substitutes_default_audio(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); refs=root/'configs/voice_refs';refs.mkdir(parents=True)
            sf.write(refs/'voice.wav',np.zeros(2400),24000)
            legacy={'voice':{'ref_audio':'E:\\old\\voice.wav','desc':'女性，青年','style_hint':'male','transcript':'你好'},
                    'missing':{'ref_audio':'/old/missing.wav','desc':'男性'},
                    'wrong_id':{'ref_audio':'/old/voice.wav','desc':'男性'}}
            (root/'configs/speaker_registry.json').write_text(json.dumps({'speaker_registry':legacy}))
            data,audit=build_local_catalog(root)
            self.assertEqual(len(data['voices']),1)
            row=data['voices'][0]
            self.assertEqual(row['profile']['gender'],'unknown')
            self.assertEqual(row['samples'][0]['path'],'configs/voice_refs/voice.wav')
            self.assertFalse(row['provenance']['listening_verified'])
            self.assertEqual(audit['gender_label_conflicts'],1)
            self.assertEqual(audit['entries'][1]['status'],'missing_audio')

    def test_import_preserves_resource_profile_and_source(self):
        data=import_doubao(page())
        row=data['voices'][0]
        self.assertEqual(row['profile']['gender'],'female')
        self.assertEqual(row['profile']['age_label'],'青年')
        self.assertEqual(row['profile']['description'],'测试人物描述')
        self.assertEqual(row['resource_id'],'seed-tts-2.0')
        self.assertTrue(row['capabilities']['context_texts'])
        self.assertEqual(row['samples'][0]['transcript'],'测试文本')
        self.assertFalse(row['availability']['account_verified'])

    def test_unknown_labels_not_inferred_from_id(self):
        p=page('zh_female_elderly_test');raw=p['Result']['Speakers'][0]
        for key in ('Age','Gender','Description'):raw.pop(key)
        row=import_doubao(p)['voices'][0]
        self.assertEqual(row['profile']['gender'],'unknown')
        self.assertEqual(row['profile']['age_label'],'unknown')
        self.assertEqual(row['profile']['description'],'')

    def test_clone_capability_not_assumed(self):
        row=import_doubao(page(resource='seed-icl-2.0'))['voices'][0]
        self.assertEqual(row['capabilities']['context_texts'],'unknown')

    def test_pending_not_auto_approved(self):
        data=import_doubao(page())
        self.assertEqual(filter_voices(data),[])
        self.assertEqual(len(filter_voices(data,gender='female',age='青年',query='人物',include_pending=True)),1)
        data['voices'][0]['review']['status']='approved'
        self.assertEqual(len(filter_voices(data)),1)

    def test_pages_deduplicate_and_conflicts_reject(self):
        p=page();q=copy.deepcopy(p)
        self.assertEqual(len(import_doubao([p,q])['voices']),1)
        q['Result']['Speakers'][0]['Age']='老年'
        with self.assertRaisesRegex(ValueError,'Conflicting'):import_doubao([p,q])

    def test_provider_error_or_missing_resource_rejected(self):
        with self.assertRaises(ValueError):import_doubao({'ResponseMetadata':{'Error':{'Code':'denied'}}})
        p=page();del p['Result']['Speakers'][0]['ResourceID']
        with self.assertRaises(ValueError):import_doubao(p)


if __name__=='__main__':unittest.main()
