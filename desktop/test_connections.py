"""Compatibility checks of the candidate against generated workspaces only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import os
import unittest
from unittest.mock import patch, Mock

import numpy as np
import soundfile as sf
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication,QPushButton
import wiki_picker
from local_speech import VoiceBank
from studio_data import DEFAULTS, desktop_settings, review_route
import services
import native_codex
import run_receipts


class ExternalLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name)
        self.bank=VoiceBank(root/'workspace')
        self.library=self.bank.root.parent/'角色音色库'
        self.assets=root/'project'/'desktop'/'assets'
        self.source=self.assets.parent.parent/'角色音色库'
        self.bundled=self.assets/'wiki_voices'
        self.mock=patch.object(wiki_picker,'ASSETS',self.assets)
        self.mock.start()
        self.addCleanup(self.mock.stop)

    def add_catalog(self,root):
        root.mkdir(parents=True,exist_ok=True)
        clip=dict(language='汉语',title='合成测试音',text='测试',file='sample.wav')
        (root/'catalog.json').write_text(json.dumps([dict(name='样本',portrait='none.png',clips=[clip])]),'utf8')
        sf.write(root/'sample.wav',np.sin(np.arange(24000)*.1)*.1,24000)

    def test_missing_library_can_still_import(self):
        self.assertIsNone(wiki_picker.catalog_root(self.bank))
        with patch.object(wiki_picker.QMessageBox,'information') as msg:
            wiki_picker.browse_wiki(None,self.bank)
            msg.assert_called_once()
        self.assertFalse(self.library.exists())
        sample=self.library.parent/'manual.wav'
        sample.parent.mkdir(parents=True)
        sf.write(sample,np.sin(np.arange(24000)*.05)*.1,24000)
        key=self.bank.add(sample,'自有素材','测试')
        self.assertTrue(self.bank.path(key).is_file())

    def test_compatible_layouts_and_priority(self):
        for path in [self.bundled,self.source,self.library]:
            self.add_catalog(path)
            self.assertEqual(wiki_picker.catalog_root(self.bank),path)

    def test_import_from_existing_catalog_without_remote_audio(self):
        self.add_catalog(self.library)
        def add_local_audio():
            dialog=self.app.activeModalWidget()
            button=next(w for w in dialog.findChildren(QPushButton) if w.text()=='加入参考语音库')
            button.click()
        QTimer.singleShot(120,add_local_audio)
        with patch.object(wiki_picker.QNetworkAccessManager,'get',side_effect=AssertionError('network prohibited')):
            wiki_picker.browse_wiki(None,self.bank)
        entries=self.bank.entries()
        self.assertEqual(len(entries),1)
        key=next(iter(entries))
        self.assertEqual(entries[key]['transcript'],'测试')
        self.assertTrue(self.bank.path(key).is_file())


class OfflineBoundaryTests(unittest.TestCase):
    def test_route_selection_is_stable(self):
        fresh = desktop_settings({})
        self.assertEqual((fresh["writer"], fresh["evaluator"], fresh["tts_engine"]),
                         ("deepseek-v4-flash", "gpt-6-sol", "breeze"))
        self.assertEqual(review_route(fresh), "codex")
        self.assertFalse(fresh["evaluator_url"])
        legacy = {"evaluator_url": "http://127.0.0.1:8800/v1", "evaluator": "small"}
        self.assertEqual(desktop_settings(legacy)["evaluator_route"], "api")
        self.assertEqual(desktop_settings(legacy)["evaluator"], "small")
        self.assertNotIn("evaluator_route", legacy)
        self.assertEqual(desktop_settings(dict(legacy,evaluator_route="codex"))["evaluator"], "gpt-6-sol")
        self.assertEqual(desktop_settings(dict(legacy,evaluator_route="api"))["evaluator_route"], "api")

    def test_unconfigured_or_unknown_route_never_opens_network(self):
        with patch('services.credential') as keys, patch('openai.OpenAI') as api, patch('native_codex.client') as cli:
            for route in ("api", "unknown", None):
                with self.assertRaises(ValueError):
                    services.connect("evaluator", dict(DEFAULTS, evaluator_route=route))
            api.assert_not_called()
            cli.assert_not_called()
            keys.assert_not_called()

    def test_cli_failure_does_not_load_an_api_key_or_retry(self):
        with patch('native_codex.client',side_effect=native_codex.CodexError('offline')) as client,\
             patch('services.credential') as keys, patch('openai.OpenAI') as api:
            with self.assertRaises(native_codex.CodexError):
                services.connect('evaluator',desktop_settings({}))
            client.assert_called_once()
            keys.assert_not_called()
            api.assert_not_called()

    def test_remote_keys_required(self):
        with patch.dict(os.environ, clear=True), patch('services.credential',return_value=''), patch('openai.OpenAI') as api:
            for role in ('writer','evaluator'):
                with self.assertRaises(ValueError):
                    services.connect(role,dict(DEFAULTS,evaluator_route="api",evaluator_url="https://review.example/v1"))
            api.assert_not_called()

    def test_receipts_store_counts_and_hashes_only(self):
        with TemporaryDirectory() as root,patch.dict(os.environ,ITERDRAMA_RECEIPTS=root),\
             patch.object(run_receipts,'_file',None),patch.object(run_receipts,'_mode',None):
            prompt='测试内容不入日志'
            raw='响应正文不入日志'
            response=Mock(status_code=200)
            response.request.content=json.dumps(dict(model='offline',messages=[dict(content=prompt)]))
            response.json.return_value=dict(id='internal-id',model='offline',choices=[dict(message=dict(content=raw),finish_reason='stop')],usage=dict(total_tokens=7))
            run_receipts.begin('sample','review')
            run_receipts.response('evaluator',1,response)
            data=(Path(root)/'sample.jsonl').read_text('utf8')
            for private in [prompt,raw,'internal-id']:
                self.assertNotIn(private,data)
            row=json.loads(data.splitlines()[-1])
            self.assertEqual(row['usage']['total_tokens'],7)
            self.assertEqual(row['content_sha256'],run_receipts.fingerprint(raw))


if __name__=='__main__':
    unittest.main(verbosity=2)
