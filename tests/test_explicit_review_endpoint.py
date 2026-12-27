"""Offline endpoint selection. No account or running model is required."""
import os
from unittest import TestCase
from unittest.mock import patch

from audio_drama import model_router


class ReviewConfiguration(TestCase):
    def setUp(self):
        for cm in (patch.dict(os.environ, clear=True),
                   patch.object(model_router, "_load_project_dotenv", return_value={}),
                   patch.object(model_router, "_CLIENT_CACHE", {})):
            cm.start()
            self.addCleanup(cm.stop)

    def test_key_alone_never_selects_a_host(self):
        with patch.dict(os.environ, EVALUATOR_API_KEY="fixture"), patch.object(model_router, "OpenAI") as api:
            with self.assertRaisesRegex(ValueError, "EVALUATOR_BASE_URL"):
                model_router.get_client("evaluator")
            api.assert_not_called()

    def test_explicit_api_and_loopback_have_separate_keys(self):
        cloud = {"EVALUATOR_BASE_URL": "https://review.example/v1",
                 "EVALUATOR_API_KEY": "cloud-fixture", "EVALUATOR_MODEL": "reviewer"}
        with patch.object(model_router, "_load_project_dotenv", return_value=cloud):
            self.assertEqual(model_router._connection("evaluator"),
                             ("cloud-fixture", "https://review.example/v1", "reviewer"))
            with patch.dict(os.environ, EVALUATOR_BASE_URL="http://127.0.0.1:8000/v1"):
                self.assertEqual(model_router._connection("evaluator")[0], "local-loopback")

