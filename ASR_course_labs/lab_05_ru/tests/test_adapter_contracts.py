import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.adapters.base import AdapterSettings
from benchmark.adapters.gigaam import GigaAMAdapter
from benchmark.adapters.nemotron import NemotronAdapter
from benchmark.adapters.whisper import WhisperAdapter
from benchmark.dataset import AudioItem


class AdapterContractTests(unittest.TestCase):
    def test_adapters_expose_pinned_models_and_language_settings(self):
        self.assertEqual(WhisperAdapter(AdapterSettings(language="en")).descriptor().model_id, "large-v3-turbo")
        self.assertEqual(NemotronAdapter(AdapterSettings(language="ru")).descriptor().model_id, "nvidia/nemotron-3.5-asr-streaming-0.6b")
        self.assertEqual(NemotronAdapter(AdapterSettings(language="ru")).decode_settings()["target_lang"], "ru-RU")
        self.assertEqual(GigaAMAdapter(AdapterSettings(language="ru")).descriptor().model_revision, "rnnt")

    def test_gigaam_preflight_rejects_unsupported_english(self):
        adapter = GigaAMAdapter(AdapterSettings(language="en", gigaam_english_supported=False))
        with self.assertRaisesRegex(RuntimeError, "английского языка"):
            adapter.preflight()

    def test_gigaam_uses_longform_transcription_for_audio_over_30_seconds(self):
        adapter = GigaAMAdapter(AdapterSettings(language="ru", device="cpu", precision="float32"))
        adapter._model = Mock()
        adapter._model.transcribe_longform.return_value = {"raw": SimpleNamespace(text="длинная запись")}
        item = AudioItem("long", "эталон", [0.0], 30.1, 16000)
        with patch.dict(sys.modules, {"soundfile": SimpleNamespace(write=Mock())}):
            record = adapter.transcribe(item)
        adapter._model.transcribe_longform.assert_called_once()
        adapter._model.transcribe.assert_not_called()
        self.assertEqual(record.hypothesis, "длинная запись")
