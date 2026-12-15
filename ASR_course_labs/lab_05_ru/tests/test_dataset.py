import sys
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.dataset import FLEURS_CONFIGS, decode_audio, load_fleurs_test


class DatasetTests(unittest.TestCase):
    def test_supported_languages_map_to_required_fleurs_configs(self):
        self.assertEqual(FLEURS_CONFIGS, {"en": "en_us", "ru": "ru_ru"})

    def test_load_fleurs_disables_torchcodec_audio_decoding(self):
        dataset = unittest.mock.Mock()
        audio = unittest.mock.Mock()
        load_dataset = unittest.mock.Mock(return_value=dataset)
        fake_datasets = SimpleNamespace(Audio=lambda *, decode: (audio, decode), load_dataset=load_dataset)
        with patch.dict(sys.modules, {"datasets": fake_datasets}):
            self.assertIs(load_fleurs_test("ru"), dataset.cast_column.return_value)
        load_dataset.assert_called_once_with("google/fleurs", "ru_ru", split="test", streaming=True)
        dataset.cast_column.assert_called_once_with("audio", (audio, False))

    def test_decode_audio_reads_bytes_with_soundfile(self):
        read = unittest.mock.Mock(return_value=([0.25, -0.5], 16000))
        with patch.dict(sys.modules, {"soundfile": SimpleNamespace(read=read)}):
            samples, sample_rate = decode_audio({"path": None, "bytes": b"wave"})
        self.assertEqual(samples, [0.25, -0.5])
        self.assertEqual(sample_rate, 16000)
        self.assertIsInstance(read.call_args.args[0], BytesIO)

    def test_decode_audio_prefers_embedded_bytes_over_a_relative_path(self):
        read = unittest.mock.Mock(return_value=([0.0], 16000))
        with patch.dict(sys.modules, {"soundfile": SimpleNamespace(read=read)}):
            decode_audio({"path": "relative.wav", "bytes": b"wave"})
        self.assertIsInstance(read.call_args.args[0], BytesIO)
