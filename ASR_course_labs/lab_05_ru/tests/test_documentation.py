import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DocumentationTests(unittest.TestCase):
    def test_handout_states_the_canonical_dataset_models_and_outputs(self):
        handout = (ROOT / "LAB_05_HANDOUT.md").read_text(encoding="utf-8")
        for expected in ("large-v3-turbo", "nvidia/nemotron-3.5-asr-streaming-0.6b", "GigaAM-v4", "google/fleurs", "test", "ru_ru", "en_us", "WER", "CER", "--acknowledge-model-terms"):
            self.assertIn(expected, handout)
