import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.schema import PredictionRecord, RunDescriptor


class SchemaTests(unittest.TestCase):
    def test_prediction_record_rejects_negative_audio_duration(self):
        with self.assertRaisesRegex(ValueError, "audio_seconds"):
            PredictionRecord(
                item_id="sample-1",
                language="en",
                reference="hello",
                hypothesis="hello",
                raw_hypothesis="Hello.",
                audio_seconds=-1.0,
                inference_seconds=0.2,
            )

    def test_run_descriptor_has_stable_compatibility_key(self):
        descriptor = RunDescriptor(
            model_name="whisper",
            model_id="large-v3-turbo",
            language="ru",
            dataset_fingerprint="fingerprint",
            normalizer_version="1",
            decoding={"beam_size": 5},
        )
        self.assertEqual(
            descriptor.compatibility_key(),
            "whisper|large-v3-turbo|ru|fingerprint|1|{\"beam_size\":5}",
        )


if __name__ == "__main__":
    unittest.main()
