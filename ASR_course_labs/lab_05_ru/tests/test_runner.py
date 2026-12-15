import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.dataset import AudioItem
from benchmark.runner import run_benchmark
from benchmark.schema import PredictionRecord, RunDescriptor


class FakeAdapter:
    def __init__(self):
        self.calls = 0

    def descriptor(self, fingerprint):
        return RunDescriptor("fake", "fake/model", "en", fingerprint, "1", {})

    def transcribe(self, item):
        self.calls += 1
        return PredictionRecord(item.item_id, "en", item.reference, item.reference, item.reference, item.audio_seconds, 0.5)


class RunnerTests(unittest.TestCase):
    def test_resume_does_not_transcribe_saved_items_twice(self):
        items = [AudioItem("a", "one", None, 1.0), AudioItem("b", "two", None, 2.0)]
        with tempfile.TemporaryDirectory() as directory:
            adapter = FakeAdapter()
            first = run_benchmark(adapter, items, "fingerprint", Path(directory))
            second = run_benchmark(adapter, items, "fingerprint", Path(directory))
        self.assertEqual(adapter.calls, 2)
        self.assertEqual(first.total_audio_seconds, 3.0)
        self.assertEqual(second.completed_items, 2)

    def test_generator_input_retains_total_audio_duration(self):
        items = (item for item in [AudioItem("a", "one", None, 1.0), AudioItem("b", "two", None, 2.0)])
        with tempfile.TemporaryDirectory() as directory:
            result = run_benchmark(FakeAdapter(), items, "fingerprint", Path(directory))
        self.assertEqual(result.total_audio_seconds, 3.0)
