import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.report import load_run, render_summary_table, write_reports
from benchmark.runner import RunResult
from benchmark.schema import PredictionRecord, RunDescriptor


class ReportTests(unittest.TestCase):
    def test_canonical_table_requires_all_three_models(self):
        run = RunResult(RunDescriptor("whisper", "large-v3-turbo", "en", "f", "1", {}), [], 0, 0.0, 0.0)
        table = render_summary_table("en", [run])
        self.assertIn("НЕПОЛНО", table)
        self.assertIn("WER", table)

    def test_alternate_whisper_is_labelled_as_an_extension(self):
        alternate = RunResult(RunDescriptor("whisper", "small", "en", "f", "1", {}), [], 0, 0.0, 0.0)
        table = render_summary_table("en", [alternate])
        self.assertIn("Дополнительные запуски", table)
        self.assertIn("small", table)

    def test_report_rejects_runs_with_different_dataset_fingerprints(self):
        whisper = RunResult(RunDescriptor("whisper", "large-v3-turbo", "en", "first", "1", {}), [], 0, 0.0, 0.0)
        nemotron = RunResult(RunDescriptor("nemotron", "nvidia/nemotron-3.5-asr-streaming-0.6b", "en", "second", "1", {}), [], 0, 0.0, 0.0)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "отпечатками набора данных"):
                write_reports("en", [whisper, nemotron], Path(directory))

    def test_saved_run_can_be_loaded_and_written_as_markdown_and_csv(self):
        descriptor = RunDescriptor("whisper", "large-v3-turbo", "en", "f", "1", {})
        prediction = PredictionRecord("one", "en", "Hello", "hello", "hello", 2.0, 1.0)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "manifest.json").write_text(__import__("json").dumps(descriptor.to_dict()), encoding="utf-8")
            (output / "predictions.jsonl").write_text(__import__("json").dumps(prediction.to_dict()) + "\n", encoding="utf-8")
            loaded = load_run(output)
            markdown, csv_path = write_reports("en", [loaded], output)
        self.assertTrue(markdown.name.endswith("comparison_en.md"))
        self.assertTrue(csv_path.name.endswith("comparison_en.csv"))
        self.assertEqual(loaded.total_audio_seconds, 2.0)
