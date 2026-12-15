import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_help_runs_from_another_directory(self):
        result = subprocess.run([sys.executable, str(ROOT / "scripts/run_lab_05.py"), "--help"], cwd="/tmp", capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("preflight", result.stdout)
        self.assertIn("report", result.stdout)
