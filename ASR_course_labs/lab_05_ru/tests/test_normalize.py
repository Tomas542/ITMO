import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.normalize import normalize_for_scoring, score


class NormalizeTests(unittest.TestCase):
    def test_cyrillic_normalization_preserves_yo_and_removes_punctuation(self):
        self.assertEqual(normalize_for_scoring("Ёлка — это  тест!", "ru"), "ёлка это тест")

    def test_english_contraction_stays_one_word(self):
        self.assertEqual(normalize_for_scoring("Don't stop, please.", "en"), "don't stop please")

    def test_score_reports_hand_calculated_word_and_character_errors(self):
        result = score(["one two", "abc"], ["one", "adc"], "en")
        self.assertEqual(result.word_errors, 2)
        self.assertEqual(result.word_reference_length, 3)
        self.assertEqual(result.character_errors, 4)
        self.assertEqual(result.character_reference_length, 9)
        self.assertAlmostEqual(result.wer, 2 / 3)
        self.assertAlmostEqual(result.cer, 4 / 9)


if __name__ == "__main__":
    unittest.main()
