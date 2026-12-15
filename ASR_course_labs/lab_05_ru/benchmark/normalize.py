"""Каноническая нормализация текста и корпусные метрики ошибок ASR."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass


NORMALIZER_VERSION = "1"


def normalize_for_scoring(text: str, language: str) -> str:
    """Нормализует транскрипт, не изменяя границы слов."""
    if language not in {"en", "ru"}:
        raise ValueError("язык должен быть 'en' или 'ru'")
    normalized = unicodedata.normalize("NFKC", text).lower()
    kept: list[str] = []
    for char in normalized:
        if char == "'":
            kept.append(char)
        elif char.isspace():
            kept.append(" ")
        elif unicodedata.category(char).startswith("P"):
            continue
        else:
            kept.append(char)
    return " ".join("".join(kept).split())


def _distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, ref_token in enumerate(reference, start=1):
        current = [row]
        for column, hyp_token in enumerate(hypothesis, start=1):
            current.append(min(
                previous[column] + 1,
                current[column - 1] + 1,
                previous[column - 1] + (ref_token != hyp_token),
            ))
        previous = current
    return previous[-1]


@dataclass(frozen=True)
class ScoreSummary:
    word_errors: int
    word_reference_length: int
    character_errors: int
    character_reference_length: int

    @property
    def wer(self) -> float:
        return self.word_errors / self.word_reference_length if self.word_reference_length else 0.0

    @property
    def cer(self) -> float:
        return self.character_errors / self.character_reference_length if self.character_reference_length else 0.0


def score(references: list[str], hypotheses: list[str], language: str) -> ScoreSummary:
    """Вычисляет корпусные WER и CER на каноническом представлении текста."""
    if len(references) != len(hypotheses):
        raise ValueError("списки эталонных и распознанных текстов должны иметь одинаковую длину")
    word_errors = word_length = character_errors = character_length = 0
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        normalized_reference = normalize_for_scoring(reference, language)
        normalized_hypothesis = normalize_for_scoring(hypothesis, language)
        reference_words = normalized_reference.split() if normalized_reference else []
        hypothesis_words = normalized_hypothesis.split() if normalized_hypothesis else []
        reference_characters = list(normalized_reference.replace(" ", ""))
        hypothesis_characters = list(normalized_hypothesis.replace(" ", ""))
        word_errors += _distance(reference_words, hypothesis_words)
        word_length += len(reference_words)
        character_errors += _distance(reference_characters, hypothesis_characters)
        character_length += len(reference_characters)
    return ScoreSummary(word_errors, word_length, character_errors, character_length)
