"""Проверяемые записи, используемые модулями бенчмарка."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PredictionRecord:
    item_id: str
    language: str
    reference: str
    hypothesis: str
    raw_hypothesis: str
    audio_seconds: float
    inference_seconds: float
    status: str = "completed"

    def __post_init__(self) -> None:
        if not self.item_id:
            raise ValueError("item_id не должен быть пустым")
        if self.language not in {"en", "ru"}:
            raise ValueError("язык должен быть 'en' или 'ru'")
        if self.audio_seconds < 0:
            raise ValueError("audio_seconds не должен быть отрицательным")
        if self.inference_seconds < 0:
            raise ValueError("inference_seconds не должен быть отрицательным")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunDescriptor:
    model_name: str
    model_id: str
    language: str
    dataset_fingerprint: str
    normalizer_version: str
    decoding: dict[str, Any] = field(default_factory=dict)
    model_revision: str | None = None
    device: str = "unknown"
    precision: str = "unknown"

    def __post_init__(self) -> None:
        if not all((self.model_name, self.model_id, self.dataset_fingerprint, self.normalizer_version)):
            raise ValueError("идентифицирующие поля дескриптора запуска не должны быть пустыми")
        if self.language not in {"en", "ru"}:
            raise ValueError("язык должен быть 'en' или 'ru'")

    def compatibility_key(self) -> str:
        decoding = json.dumps(self.decoding, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return "|".join((self.model_name, self.model_id, self.language, self.dataset_fingerprint, self.normalizer_version, decoding))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
