"""Общий контракт адаптера; импорты должны оставаться лёгкими."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from benchmark.dataset import AudioItem
from benchmark.normalize import NORMALIZER_VERSION
from benchmark.schema import PredictionRecord, RunDescriptor


@dataclass(frozen=True)
class AdapterSettings:
    language: str
    device: str = "cuda"
    precision: str = "float16"
    decoding: dict[str, Any] = field(default_factory=dict)
    gigaam_english_supported: bool = True


class ASRAdapter(ABC):
    model_name: str
    model_id: str
    model_revision: str | None = None

    def __init__(self, settings: AdapterSettings):
        if settings.language not in {"en", "ru"}:
            raise ValueError("язык должен быть 'en' или 'ru'")
        self.settings = settings

    def descriptor(self, dataset_fingerprint: str = "pending") -> RunDescriptor:
        return RunDescriptor(self.model_name, self.model_id, self.settings.language, dataset_fingerprint, NORMALIZER_VERSION, self.decode_settings(), self.model_revision, self.settings.device, self.settings.precision)

    def decode_settings(self) -> dict[str, Any]:
        return dict(self.settings.decoding)

    def preflight(self) -> None:
        return None

    def prepare(self) -> None:
        """Однократно загружает ресурсы модели до измерения инференса для отдельных высказываний."""
        return None

    @abstractmethod
    def transcribe(self, item: AudioItem) -> PredictionRecord:
        raise NotImplementedError


def build_adapter(name: str, settings: AdapterSettings) -> ASRAdapter:
    from .gigaam import GigaAMAdapter
    from .nemotron import NemotronAdapter
    from .whisper import WhisperAdapter
    adapters = {"whisper": WhisperAdapter, "nemotron": NemotronAdapter, "gigaam": GigaAMAdapter}
    try:
        return adapters[name](settings)
    except KeyError as exc:
        raise ValueError(f"неизвестный адаптер: {name}") from exc
