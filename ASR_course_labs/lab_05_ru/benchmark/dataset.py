"""Метаданные тестового разбиения FLEURS и явная загрузка набора данных."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any

FLEURS_CONFIGS = {"en": "en_us", "ru": "ru_ru"}


@dataclass(frozen=True)
class AudioItem:
    item_id: str
    reference: str
    audio: Any
    audio_seconds: float
    sample_rate: int = 16000


def load_fleurs_test(language: str, revision: str | None = None):
    if language not in FLEURS_CONFIGS:
        raise ValueError("язык должен быть 'en' или 'ru'")
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RuntimeError("Установите зависимости из requirements.txt, чтобы скачать FLEURS.") from exc
    kwargs = {"split": "test", "streaming": True}
    if revision:
        kwargs["revision"] = revision
    return load_dataset("google/fleurs", FLEURS_CONFIGS[language], **kwargs).cast_column("audio", Audio(decode=False))


def decode_audio(audio: dict[str, Any]) -> tuple[Any, int]:
    """Декодирует запись FLEURS через SoundFile вместо TorchCodec."""
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("Установите soundfile для декодирования аудио FLEURS.") from exc
    source = BytesIO(audio["bytes"]) if audio.get("bytes") is not None else audio["path"]
    samples, sample_rate = sf.read(source, dtype="float32")
    return samples, sample_rate
