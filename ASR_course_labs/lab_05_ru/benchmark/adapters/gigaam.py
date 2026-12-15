from __future__ import annotations

import os
import tempfile
import time

from benchmark.dataset import AudioItem
from benchmark.schema import PredictionRecord
from .base import ASRAdapter


class GigaAMAdapter(ASRAdapter):
    model_name = "gigaam"
    model_id = "ai-sage/GigaAM-v4"
    model_revision = "rnnt"

    def preflight(self) -> None:
        if self.settings.language == "en" and not self.settings.gigaam_english_supported:
            raise RuntimeError("Поддержка английского языка GigaAM-v4 rnnt недоступна в этой зафиксированной upstream-ревизии.")

    def decode_settings(self):
        return {"revision": "rnnt", "language": self.settings.language, **self.settings.decoding}

    def prepare(self) -> None:
        self.preflight()
        if hasattr(self, "_model"):
            return
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise RuntimeError("Установите transformers для запуска GigaAM-v4.") from exc
        self._model = AutoModel.from_pretrained(
            self.model_id,
            revision=self.model_revision,
            trust_remote_code=True,
            device=self.settings.device,
            fp16_encoder=self.settings.precision == "float16",
        ).eval()

    def transcribe(self, item: AudioItem) -> PredictionRecord:
        self.preflight()
        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError("Установите soundfile для запуска GigaAM-v4.") from exc
        self.prepare()
        started = time.perf_counter()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temporary:
            path = temporary.name
        try:
            sf.write(path, item.audio, item.sample_rate)
            result = self._model.transcribe_longform(path) if item.audio_seconds > 30.0 else self._model.transcribe(path)
            raw = result["raw"].text if isinstance(result, dict) else result.text
        finally:
            os.unlink(path)
        return PredictionRecord(item.item_id, self.settings.language, item.reference, raw, raw, item.audio_seconds, time.perf_counter() - started)
