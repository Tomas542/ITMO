from __future__ import annotations

import time

from benchmark.dataset import AudioItem
from benchmark.schema import PredictionRecord
from .base import ASRAdapter


class NemotronAdapter(ASRAdapter):
    model_name = "nemotron"
    model_id = "nvidia/nemotron-3.5-asr-streaming-0.6b"

    def decode_settings(self):
        return {"target_lang": {"en": "en-US", "ru": "ru-RU"}[self.settings.language], "mode": "offline", **self.settings.decoding}

    def prepare(self) -> None:
        if hasattr(self, "_model"):
            return
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("Установите transformers и зафиксированную среду выполнения NeMo для запуска Nemotron.") from exc
        self._torch = torch
        self._device = torch.device(self.settings.device)
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModel.from_pretrained(self.model_id).to(self._device).eval()

    def transcribe(self, item: AudioItem) -> PredictionRecord:
        self.prepare()
        started = time.perf_counter()
        inputs = self._processor(item.audio, sampling_rate=item.sample_rate, language=self.decode_settings()["target_lang"], return_tensors="pt").to(self._device)
        generation_kwargs = self.settings.decoding
        with self._torch.inference_mode():
            output = self._model.generate(**inputs, **generation_kwargs)
        text = self._processor.batch_decode(output.sequences, skip_special_tokens=True)[0]
        return PredictionRecord(item.item_id, self.settings.language, item.reference, text, text, item.audio_seconds, time.perf_counter() - started)
