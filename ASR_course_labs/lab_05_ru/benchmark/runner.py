"""Возобновляемое локальное выполнение бенчмарка."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from benchmark.dataset import AudioItem
from benchmark.manifest import manifest_path, save_descriptor, validate_descriptor
from benchmark.schema import PredictionRecord, RunDescriptor


@dataclass(frozen=True)
class RunResult:
    descriptor: RunDescriptor
    predictions: list[PredictionRecord]
    completed_items: int
    total_audio_seconds: float
    total_inference_seconds: float

    @property
    def rtf(self) -> float:
        return self.total_inference_seconds / self.total_audio_seconds if self.total_audio_seconds else 0.0


def _load_predictions(path: Path) -> list[PredictionRecord]:
    if not path.exists():
        return []
    return [PredictionRecord(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run_benchmark(adapter, items: Iterable[AudioItem], dataset_fingerprint: str, output_dir: Path) -> RunResult:
    items = list(items)
    output_dir.mkdir(parents=True, exist_ok=True)
    descriptor = adapter.descriptor(dataset_fingerprint)
    manifest = manifest_path(output_dir)
    if manifest.exists():
        validate_descriptor(manifest, descriptor)
    else:
        save_descriptor(manifest, descriptor)
    predictions_path = output_dir / "predictions.jsonl"
    predictions = _load_predictions(predictions_path)
    finished = {record.item_id for record in predictions}
    if any(item.item_id not in finished for item in items):
        getattr(adapter, "prepare", lambda: None)()
    with predictions_path.open("a", encoding="utf-8") as handle:
        for item in items:
            if item.item_id in finished:
                continue
            record = adapter.transcribe(item)
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
            handle.flush()
            predictions.append(record)
    return RunResult(descriptor, predictions, len(predictions), sum(item.audio_seconds for item in items), sum(record.inference_seconds for record in predictions))
