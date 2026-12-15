"""Проверяемые сравнительные отчёты в Markdown и CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from benchmark.normalize import score
from benchmark.runner import RunResult
from benchmark.schema import PredictionRecord, RunDescriptor

CANONICAL = {"whisper": "large-v3-turbo", "nemotron": "nvidia/nemotron-3.5-asr-streaming-0.6b", "gigaam": "ai-sage/GigaAM-v4"}


def _validate_comparable(language: str, runs: list[RunResult]) -> None:
    selected = [run for run in runs if run.descriptor.language == language]
    fingerprints = {run.descriptor.dataset_fingerprint for run in selected}
    normalizers = {run.descriptor.normalizer_version for run in selected}
    if len(fingerprints) > 1:
        raise ValueError("нельзя сравнивать запуски с разными отпечатками набора данных")
    if len(normalizers) > 1:
        raise ValueError("нельзя сравнивать запуски с разными версиями нормализатора")


def render_summary_table(language: str, runs: list[RunResult]) -> str:
    _validate_comparable(language, runs)
    matched = {run.descriptor.model_name: run for run in runs if run.descriptor.language == language and CANONICAL.get(run.descriptor.model_name) == run.descriptor.model_id}
    missing = [name for name in CANONICAL if name not in matched]
    rows = ["| Модель / ревизия | WER | CER | Аудио, с | Инференс, с | RTF | Устройство / точность | Параметры декодирования | Статус |", "|---|---:|---:|---:|---:|---:|---|---|---|"]
    for name in CANONICAL:
        run = matched.get(name)
        if not run:
            rows.append(f"| {name} | — | — | — | — | — | — | — | отсутствует |")
            continue
        metrics = score([p.reference for p in run.predictions], [p.hypothesis for p in run.predictions], language)
        revision = run.descriptor.model_revision or "default"
        decoding = json.dumps(run.descriptor.decoding, ensure_ascii=False, sort_keys=True).replace("|", "\\|")
        rows.append(f"| {run.descriptor.model_id} / {revision} | {metrics.wer:.4f} | {metrics.cer:.4f} | {run.total_audio_seconds:.2f} | {run.total_inference_seconds:.2f} | {run.rtf:.4f} | {run.descriptor.device} / {run.descriptor.precision} | `{decoding}` | завершён |")
    prefix = "**НЕПОЛНО:** отсутствуют канонические строки: " + ", ".join(missing) + "\n\n" if missing else ""
    extensions = [run for run in runs if run.descriptor.language == language and run.descriptor.model_name == "whisper" and run.descriptor.model_id != CANONICAL["whisper"]]
    if extensions:
        rows.extend(["", "### Дополнительные запуски (не входят в обязательное сравнение)", "", "| Модель / ревизия | WER | CER | Аудио, с | Инференс, с | RTF | Устройство / точность | Параметры декодирования | Статус |", "|---|---:|---:|---:|---:|---:|---|---|---|"])
        for run in extensions:
            metrics = score([item.reference for item in run.predictions], [item.hypothesis for item in run.predictions], language)
            revision = run.descriptor.model_revision or "default"
            decoding = json.dumps(run.descriptor.decoding, ensure_ascii=False, sort_keys=True).replace("|", "\\|")
            rows.append(f"| {run.descriptor.model_id} / {revision} | {metrics.wer:.4f} | {metrics.cer:.4f} | {run.total_audio_seconds:.2f} | {run.total_inference_seconds:.2f} | {run.rtf:.4f} | {run.descriptor.device} / {run.descriptor.precision} | `{decoding}` | дополнение |")
    return prefix + "\n".join(rows) + "\n"


def load_run(run_dir: Path) -> RunResult:
    """Загружает каталог завершённого или возобновляемого запуска без вызова модели."""
    descriptor = RunDescriptor(**json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")))
    predictions_path = run_dir / "predictions.jsonl"
    predictions = [PredictionRecord(**json.loads(line)) for line in predictions_path.read_text(encoding="utf-8").splitlines() if line]
    return RunResult(
        descriptor,
        predictions,
        len(predictions),
        sum(item.audio_seconds for item in predictions),
        sum(item.inference_seconds for item in predictions),
    )


def write_reports(language: str, runs: list[RunResult], output_dir: Path) -> tuple[Path, Path]:
    _validate_comparable(language, runs)
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / f"comparison_{language}.md"
    markdown_path.write_text(render_summary_table(language, runs), encoding="utf-8")
    csv_path = output_dir / f"comparison_{language}.csv"
    matched = {run.descriptor.model_name: run for run in runs if run.descriptor.language == language and CANONICAL.get(run.descriptor.model_name) == run.descriptor.model_id}
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("model", "model_id", "model_revision", "decoding", "wer", "cer", "audio_seconds", "inference_seconds", "rtf", "device", "precision", "status"))
        writer.writeheader()
        for name in CANONICAL:
            run = matched.get(name)
            if run is None:
                writer.writerow({"model": name, "status": "отсутствует"})
                continue
            metrics = score([item.reference for item in run.predictions], [item.hypothesis for item in run.predictions], language)
            writer.writerow({"model": name, "model_id": run.descriptor.model_id, "model_revision": run.descriptor.model_revision or "default", "decoding": json.dumps(run.descriptor.decoding, ensure_ascii=False, sort_keys=True), "wer": f"{metrics.wer:.4f}", "cer": f"{metrics.cer:.4f}", "audio_seconds": f"{run.total_audio_seconds:.2f}", "inference_seconds": f"{run.total_inference_seconds:.2f}", "rtf": f"{run.rtf:.4f}", "device": run.descriptor.device, "precision": run.descriptor.precision, "status": "завершён"})
        for run in runs:
            if run.descriptor.language != language or run.descriptor.model_name != "whisper" or run.descriptor.model_id == CANONICAL["whisper"]:
                continue
            metrics = score([item.reference for item in run.predictions], [item.hypothesis for item in run.predictions], language)
            writer.writerow({"model": run.descriptor.model_name, "model_id": run.descriptor.model_id, "model_revision": run.descriptor.model_revision or "default", "decoding": json.dumps(run.descriptor.decoding, ensure_ascii=False, sort_keys=True), "wer": f"{metrics.wer:.4f}", "cer": f"{metrics.cer:.4f}", "audio_seconds": f"{run.total_audio_seconds:.2f}", "inference_seconds": f"{run.total_inference_seconds:.2f}", "rtf": f"{run.rtf:.4f}", "device": run.descriptor.device, "precision": run.descriptor.precision, "status": "дополнение"})
    return markdown_path, csv_path
