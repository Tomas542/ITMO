#!/usr/bin/env python3
"""Запускает бенчмарк лабораторной работы 05 без неявного скачивания моделей и набора данных."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.adapters import AdapterSettings, build_adapter
from benchmark.dataset import AudioItem, FLEURS_CONFIGS, decode_audio, load_fleurs_test
from benchmark.report import load_run, write_reports
from benchmark.runner import run_benchmark


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description=__doc__)
    subcommands = command.add_subparsers(dest="command", required=True)
    preflight = subcommands.add_parser("preflight", help="показать зафиксированные настройки моделей и набора данных без скачивания")
    preflight.add_argument("--language", choices=("en", "ru"), required=True)
    run = subcommands.add_parser("run", help="явно скачать компоненты и запустить бенчмарк для одной пары «модель—язык»")
    run.add_argument("--model", choices=("whisper", "nemotron", "gigaam"), required=True)
    run.add_argument("--language", choices=("en", "ru"), required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--allow-download", action="store_true")
    run.add_argument("--acknowledge-model-terms", action="store_true")
    run.add_argument("--device", default="cuda")
    run.add_argument("--precision", default="float16")
    report = subcommands.add_parser("report", help="собрать завершённые запуски моделей в канонические сравнительные таблицы")
    report.add_argument("--language", choices=("en", "ru"), required=True)
    report.add_argument("--run-dir", type=Path, action="append", required=True, help="каталог с manifest.json и predictions.jsonl; повторите параметр для каждой модели")
    report.add_argument("--output-dir", type=Path, required=True)
    return command


def main() -> int:
    args = parser().parse_args()
    if args.command == "preflight":
        print(f"FLEURS: google/fleurs / {FLEURS_CONFIGS[args.language]} / test")
        for name in ("whisper", "nemotron", "gigaam"):
            adapter = build_adapter(name, AdapterSettings(language=args.language))
            print(f"{name}: {adapter.descriptor().model_id} revision={adapter.descriptor().model_revision or 'default'}")
        return 0
    if args.command == "report":
        paths = write_reports(args.language, [load_run(path) for path in args.run_dir], args.output_dir)
        print("\n".join(str(path) for path in paths))
        return 0
    if not (args.allow_download and args.acknowledge_model_terms):
        raise SystemExit("Для реального запуска требуются оба флага: --allow-download и --acknowledge-model-terms.")
    adapter = build_adapter(args.model, AdapterSettings(args.language, args.device, args.precision))
    adapter.preflight()
    dataset = load_fleurs_test(args.language)
    items = []
    for index, row in enumerate(dataset):
        audio, sample_rate = decode_audio(row["audio"])
        item_id = str(row.get("id", row.get("path", index)))
        duration = len(audio) / sample_rate
        items.append(AudioItem(item_id, row["transcription"], audio, duration, sample_rate))
    result = run_benchmark(adapter, items, getattr(dataset, "_fingerprint", "unknown"), args.output_dir)
    for path in write_reports(args.language, [result], args.output_dir):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
