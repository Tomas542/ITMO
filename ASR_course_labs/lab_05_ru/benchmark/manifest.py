"""JSON-манифесты, предотвращающие несовместимое продолжение бенчмарка."""

from __future__ import annotations

import json
from pathlib import Path

from benchmark.schema import RunDescriptor


def manifest_path(output_dir: Path) -> Path:
    return output_dir / "manifest.json"


def save_descriptor(path: Path, descriptor: RunDescriptor) -> None:
    path.write_text(json.dumps(descriptor.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def validate_descriptor(path: Path, descriptor: RunDescriptor) -> None:
    recorded = json.loads(path.read_text(encoding="utf-8"))
    if recorded != descriptor.to_dict():
        raise ValueError("конфигурация продолжения отличается от существующего манифеста")
