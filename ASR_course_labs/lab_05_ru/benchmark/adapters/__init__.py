"""Ленивая загрузка адаптеров для трёх обязательных семейств ASR-моделей."""

from .base import AdapterSettings, ASRAdapter, build_adapter

__all__ = ["AdapterSettings", "ASRAdapter", "build_adapter"]
