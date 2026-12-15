# Лабораторная работа 05 — сравнение многоязычных ASR с открытым исходным кодом

## Среды выполнения

GigaAM 0.1 требует PyTorch 2.5.1 и Transformers 4.x, а Nemotron 3.5 — Transformers 5.13 или новее. Эти зависимости несовместимы, поэтому Nemotron нужно запускать в отдельной среде. Whisper отлично запускается в окружении, подготавливаемом для GigaAM:

```bash
python3.12 -m venv .venv-nemotron
source .venv-nemotron/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_nemotron.txt
python scripts/run_lab_05.py run --model nemotron --language ru --device cpu --precision float32 --output-dir outputs/nemotron_ru --allow-download --acknowledge-model-terms
```

```bash
python3.12 -m venv .venv-giga-whisper
source ..venv-giga-whisper/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_giga_and_whisper.txt
```

```bash
python3 scripts/run_lab_05.py preflight --language ru
python3 scripts/run_lab_05.py run --model whisper --language ru --output-dir outputs/whisper_ru --allow-download --acknowledge-model-terms
python3 scripts/run_lab_05.py run --model gigaam --language ru --output-dir outputs/whisper_ru --allow-download --acknowledge-model-terms
python3 scripts/run_lab_05.py report --language ru --run-dir outputs/whisper_ru --run-dir outputs/nemotron_ru --run-dir outputs/gigaam_ru --output-dir outputs/tables
```

Запустите каждую пару «модель—язык», затем используйте `report`, чтобы собрать из манифестов и JSONL обязательные таблицы в Markdown и CSV. Не добавляйте в Git `outputs/`, каталоги кэша, наборы данных и веса моделей.
