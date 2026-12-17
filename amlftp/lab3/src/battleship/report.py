"""Markdown report and figures for the comparison of shooters."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402

from battleship.dqn import DQNConfig, TrainResult  # noqa: E402
from battleship.game import BOARD_SIZE  # noqa: E402
from battleship.play import AgentStats, GameRecord  # noqa: E402


def plot_learning_curve(result: TrainResult, path: Path) -> Path:
    """Mean shots to win of one Q-network run. The label follows ``config.double``."""
    name = "DDQN" if result.config.double else "DQN"
    return plot_shots_curve(
        result.episodes,
        result.eval_mean_shots,
        result.train_mean_shots,
        path,
        f"{name}, оценка без исследования",
        f"{name}, обучающие эпизоды (с ε)",
    )


def plot_shots_curve(
    episodes: Sequence[int],
    eval_mean: Sequence[float],
    train_mean: Sequence[float],
    path: Path,
    eval_label: str,
    train_label: str,
) -> Path:
    """One learning curve: greedy evaluation and the on-policy training episodes."""
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(list(episodes), list(eval_mean), marker="o", label=eval_label)
    axis.plot(list(episodes), list(train_mean), linestyle="--", label=train_label)
    axis.set_xlabel("Эпизодов обучения")
    axis.set_ylabel("Выстрелов до победы")
    axis.set_title("Кривая обучения")
    axis.legend()
    return _save(figure, path)


def plot_distribution(stats: Sequence[AgentStats], path: Path) -> Path:
    """Histograms of shots to win for every shooter."""
    figure, axis = plt.subplots(figsize=(8, 4))
    low = min(min(item.shots) for item in stats)
    high = max(max(item.shots) for item in stats)
    bins = [float(edge) - 0.5 for edge in range(low, high + 2)]
    for item in stats:
        axis.hist(item.shots, bins=bins, alpha=0.5, label=f"{item.name} ({item.mean:.1f})")
    axis.set_xlabel("Выстрелов до победы")
    axis.set_ylabel("Игр")
    axis.set_title("Распределение числа выстрелов")
    axis.legend()
    return _save(figure, path)


def plot_game(record: GameRecord, title: str, path: Path) -> Path:
    """Shot order on the board: green is a hit, grey is a miss, the outline is the hidden fleet."""
    figure, axis = plt.subplots(figsize=(5.5, 5.5))
    axis.set_xlim(0, BOARD_SIZE)
    axis.set_ylim(BOARD_SIZE, 0)
    axis.set_aspect("equal")
    axis.set_xticks(range(BOARD_SIZE + 1))
    axis.set_yticks(range(BOARD_SIZE + 1))
    axis.grid(True)
    axis.tick_params(labelbottom=False, labelleft=False)
    for ship in record.ships:
        for row, col in ship:
            axis.add_patch(plt.Rectangle((col, row), 1, 1, fill=False, edgecolor="tab:red", linewidth=2))
    for order, (cell, hit) in enumerate(zip(record.shots, record.hits, strict=True), start=1):
        row, col = divmod(cell, BOARD_SIZE)
        axis.add_patch(plt.Rectangle((col, row), 1, 1, color="tab:green" if hit else "lightgrey", alpha=0.8))
        axis.text(col + 0.5, row + 0.5, str(order), ha="center", va="center", fontsize=7)
    axis.set_title(f"{title}: {len(record.shots)} выстрелов")
    return _save(figure, path)


def write_report(
    path: Path,
    config: DQNConfig,
    result: TrainResult,
    stats: Sequence[AgentStats],
    games: dict[str, str],
    device_name: str,
    n_eval: int,
) -> Path:
    """Write ``report.md`` next to its ``figures`` directory."""
    lines = [
        "# Отчёт: морской бой и обучение с подкреплением",
        "",
        "## Воспроизведение",
        "",
        f"- Seed зафиксирован до расстановки кораблей и инициализации сети: `{config.seed}`",
        f"- Устройство: {device_name}",
        f"- Эпизодов обучения: {config.episodes}, параллельных игр: {config.n_envs}",
        f"- Лучший чекпоинт по оценке без исследования: эпизод {result.best_episode}, "
        f"{result.best_mean_shots:.2f} выстрелов",
        f"- Финальное сравнение: {n_eval} одинаковых игр (seed от 20000), флот зависит только от seed игры",
        "",
        "## Игра",
        "",
        "Поле 10×10, флот: 1×4, 2×3, 3×2, 4×1. Корабли не пересекаются и не касаются даже углами. "
        "Агент видит четыре канала: неизвестно, промах, ранение, потоплен, и выбирает клетку среди закрытых. "
        "Награда: попадание +1, промах −0,05, победа +5. Качество измеряется числом выстрелов до победы. "
        "Меньше — лучше.",
        "",
        "## Агенты",
        "",
        "- **DQN и DDQN**: одна и та же полносвёрточная Q-сеть читает четыре канала 10×10 "
        "(6 свёрток 3×3, голова 1×1, 100 Q-значений). "
        "DQN: target-сеть и выбирает, и оценивает следующее действие. "
        "DDQN: онлайн-сеть выбирает действие, target-сеть его оценивает.",
        "- **Выбор по неопределённости**: Монте-Карло оценка вероятности корабля в каждой закрытой клетке "
        "по расстановкам, согласованным с промахами, ранениями и потопленными кораблями (64 выборки). "
        "Выстрел сэмплируется пропорционально дисперсии `p(1-p)`.",
        "- **Монте-Карло, max p**: справочная стратегия на той же оценке, всегда берёт клетку с наибольшей `p`.",
        "- **Случайный выстрел**: равномерно среди закрытых клеток, нижняя граница.",
        "",
        "Оценка posterior приближённая: при открытых ранениях выборка с вероятностью 0,8 предпочитает "
        "расстановки, покрывающие ранение, а несогласованные выборки отбрасываются.",
        "",
        "## Результаты",
        "",
        "| Агент | Среднее | Медиана | Std | Лучшая игра | Худшая игра |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in stats:
        lines.append(
            f"| {item.name} | {item.mean:.2f} | {item.median:.1f} | {item.std:.2f} | {item.best} | {item.worst} |"
        )
    lines.extend(
        [
            "",
            "![Кривая обучения](figures/learning_curve.png)",
            "",
            "![Распределение](figures/distribution.png)",
            "",
            "## Пример игры (одинаковый флот)",
            "",
            "Красный контур — скрытый флот, цифры — порядок выстрелов, зелёное — попадание.",
            "",
        ]
    )
    for name, figure in games.items():
        lines.extend([f"### {name}", "", f"![{name}]({figure})", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_comparison_report(
    path: Path,
    stats: Sequence[AgentStats],
    device_name: str,
    n_eval: int,
    seed: int,
    curves: Sequence[tuple[str, str]],
    games: dict[str, str],
    notes: Sequence[str],
) -> Path:
    """Write the joint comparison of DQN, DDQN, PPO and the probabilistic shooters."""
    lines = [
        "# Отчёт: морской бой и обучение с подкреплением",
        "",
        "## Воспроизведение",
        "",
        f"- Seed зафиксирован до расстановки кораблей и инициализации сети: `{seed}`",
        f"- Устройство: {device_name}",
        f"- Финальное сравнение: {n_eval} одинаковых игр (seed от 20000), флот зависит только от seed игры",
    ]
    lines.extend(f"- {note}" for note in notes)
    lines.extend(
        [
            "",
            "## Игра",
            "",
            "Поле 10×10, флот: 1×4, 2×3, 3×2, 4×1. Корабли не пересекаются и не касаются даже углами. "
            "Агент видит четыре канала: неизвестно, промах, ранение, потоплен, и выбирает клетку среди закрытых. "
            "Награда: попадание +1, промах −0,05, победа +5. Качество измеряется числом выстрелов до победы. "
            "Меньше — лучше.",
            "",
            "DQN, DDQN и PPO читают это поле свёрточной сетью: шесть свёрток 3×3 с padding сохраняют сетку 10×10, "
            "голова 1×1 даёт по одному числу на клетку. Уже открытые клетки маскируются значением −∞. "
            "Вероятностные стратегии сеть не используют.",
            "",
            "## Агенты",
            "",
            "- **DQN**: та же Q-сеть, replay, target-сеть и ε-greedy. "
            "Следующую клетку выбирает и оценивает target-сеть.",
            "- **DDQN**: та же Q-сеть. Следующую клетку выбирает онлайн-сеть, оценивает target-сеть. "
            "Это уже обученный прогон, его кривая не пересчитывалась.",
            "- **PPO**: тот же свёрточный ствол, отдельные головы политики и ценности. "
            "Обучение on-policy, клип 0,2, GAE, бонус энтропии. Жадная игра — argmax логитов.",
            "- **Выбор по неопределённости**: Монте-Карло оценка вероятности корабля в каждой закрытой клетке "
            "по расстановкам, согласованным с промахами, ранениями и потопленными кораблями (64 выборки). "
            "Выстрел сэмплируется пропорционально дисперсии `p(1-p)`.",
            "- **Монте-Карло, max p**: справочная стратегия на той же оценке, всегда берёт клетку с наибольшей `p`.",
            "- **Случайный выстрел**: равномерно среди закрытых клеток, нижняя граница.",
            "",
            "Оценка posterior приближённая: при открытых ранениях выборка с вероятностью 0,8 предпочитает "
            "расстановки, покрывающие ранение, а несогласованные выборки отбрасываются.",
            "",
            "## Результаты",
            "",
            "| Агент | Среднее | Медиана | Std | Лучшая игра | Худшая игра |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in stats:
        lines.append(
            f"| {item.name} | {item.mean:.2f} | {item.median:.1f} | {item.std:.2f} | {item.best} | {item.worst} |"
        )
    lines.append("")
    for caption, figure in curves:
        lines.extend([caption, "", f"![{caption}]({figure})", ""])
    lines.extend(
        [
            "![Распределение](figures/distribution.png)",
            "",
            "## Пример игры (одинаковый флот)",
            "",
            "Красный контур — скрытый флот, цифры — порядок выстрелов, зелёное — попадание.",
            "",
        ]
    )
    for name, figure in games.items():
        lines.extend([f"### {name}", "", f"![{name}]({figure})", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(figure)
    return path
