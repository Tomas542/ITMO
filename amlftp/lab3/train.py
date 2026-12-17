"""Train a shooter and compare DQN, DDQN, PPO and the probabilistic baselines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch  # noqa: E402

from battleship.agents import Agent, GreedyProbabilityAgent, RandomAgent, UncertaintyAgent  # noqa: E402
from battleship.dqn import DQNConfig, load_agent, save_checkpoint, train_dqn  # noqa: E402
from battleship.play import AgentStats, evaluate, play_game  # noqa: E402
from battleship.ppo import PPOConfig, load_ppo_agent, save_ppo, train_ppo  # noqa: E402
from battleship.report import plot_distribution, plot_game, plot_shots_curve, write_comparison_report  # noqa: E402
from battleship.seed import set_seed  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command line options. ``--algo eval`` only compares checkpoints that already exist."""
    parser = argparse.ArgumentParser(description="DQN, DDQN и PPO для морского боя")
    parser.add_argument("--algo", choices=("dqn", "ddqn", "ppo", "eval"), default="eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--eval-games", type=int, default=200, help="игр в финальном сравнении")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Fix the seed, train the requested algorithm, or compare the saved shooters."""
    args = parse_args(argv)
    set_seed(args.seed)
    print(f"Seed зафиксирован: {args.seed}", flush=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA недоступна", file=sys.stderr)
        raise SystemExit(1)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Устройство: {device_name}", flush=True)
    if args.algo == "eval":
        report = compare(args, device, device_name)
        print(f"Отчёт: {report}", flush=True)
        return
    if args.algo == "ppo":
        result = train_ppo(PPOConfig(seed=args.seed, episodes=args.episodes), device, log=_log)
        save_ppo(args.weights_dir / "ppo.pt", result)
        print(f"Веса: {args.weights_dir / 'ppo.pt'}", flush=True)
        return
    config = DQNConfig(seed=args.seed, episodes=args.episodes, double=args.algo == "ddqn")
    result_q = train_dqn(config, device, log=_log)
    filename = "model.pt" if config.double else "dqn.pt"
    save_checkpoint(args.weights_dir / filename, result_q)
    print(f"Веса: {args.weights_dir / filename}", flush=True)


def compare(args: argparse.Namespace, device: torch.device, device_name: str) -> Path:
    """Play the same fleets with every shooter and write ``report.md``."""
    weights = Path(args.weights_dir)
    required = (weights / "dqn.pt", weights / "model.pt", weights / "ppo.pt")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        print("Нет файлов весов: " + ", ".join(missing), file=sys.stderr)
        raise SystemExit(1)
    agents: list[Agent] = [
        load_agent(weights / "dqn.pt", device),
        load_agent(weights / "model.pt", device),
        load_ppo_agent(weights / "ppo.pt", device),
        UncertaintyAgent(args.seed),
        GreedyProbabilityAgent(args.seed),
        RandomAgent(args.seed),
    ]
    seeds = list(range(20_000, 20_000 + args.eval_games))
    stats: list[AgentStats] = []
    for agent in agents:
        print(f"Оценка: {agent.name}", flush=True)
        item = evaluate(agent, seeds)
        print(f"  среднее {item.mean:.2f}, медиана {item.median:.1f}", flush=True)
        stats.append(item)

    figures = Path(args.reports_dir) / "figures"
    curves = _curves(weights, figures)
    plot_distribution(stats, figures / "distribution.png")
    games: dict[str, str] = {}
    for index, agent in enumerate(agents[:4]):
        record = play_game(agent, seeds[0])
        name = f"game_{index}.png"
        plot_game(record, agent.name, figures / name)
        games[agent.name] = f"figures/{name}"
    notes = _notes(weights)
    return write_comparison_report(
        Path(args.reports_dir) / "report.md",
        stats,
        device_name,
        args.eval_games,
        args.seed,
        curves,
        games,
        notes,
    )


def _curves(weights: Path, figures: Path) -> list[tuple[str, str]]:
    curves: list[tuple[str, str]] = []
    dqn_curve = _saved_curve(weights / "dqn.pt")
    if dqn_curve is not None:
        episodes, eval_mean, train_mean = dqn_curve
        plot_shots_curve(
            episodes,
            eval_mean,
            train_mean,
            figures / "learning_curve_dqn.png",
            "DQN, оценка без исследования",
            "DQN, обучающие эпизоды (с ε)",
        )
        curves.append(("DQN", "figures/learning_curve_dqn.png"))
    if (figures / "learning_curve.png").is_file():
        curves.append(("DDQN, кривая сохранённого прогона", "figures/learning_curve.png"))
    ppo_curve = _saved_curve(weights / "ppo.pt")
    if ppo_curve is not None:
        episodes, eval_mean, train_mean = ppo_curve
        plot_shots_curve(
            episodes,
            eval_mean,
            train_mean,
            figures / "learning_curve_ppo.png",
            "PPO, жадная оценка",
            "PPO, обучающие эпизоды",
        )
        curves.append(("PPO", "figures/learning_curve_ppo.png"))
    return curves


def _notes(weights: Path) -> list[str]:
    notes: list[str] = []
    files = ((weights / "dqn.pt", "DQN"), (weights / "model.pt", "DDQN"), (weights / "ppo.pt", "PPO"))
    for path, label in files:
        payload = _read(path)
        best = payload.get("best_mean_shots")
        episode = payload.get("best_episode")
        if best is None or episode is None:
            continue
        notes.append(f"Лучший чекпоинт {label}: эпизод {int(episode)}, оценка во время обучения {float(best):.2f}")
    return notes


def _saved_curve(path: Path) -> tuple[list[int], list[float], list[float]] | None:
    payload = _read(path)
    episodes = payload.get("episodes")
    eval_mean = payload.get("eval_mean_shots")
    train_mean = payload.get("train_mean_shots")
    if not isinstance(episodes, list) or not isinstance(eval_mean, list) or not isinstance(train_mean, list):
        return None
    if not episodes:
        return None
    return (
        [int(item) for item in episodes],
        [float(item) for item in eval_mean],
        [float(item) for item in train_mean],
    )


def _read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], torch.load(path, map_location="cpu", weights_only=False))


def _log(text: str) -> None:
    print(text, flush=True)


if __name__ == "__main__":
    main()
