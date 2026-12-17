"""Gradio board. Weights are read from a directory and never created here."""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path
from typing import Any, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr  # noqa: E402
import torch  # noqa: E402

from battleship.agents import Agent, GreedyProbabilityAgent, UncertaintyAgent  # noqa: E402
from battleship.board_view import cell_views, format_cell  # noqa: E402
from battleship.dqn import load_agent  # noqa: E402
from battleship.game import N_CELLS, UNKNOWN, BattleshipEnv  # noqa: E402
from battleship.ppo import load_ppo_agent  # noqa: E402

_LOCK = threading.Lock()

_CSS = """
.cell { min-width: 36px !important; height: 36px; padding: 0 !important; font-weight: 700; }
.cell-unknown { background: #f7f7f7 !important; color: #222 !important; }
.cell-miss { background: #9e9e9e !important; color: #fff !important; }
.cell-hit { background: #ef6c00 !important; color: #fff !important; }
.cell-sunk { background: #c62828 !important; color: #fff !important; }
.cell-ship { box-shadow: inset 0 0 0 3px #1565c0 !important; }
"""

AGENT_NAMES = ("DQN", "DDQN", "PPO", "неопределённость", "max p")


class Session(TypedDict):
    """One hidden fleet and the shot the selected agent would play next."""

    env: BattleshipEnv
    suggestion: int | None
    last_reward: float | None
    last_cell: int | None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse demo arguments. ``--weights`` points at the read-only checkpoint directory."""
    parser = argparse.ArgumentParser(description="Игра в морской бой с обученными агентами")
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args(argv)


def load_shooters(weights: Path, device: torch.device) -> dict[str, Agent]:
    """Load the three checkpoints. A missing file raises ``FileNotFoundError``."""
    required = {"DQN": weights / "dqn.pt", "DDQN": weights / "model.pt", "PPO": weights / "ppo.pt"}
    missing = [path.name for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Нет файлов весов: {', '.join(missing)}")
    return {
        "DQN": load_agent(required["DQN"], device),
        "DDQN": load_agent(required["DDQN"], device),
        "PPO": load_ppo_agent(required["PPO"], device),
        "неопределённость": UncertaintyAgent(0),
        "max p": GreedyProbabilityAgent(0),
    }


def build_demo(shooters: dict[str, Agent]) -> gr.Blocks:
    """10 by 10 board, agent step, autoplay and human clicks."""

    def start(seed: float | None, agent_name: str, reveal: bool) -> tuple[Any, ...]:
        session = _new_session(shooters, _require_int(seed, "seed"), agent_name)
        return _render(session, reveal)

    def refresh_agent(session: Session | None, agent_name: str, reveal: bool, seed: float | None) -> tuple[Any, ...]:
        if session is None:
            session = _new_session(shooters, _require_int(seed, "seed"), agent_name)
        else:
            session["suggestion"] = _recommend(shooters[agent_name], session["env"])
        return _render(session, reveal)

    def refresh_reveal(session: Session | None, agent_name: str, reveal: bool, seed: float | None) -> tuple[Any, ...]:
        if session is None:
            session = _new_session(shooters, _require_int(seed, "seed"), agent_name)
        return _render(session, reveal)

    def agent_shot(session: Session | None, agent_name: str, reveal: bool, seed: float | None) -> tuple[Any, ...]:
        if session is None:
            session = _new_session(shooters, _require_int(seed, "seed"), agent_name)
        _play(session, shooters[agent_name], repeats=1)
        return _render(session, reveal)

    def play_out(session: Session | None, agent_name: str, reveal: bool, seed: float | None) -> tuple[Any, ...]:
        if session is None:
            session = _new_session(shooters, _require_int(seed, "seed"), agent_name)
        _play(session, shooters[agent_name], repeats=N_CELLS)
        return _render(session, reveal)

    def human_shot(
        session: Session | None,
        agent_name: str,
        reveal: bool,
        seed: float | None,
        cell: int,
    ) -> tuple[Any, ...]:
        if session is None:
            session = _new_session(shooters, _require_int(seed, "seed"), agent_name)
        _shoot(session, cell, shooters[agent_name])
        return _render(session, reveal)

    with gr.Blocks(title="Морской бой", css=_CSS) as demo:
        gr.Markdown(
            """# Морской бой

Стреляет выбранный агент или вы сами. DQN, DDQN и PPO читают поле свёрточной сетью.
«Неопределённость» и «max p» оценивают вероятность корабля по Монте-Карло и сеть не используют.
Синяя рамка при «Показать флот» — ещё не обстрелянная клетка корабля.
"""
        )
        state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=3):
                buttons: list[gr.Button] = []
                for _row in range(10):
                    with gr.Row():
                        for _col in range(10):
                            buttons.append(gr.Button(" ", elem_classes=["cell", "cell-unknown"], min_width=36))
            with gr.Column(scale=2):
                agent = gr.Dropdown(choices=list(AGENT_NAMES), value="DDQN", label="Кто стреляет")
                seed = gr.Number(value=42, label="Seed флота", precision=0)
                reveal = gr.Checkbox(label="Показать флот", value=False)
                new_game = gr.Button("Новая игра")
                step = gr.Button("Ход агента")
                finish = gr.Button("Доиграть")
                status = gr.Textbox(label="Статус", lines=4)
        outputs: list[Any] = [state, status, *buttons]
        controls = [state, agent, reveal, seed]
        new_game.click(start, inputs=[seed, agent, reveal], outputs=outputs)
        step.click(agent_shot, inputs=controls, outputs=outputs)
        finish.click(play_out, inputs=controls, outputs=outputs)
        agent.change(refresh_agent, inputs=controls, outputs=outputs)
        reveal.change(refresh_reveal, inputs=controls, outputs=outputs)
        for index, button in enumerate(buttons):
            button.click(human_shot, inputs=[*controls, gr.State(index)], outputs=outputs)
        demo.load(start, inputs=[seed, agent, reveal], outputs=outputs)
    return demo


def _new_session(shooters: dict[str, Agent], seed: int, agent_name: str) -> Session:
    env = BattleshipEnv(seed)
    env.reset(seed)
    return {
        "env": env,
        "suggestion": _recommend(shooters[agent_name], env),
        "last_reward": None,
        "last_cell": None,
    }


def _recommend(agent: Agent, env: BattleshipEnv) -> int | None:
    if env.done:
        return None
    with _LOCK:
        return agent.select(env.observation(), env.legal_mask())


def _shoot(session: Session, cell: int, agent: Agent) -> None:
    env = session["env"]
    row, col = divmod(cell, 10)
    if env.done or int(env.board[row, col]) != UNKNOWN:
        return
    _obs, reward, _done, _info = env.step(cell)
    session["last_reward"] = float(reward)
    session["last_cell"] = cell
    session["suggestion"] = _recommend(agent, env)


def _play(session: Session, agent: Agent, repeats: int) -> None:
    for _ in range(repeats):
        if session["env"].done:
            return
        cell = session["suggestion"]
        if cell is None:
            cell = _recommend(agent, session["env"])
        if cell is None:
            return
        _shoot(session, cell, agent)


def _render(session: Session, reveal: bool) -> tuple[Any, ...]:
    env = session["env"]
    status = _status(session)
    updates = []
    for label, css, interactive in cell_views(env.board, env.ships, reveal, env.done):
        updates.append(gr.update(value=label, interactive=interactive, elem_classes=css.split()))
    return (session, status, *updates)


def _status(session: Session) -> str:
    env = session["env"]
    if session["last_cell"] is None or session["last_reward"] is None:
        last = "ходов ещё не было"
    else:
        last = f"последний ход {format_cell(session['last_cell'])}, награда {session['last_reward']:+.2f}"
    if session["suggestion"] is None:
        advice = "партия окончена"
    else:
        advice = f"агент выбрал бы {format_cell(session['suggestion'])}"
    return f"Выстрелов: {env.shots}. {last}. {advice}."


def _require_int(value: float | None, name: str) -> int:
    if value is None:
        raise gr.Error(f"Нужно число: {name}.")
    return int(value)


def main(argv: list[str] | None = None) -> None:
    """Load weights and start the server. A missing checkpoint exits without creating files."""
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        shooters = load_shooters(Path(args.weights), device)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc
    demo = build_demo(shooters)
    demo.launch(server_name=str(args.host), server_port=int(args.port))


if __name__ == "__main__":
    main()
