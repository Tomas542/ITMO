"""Play whole games and collect shot statistics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from battleship.agents import Agent
from battleship.game import N_CELLS, BattleshipEnv, Ship


@dataclass(frozen=True)
class GameRecord:
    """One finished game: shot order, hit flags and the hidden fleet."""

    seed: int
    shots: tuple[int, ...]
    hits: tuple[bool, ...]
    ships: tuple[Ship, ...]


@dataclass(frozen=True)
class AgentStats:
    """Shots needed to sink the whole fleet over a set of games."""

    name: str
    mean: float
    median: float
    std: float
    best: int
    worst: int
    shots: tuple[int, ...]


def play_game(agent: Agent, seed: int) -> GameRecord:
    """Play until the fleet is sunk. The fleet depends only on ``seed``."""
    env = BattleshipEnv(seed)
    obs = env.reset(seed)
    shots: list[int] = []
    hits: list[bool] = []
    done = False
    while not done:
        action = agent.select(obs, env.legal_mask())
        previous_hits = int((env.board >= 2).sum())
        obs, _reward, done, _info = env.step(action)
        shots.append(action)
        hits.append(int((env.board >= 2).sum()) > previous_hits)
        if len(shots) > N_CELLS:
            raise RuntimeError("Игра не закончилась за 100 выстрелов")
    return GameRecord(seed=seed, shots=tuple(shots), hits=tuple(hits), ships=tuple(env.ships))


def evaluate(agent: Agent, seeds: Sequence[int]) -> AgentStats:
    """Play one game per seed and summarise the shot counts."""
    counts = [len(play_game(agent, seed).shots) for seed in seeds]
    values = np.asarray(counts, dtype=np.float64)
    return AgentStats(
        name=agent.name,
        mean=float(values.mean()),
        median=float(np.median(values)),
        std=float(values.std()),
        best=int(values.min()),
        worst=int(values.max()),
        shots=tuple(counts),
    )
