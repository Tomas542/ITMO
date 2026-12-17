"""Baselines choose only closed cells and respect the evidence on the board."""

from __future__ import annotations

import numpy as np

from battleship.agents import (
    FleetSampler,
    GreedyProbabilityAgent,
    RandomAgent,
    UncertaintyAgent,
    board_from_obs,
)
from battleship.game import BOARD_SIZE, FLEET, HIT, MISS, SUNK, BattleshipEnv
from battleship.play import evaluate, play_game


def test_agents_fire_only_at_closed_cells() -> None:
    for agent in (RandomAgent(0), UncertaintyAgent(0, n_samples=16), GreedyProbabilityAgent(0, n_samples=16)):
        env = BattleshipEnv(5)
        obs = env.observation()
        for _ in range(25):
            legal = env.legal_mask()
            action = agent.select(obs, legal)
            assert legal[action]
            obs, _reward, done, _info = env.step(action)
            if done:
                break


def test_sampled_fleets_respect_misses_hits_and_sunk_ships() -> None:
    env = BattleshipEnv(6)
    ship = next(s for s in env.ships if len(s) == 2)
    env.step(ship[0][0] * BOARD_SIZE + ship[0][1])
    env.step(ship[1][0] * BOARD_SIZE + ship[1][1])
    other = next(s for s in env.ships if len(s) == 3)
    env.step(other[0][0] * BOARD_SIZE + other[0][1])
    empty = [
        r * BOARD_SIZE + c
        for r in range(BOARD_SIZE)
        for c in range(BOARD_SIZE)
        if all((r, c) not in s for s in env.ships)
    ][:5]
    for cell in empty:
        env.step(cell)
    board = board_from_obs(env.observation())
    sampler = FleetSampler()
    rng = np.random.default_rng(0)
    accepted = 0
    for _ in range(40):
        fleet = sampler.sample(board, rng)
        if fleet is None:
            continue
        accepted += 1
        grid = fleet.reshape(BOARD_SIZE, BOARD_SIZE)
        assert int(grid.sum()) == sum(FLEET)
        assert not grid[board == MISS].any()
        assert grid[board == HIT].all()
        assert grid[board == SUNK].all()
    assert accepted > 0


def test_uncertainty_agent_is_deterministic_with_seed() -> None:
    first = play_game(UncertaintyAgent(3, n_samples=16), 1)
    second = play_game(UncertaintyAgent(3, n_samples=16), 1)
    assert first.shots == second.shots


def test_posterior_agents_beat_random_on_average() -> None:
    seeds = list(range(100, 106))
    random_stats = evaluate(RandomAgent(0), seeds)
    greedy_stats = evaluate(GreedyProbabilityAgent(0, n_samples=24), seeds)
    assert greedy_stats.mean < random_stats.mean
