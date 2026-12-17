"""Rules of the environment."""

from __future__ import annotations

import numpy as np
import pytest

from battleship.game import (
    BOARD_SIZE,
    FLEET,
    HIT,
    MISS,
    REWARD_MISS,
    SUNK,
    BattleshipEnv,
    place_fleet,
)


def test_fleet_is_valid_and_never_touches() -> None:
    for seed in range(30):
        ships = place_fleet(np.random.default_rng(seed))
        assert sorted(len(ship) for ship in ships) == sorted(FLEET)
        cells = [cell for ship in ships for cell in ship]
        assert len(cells) == len(set(cells)) == sum(FLEET)
        for index, ship in enumerate(ships):
            for other in ships[index + 1 :]:
                for r1, c1 in ship:
                    for r2, c2 in other:
                        assert max(abs(r1 - r2), abs(c1 - c2)) > 1
        assert all(0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE for r, c in cells)


def test_same_seed_gives_same_fleet() -> None:
    first = BattleshipEnv(7)
    second = BattleshipEnv(7)
    assert first.ships == second.ships


def test_miss_and_hit() -> None:
    env = BattleshipEnv(0)
    ship_cells = {cell for ship in env.ships for cell in ship}
    empty = next((r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE) if (r, c) not in ship_cells)
    _obs, reward, done, _info = env.step(empty[0] * BOARD_SIZE + empty[1])
    assert reward == pytest.approx(REWARD_MISS)
    assert not done
    assert env.board[empty] == MISS
    row, col = next(iter(ship_cells))
    _obs, reward, _done, _info = env.step(row * BOARD_SIZE + col)
    assert reward > 0
    assert env.board[row, col] in (HIT, SUNK)


def test_repeated_shot_is_rejected() -> None:
    env = BattleshipEnv(1)
    env.step(0)
    with pytest.raises(ValueError, match="уже стреляли"):
        env.step(0)
    assert not env.legal_mask()[0]


def test_ship_is_marked_sunk_only_when_complete() -> None:
    env = BattleshipEnv(2)
    ship = next(s for s in env.ships if len(s) == 2)
    env.step(ship[0][0] * BOARD_SIZE + ship[0][1])
    assert env.board[ship[0]] == HIT
    _obs, _reward, _done, info = env.step(ship[1][0] * BOARD_SIZE + ship[1][1])
    assert info["sunk"]
    assert all(env.board[cell] == SUNK for cell in ship)


def test_episode_ends_after_the_last_ship() -> None:
    env = BattleshipEnv(3)
    cells = sorted(cell for ship in env.ships for cell in ship)
    done = False
    for index, (row, col) in enumerate(cells):
        _obs, reward, done, _info = env.step(row * BOARD_SIZE + col)
        assert done == (index == len(cells) - 1)
    assert done
    assert reward > 4
    with pytest.raises(ValueError, match="закончен"):
        env.step(0)


def test_observation_has_one_active_channel_per_cell() -> None:
    env = BattleshipEnv(4)
    env.step(5)
    obs = env.observation()
    assert obs.shape == (4, BOARD_SIZE, BOARD_SIZE)
    assert np.all(obs.sum(axis=0) == 1)
