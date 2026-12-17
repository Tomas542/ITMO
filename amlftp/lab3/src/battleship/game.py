"""Battleship rules: fleet placement, shots and the shooter's observation."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

BOARD_SIZE = 10
N_CELLS = BOARD_SIZE * BOARD_SIZE
FLEET: tuple[int, ...] = (4, 3, 3, 2, 2, 2, 1, 1, 1, 1)

# Cell states seen by the shooter.
UNKNOWN = 0
MISS = 1
HIT = 2
SUNK = 3

REWARD_HIT = 1.0
REWARD_MISS = -0.05
REWARD_WIN = 5.0

BoolGrid = npt.NDArray[np.bool_]
IntGrid = npt.NDArray[np.int8]
Ship = tuple[tuple[int, int], ...]


def place_fleet(rng: np.random.Generator, fleet: tuple[int, ...] = FLEET) -> list[Ship]:
    """Place ships at random. Ships never overlap and never touch, even diagonally."""
    while True:
        ships = _try_place(rng, fleet)
        if ships is not None:
            return ships


def _try_place(rng: np.random.Generator, fleet: tuple[int, ...]) -> list[Ship] | None:
    blocked = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.bool_)
    ships: list[Ship] = []
    for length in sorted(fleet, reverse=True):
        candidates = _candidates(blocked, length)
        if not candidates:
            return None
        ship = candidates[int(rng.integers(len(candidates)))]
        ships.append(ship)
        for row, col in ship:
            blocked[max(row - 1, 0) : row + 2, max(col - 1, 0) : col + 2] = True
    return ships


def _candidates(blocked: BoolGrid, length: int) -> list[Ship]:
    found: list[Ship] = []
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            for d_row, d_col in ((0, 1), (1, 0)):
                cells = tuple((row + d_row * step, col + d_col * step) for step in range(length))
                if all(r < BOARD_SIZE and c < BOARD_SIZE and not blocked[r, c] for r, c in cells):
                    found.append(cells)
                if length == 1:
                    break
    return found


class BattleshipEnv:
    """One shooter against a hidden fleet. The agent only chooses which cell to fire at."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.ships: list[Ship] = []
        self.board: IntGrid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        self.shots = 0
        self.done = False
        self.reset()

    def reset(self, seed: int | None = None) -> npt.NDArray[np.float32]:
        """Start an episode with a fresh random fleet."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.ships = place_fleet(self.rng)
        self.board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        self.shots = 0
        self.done = False
        return self.observation()

    def observation(self) -> npt.NDArray[np.float32]:
        """Four 10 by 10 channels: unknown, miss, hit, sunk."""
        return np.stack([(self.board == state).astype(np.float32) for state in (UNKNOWN, MISS, HIT, SUNK)])

    def legal_mask(self) -> npt.NDArray[np.bool_]:
        """Flat mask of cells that have not been shot yet."""
        return (self.board == UNKNOWN).reshape(-1)

    def step(self, action: int) -> tuple[npt.NDArray[np.float32], float, bool, dict[str, bool]]:
        """Fire at a flat cell index 0..99. A repeated shot raises ValueError."""
        if self.done:
            raise ValueError("Эпизод уже закончен")
        if not 0 <= action < N_CELLS:
            raise ValueError(f"Клетка {action} вне поля")
        row, col = divmod(action, BOARD_SIZE)
        if self.board[row, col] != UNKNOWN:
            raise ValueError(f"В клетку {action} уже стреляли")
        self.shots += 1
        ship = next((s for s in self.ships if (row, col) in s), None)
        sunk = False
        if ship is None:
            self.board[row, col] = MISS
            reward = REWARD_MISS
        else:
            self.board[row, col] = HIT
            reward = REWARD_HIT
            if all(self.board[r, c] == HIT for r, c in ship):
                for r, c in ship:
                    self.board[r, c] = SUNK
                sunk = True
        self.done = all(self.board[r, c] == SUNK for s in self.ships for r, c in s)
        if self.done:
            reward += REWARD_WIN
        return self.observation(), reward, self.done, {"sunk": sunk}
