"""Shooters: random, Monte-Carlo uncertainty sampling and a greedy reference."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt

from battleship.game import BOARD_SIZE, FLEET, HIT, MISS, N_CELLS, SUNK

Obs = npt.NDArray[np.float32]
Mask = npt.NDArray[np.bool_]


class Agent(Protocol):
    """A shooter picks a flat cell index among the legal ones."""

    name: str

    def select(self, obs: Obs, legal: Mask) -> int: ...


class RandomAgent:
    """Fires at a uniformly random closed cell. Lower bound for the comparison."""

    name = "Случайный выстрел"

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def select(self, obs: Obs, legal: Mask) -> int:
        return int(self.rng.choice(np.flatnonzero(legal)))


def board_from_obs(obs: Obs) -> npt.NDArray[np.int8]:
    """Recover cell states 0..3 from the four observation channels."""
    return np.asarray(obs.argmax(axis=0), dtype=np.int8)


class FleetSampler:
    """Draws fleets consistent with what the shooter has seen so far.

    Ships never overlap or touch. Misses and sunk ships are respected exactly:
    every sunk ship is fixed, and the remaining ships must avoid misses and cover
    every hit that is not part of a sunk ship. When hits are open the sampler leans
    towards placements that cover them (probability 0.8) and rejects samples that
    still miss a hit, so the resulting posterior is an approximation.
    """

    def __init__(self) -> None:
        self.masks: dict[int, npt.NDArray[np.bool_]] = {}
        self.halos: dict[int, npt.NDArray[np.bool_]] = {}
        for length in set(FLEET):
            masks, halos = self._placements(length)
            self.masks[length] = masks
            self.halos[length] = halos

    @staticmethod
    def _placements(length: int) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        masks: list[npt.NDArray[np.bool_]] = []
        halos: list[npt.NDArray[np.bool_]] = []
        directions = ((0, 1),) if length == 1 else ((0, 1), (1, 0))
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                for d_row, d_col in directions:
                    cells = [(row + d_row * step, col + d_col * step) for step in range(length)]
                    if any(r >= BOARD_SIZE or c >= BOARD_SIZE for r, c in cells):
                        continue
                    mask = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.bool_)
                    halo = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.bool_)
                    for r, c in cells:
                        mask[r, c] = True
                        halo[max(r - 1, 0) : r + 2, max(c - 1, 0) : c + 2] = True
                    masks.append(mask.reshape(-1))
                    halos.append(halo.reshape(-1))
        return np.stack(masks), np.stack(halos)

    def sample(self, board: npt.NDArray[np.int8], rng: np.random.Generator) -> Mask | None:
        """Return flat ship cells of one consistent fleet, or None after a failed draw."""
        miss = (board == MISS).reshape(-1)
        hit = (board == HIT).reshape(-1)
        sunk_components = _components(board == SUNK)
        remaining = list(FLEET)
        forbidden = miss.copy()
        occupied = (board == SUNK).reshape(-1)
        for component in sunk_components:
            remaining.remove(len(component))
            for row, col in component:
                halo = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.bool_)
                halo[max(row - 1, 0) : row + 2, max(col - 1, 0) : col + 2] = True
                forbidden |= halo.reshape(-1)
        uncovered = hit.copy()
        for length in sorted(remaining, reverse=True):
            masks = self.masks[length]
            valid = np.flatnonzero(~(masks & forbidden).any(axis=1))
            if valid.size == 0:
                return None
            if uncovered.any():
                covers = (masks[valid] & uncovered).any(axis=1)
                if covers.any() and rng.random() < 0.8:
                    valid = valid[covers]
            choice = int(valid[int(rng.integers(valid.size))])
            occupied = occupied | masks[choice]
            forbidden = forbidden | self.halos[length][choice]
            uncovered = uncovered & ~masks[choice]
        if uncovered.any():
            return None
        return occupied


def _components(grid: npt.NDArray[np.bool_]) -> list[list[tuple[int, int]]]:
    seen = np.zeros_like(grid)
    components: list[list[tuple[int, int]]] = []
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            if not grid[row, col] or seen[row, col]:
                continue
            stack = [(row, col)]
            seen[row, col] = True
            cells: list[tuple[int, int]] = []
            while stack:
                r, c = stack.pop()
                cells.append((r, c))
                for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                    if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and grid[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        stack.append((nr, nc))
            components.append(cells)
    return components


class _PosteriorAgent:
    """Shared Monte-Carlo estimate of the chance that each closed cell holds a ship."""

    name = ""

    def __init__(self, seed: int, n_samples: int = 64) -> None:
        self.rng = np.random.default_rng(seed)
        self.n_samples = n_samples
        self.sampler = FleetSampler()

    def ship_probability(self, obs: Obs, legal: Mask) -> npt.NDArray[np.float64]:
        """Fraction of consistent sampled fleets that cover each cell. Uniform if no sample succeeds."""
        board = board_from_obs(obs)
        total = np.zeros(N_CELLS, dtype=np.float64)
        accepted = 0
        for _ in range(self.n_samples * 5):
            fleet = self.sampler.sample(board, self.rng)
            if fleet is None:
                continue
            total += fleet
            accepted += 1
            if accepted == self.n_samples:
                break
        if accepted == 0:
            return np.full(N_CELLS, 0.5)
        return total / accepted


class UncertaintyAgent(_PosteriorAgent):
    """Samples the next shot with weight p(1-p), the Bernoulli variance of a ship in the cell."""

    name = "Выбор по неопределённости"

    def select(self, obs: Obs, legal: Mask) -> int:
        probability = self.ship_probability(obs, legal)
        weights = probability * (1.0 - probability) * legal
        total = float(weights.sum())
        if total <= 1e-9:
            return int(np.argmax(np.where(legal, probability, -1.0)))
        return int(self.rng.choice(N_CELLS, p=weights / total))


class GreedyProbabilityAgent(_PosteriorAgent):
    """Reference: always fires at the cell with the highest ship probability."""

    name = "Монте-Карло, max p (справочно)"

    def select(self, obs: Obs, legal: Mask) -> int:
        probability = self.ship_probability(obs, legal)
        noise = self.rng.random(N_CELLS) * 1e-6
        return int(np.argmax(np.where(legal, probability + noise, -1.0)))


def sunk_count(obs: Obs) -> int:
    """Number of SUNK cells, for diagnostics."""
    return int((board_from_obs(obs) == SUNK).sum())
