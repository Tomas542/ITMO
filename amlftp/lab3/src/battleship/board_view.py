"""Labels and CSS classes for one cell of the playable board."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from battleship.game import BOARD_SIZE, HIT, MISS, N_CELLS, SUNK, UNKNOWN, Ship

_LABELS = {UNKNOWN: " ", MISS: "·", HIT: "✕", SUNK: "✖"}
_CLASSES = {UNKNOWN: "cell-unknown", MISS: "cell-miss", HIT: "cell-hit", SUNK: "cell-sunk"}


def format_cell(cell: int) -> str:
    """Human-readable cell, 1-based row and column plus the flat index."""
    row, col = divmod(cell, BOARD_SIZE)
    return f"ряд {row + 1}, столбец {col + 1} ({cell})"


def cell_views(
    board: npt.NDArray[np.int8],
    ships: list[Ship],
    reveal: bool,
    done: bool,
) -> list[tuple[str, str, bool]]:
    """``(label, css class, interactive)`` for each of the 100 cells, row by row."""
    ship_cells = {(row, col) for ship in ships for row, col in ship} if reveal else set()
    views: list[tuple[str, str, bool]] = []
    for index in range(N_CELLS):
        row, col = divmod(index, BOARD_SIZE)
        state = int(board[row, col])
        label = _LABELS[state]
        css = f"cell {_CLASSES[state]}"
        if reveal and (row, col) in ship_cells and state == UNKNOWN:
            label = "□"
            css = f"{css} cell-ship"
        views.append((label, css, state == UNKNOWN and not done))
    return views
