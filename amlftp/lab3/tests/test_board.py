"""Board labels for the playable demo."""

from __future__ import annotations

import numpy as np

from battleship.board_view import cell_views, format_cell
from battleship.game import HIT, MISS, SUNK, UNKNOWN, BattleshipEnv


def test_format_cell_is_one_based() -> None:
    assert format_cell(0) == "ряд 1, столбец 1 (0)"
    assert format_cell(15) == "ряд 2, столбец 6 (15)"


def test_cell_views_follow_the_board_and_the_reveal_flag() -> None:
    env = BattleshipEnv(1)
    env.board[0, 0] = MISS
    env.board[0, 1] = HIT
    env.board[0, 2] = SUNK
    ship = env.ships[0]
    hidden = next((row, col) for row, col in ship if env.board[row, col] == UNKNOWN)
    closed = cell_views(env.board, env.ships, reveal=False, done=False)
    opened = cell_views(env.board, env.ships, reveal=True, done=False)
    finished = cell_views(env.board, env.ships, reveal=True, done=True)
    assert closed[0] == ("·", "cell cell-miss", False)
    assert closed[1][0] == "✕"
    assert closed[2][0] == "✖"
    hidden_index = hidden[0] * 10 + hidden[1]
    assert closed[hidden_index][0] == " "
    assert closed[hidden_index][2] is True
    assert "cell-ship" not in closed[hidden_index][1]
    assert opened[hidden_index][0] == "□"
    assert "cell-ship" in opened[hidden_index][1]
    assert finished[hidden_index][2] is False
    assert np.int8(UNKNOWN) == np.int8(0)
