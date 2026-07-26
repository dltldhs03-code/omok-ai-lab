from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Color = Literal["black", "white"]
Point = tuple[int, int]


def opponent(color: Color) -> Color:
    return "white" if color == "black" else "black"


@dataclass(frozen=True)
class Move:
    number: int
    color: Color
    point: Point


@dataclass
class OmokGame:
    """15x15 freestyle Gomoku: five or more consecutive stones wins."""

    size: int = 15
    board: list[list[Color | None]] = field(init=False)
    turn: Color = "black"
    moves: list[Move] = field(default_factory=list)
    game_over: bool = False
    winner: Color | None = None
    winning_line: list[Point] = field(default_factory=list)
    result: str | None = None

    def __post_init__(self) -> None:
        self.board = [[None for _ in range(self.size)] for _ in range(self.size)]

    def clone(self) -> OmokGame:
        game = OmokGame(self.size)
        game.board = [row[:] for row in self.board]
        game.turn = self.turn
        game.moves = self.moves[:]
        game.game_over = self.game_over
        game.winner = self.winner
        game.winning_line = self.winning_line[:]
        game.result = self.result
        return game

    def legal_moves(self) -> list[Point]:
        if self.game_over:
            return []
        return [
            (row, col)
            for row in range(self.size)
            for col in range(self.size)
            if self.board[row][col] is None
        ]

    def play(self, row: int, col: int) -> Move:
        if self.game_over:
            raise ValueError("대국이 이미 종료되었습니다.")
        if not (0 <= row < self.size and 0 <= col < self.size):
            raise ValueError("오목판 범위를 벗어났습니다.")
        if self.board[row][col] is not None:
            raise ValueError("이미 돌이 놓인 자리입니다.")

        color = self.turn
        self.board[row][col] = color
        move = Move(len(self.moves) + 1, color, (row, col))
        self.moves.append(move)
        line = self._winning_line(row, col, color)
        if line:
            self.game_over = True
            self.winner = color
            self.winning_line = line
            self.result = f"{'흑' if color == 'black' else '백'} 승"
        elif len(self.moves) == self.size * self.size:
            self.game_over = True
            self.result = "무승부"
        else:
            self.turn = opponent(color)
        return move

    def _winning_line(self, row: int, col: int, color: Color) -> list[Point]:
        for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
            line = [(row, col)]
            for sign in (-1, 1):
                nr, nc = row + dr * sign, col + dc * sign
                branch: list[Point] = []
                while (
                    0 <= nr < self.size
                    and 0 <= nc < self.size
                    and self.board[nr][nc] == color
                ):
                    branch.append((nr, nc))
                    nr += dr * sign
                    nc += dc * sign
                if sign < 0:
                    line = list(reversed(branch)) + line
                else:
                    line.extend(branch)
            if len(line) >= 5:
                return line
        return []

    def to_dict(self) -> dict:
        return {
            "size": self.size,
            "board": self.board,
            "turn": self.turn,
            "moveNumber": len(self.moves),
            "gameOver": self.game_over,
            "winner": self.winner,
            "winningLine": [list(point) for point in self.winning_line],
            "result": self.result,
        }
