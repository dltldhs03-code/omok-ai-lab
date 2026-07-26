from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .paths import TACTICS_ROOT

DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
KINDS = (
    "win_now",
    "block_win",
    "make_open_four",
    "block_open_three",
    "make_double_three",
    "block_double_three",
    "complete_broken_five",
)


def put(board, row, col, value, protected):
    if 0 <= row < 15 and 0 <= col < 15:
        board[row, col] = value
        protected.add((row, col))


def add_background(board, protected, rng):
    candidates = [
        (row, col)
        for row in range(15)
        for col in range(15)
        if (row, col) not in protected and board[row, col] == 0
    ]
    rng.shuffle(candidates)
    pairs = int(rng.integers(0, 13))
    for index, point in enumerate(candidates[: pairs * 2]):
        board[point] = 1 if index % 2 == 0 else -1


def make_sample(rng):
    board = np.zeros((15, 15), dtype=np.int8)
    current = int(rng.choice((-1, 1)))
    enemy = -current
    kind = int(rng.integers(len(KINDS)))
    dr, dc = DIRECTIONS[int(rng.integers(len(DIRECTIONS)))]
    target_row = int(rng.integers(4, 11))
    target_col = int(rng.integers(4, 11))
    protected = {(target_row, target_col)}

    if kind in (0, 1):
        color = current if kind == 0 else enemy
        for offset in (-1, -2, -3, -4):
            put(board, target_row + dr * offset, target_col + dc * offset, color, protected)
        put(board, target_row - dr * 5, target_col - dc * 5, -color, protected)
    elif kind in (2, 3):
        color = current if kind == 2 else enemy
        for offset in (-2, -1, 1):
            put(board, target_row + dr * offset, target_col + dc * offset, color, protected)
        protected.update(
            {
                (target_row + dr * 2, target_col + dc * 2),
                (target_row - dr * 3, target_col - dc * 3),
            }
        )
    elif kind in (4, 5):
        color = current if kind == 4 else enemy
        second = DIRECTIONS[(DIRECTIONS.index((dr, dc)) + 1) % len(DIRECTIONS)]
        for direction in ((dr, dc), second):
            for offset in (-1, 1):
                put(
                    board,
                    target_row + direction[0] * offset,
                    target_col + direction[1] * offset,
                    color,
                    protected,
                )
            protected.update(
                {
                    (target_row + direction[0] * 2, target_col + direction[1] * 2),
                    (target_row - direction[0] * 2, target_col - direction[1] * 2),
                }
            )
    else:
        for offset in (-2, -1, 1, 2):
            put(
                board,
                target_row + dr * offset,
                target_col + dc * offset,
                current,
                protected,
            )

    add_background(board, protected, rng)
    move = target_row * 15 + target_col
    return board, current, move, kind


def generate(count: int, seed: int, output: Path) -> None:
    rng = np.random.default_rng(seed)
    boards = np.zeros((count, 15, 15), dtype=np.int8)
    players = np.zeros(count, dtype=np.int8)
    moves = np.zeros(count, dtype=np.int16)
    kinds = np.zeros(count, dtype=np.uint8)
    for index in range(count):
        boards[index], players[index], moves[index], kinds[index] = make_sample(rng)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        boards=boards,
        players=players,
        moves=moves,
        kinds=kinds,
        kind_names=np.asarray(KINDS),
    )
    print(f"전술 데이터 생성 완료: {count:,}개 -> {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="오목 공격·방어 전술 데이터 생성")
    parser.add_argument("--train-count", type=int, default=100_000)
    parser.add_argument("--validation-count", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument(
        "--output",
        default=str(TACTICS_ROOT),
    )
    args = parser.parse_args()
    output = Path(args.output)
    generate(args.train_count, args.seed, output / "train.npz")
    generate(args.validation_count, args.seed + 1, output / "validation.npz")


if __name__ == "__main__":
    main()
