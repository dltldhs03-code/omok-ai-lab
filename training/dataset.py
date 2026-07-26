from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .paths import DATA_ROOT, GOMOCUP_ROOT, TACTICS_ROOT


def has_five(board: np.ndarray, row: int, col: int, player: int) -> bool:
    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        count = 1
        for sign in (-1, 1):
            nr, nc = row + dr * sign, col + dc * sign
            while 0 <= nr < 15 and 0 <= nc < 15 and board[nr, nc] == player:
                count += 1
                nr += dr * sign
                nc += dc * sign
        if count >= 5:
            return True
    return False


def completed_winner(sequence: list[int]) -> int | None:
    board = np.zeros((15, 15), dtype=np.int8)
    winner = None
    for move_index, raw_move in enumerate(sequence):
        player = 1 if move_index % 2 == 0 else -1
        row, col = divmod(abs(raw_move), 15)
        if board[row, col] != 0:
            return None
        board[row, col] = player
        if has_five(board, row, col, player):
            winner = player
            break
    return winner


class GomokuDataset(Dataset):
    """Complete self-play games converted into policy and real outcome labels."""

    def __init__(self, split: str, root: Path = DATA_ROOT, augment: bool = False) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError("split은 train, validation, test 중 하나여야 합니다.")
        source_split = "train" if split == "validation" else split
        path = (
            root
            / "gomoku_dataset_split"
            / source_split
            / "sequence"
            / "complete_games.json"
        )
        source_games: list[list[int]] = json.loads(path.read_text(encoding="utf-8"))
        games: list[list[int]] = []
        for source_index, sequence in enumerate(source_games):
            if split == "train" and source_index % 10 == 0:
                continue
            if split == "validation" and source_index % 10 != 0:
                continue
            games.append(sequence)
        gomocup_path = GOMOCUP_ROOT / "processed" / "games.jsonl"
        if split in {"train", "validation"} and gomocup_path.is_file():
            with gomocup_path.open(encoding="utf-8") as handle:
                gomocup_games = [json.loads(line) for line in handle if line.strip()]
            for source_index, sequence in enumerate(gomocup_games):
                if split == "train" and source_index % 10 != 0:
                    games.append(sequence)
                elif split == "validation" and source_index % 10 == 0:
                    games.append(sequence)
        self.games: list[tuple[list[int], int]] = []
        self.samples: list[tuple[int, int]] = []
        for sequence in games:
            winner = completed_winner(sequence)
            if winner is None:
                continue
            game_index = len(self.games)
            self.games.append((sequence, winner))
            self.samples.extend((game_index, move_index) for move_index in range(len(sequence)))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        game_index, move_index = self.samples[index]
        sequence, winner = self.games[game_index]
        target = sequence[move_index]
        current = 1 if move_index % 2 == 0 else -1
        board = np.zeros((15, 15), dtype=np.int8)
        for previous_index, raw_move in enumerate(sequence[:move_index]):
            player = 1 if previous_index % 2 == 0 else -1
            row, col = divmod(abs(raw_move), 15)
            board[row, col] = player

        features = np.zeros((4, 15, 15), dtype=np.float32)
        features[0] = board == current
        features[1] = board == -current
        if move_index:
            row, col = divmod(abs(sequence[move_index - 1]), 15)
            features[2, row, col] = 1.0
        if current == 1:
            features[3] = 1.0

        policy = abs(target)
        if self.augment:
            symmetry = np.random.randint(8)
            features, policy = transform(features, policy, symmetry)
        value = 1.0 if current == winner else -1.0
        return (
            torch.from_numpy(features.copy()),
            policy,
            torch.tensor(value, dtype=torch.float32),
            torch.tensor(1.0, dtype=torch.float32),
        )


def transform(features: np.ndarray, point: int, symmetry: int):
    row, col = divmod(point, 15)
    marker = np.zeros((15, 15), dtype=np.uint8)
    marker[row, col] = 1
    if symmetry >= 4:
        features = np.flip(features, axis=2)
        marker = np.flip(marker, axis=1)
        symmetry -= 4
    features = np.rot90(features, symmetry, axes=(1, 2))
    marker = np.rot90(marker, symmetry)
    new_row, new_col = np.argwhere(marker)[0]
    return features, int(new_row * 15 + new_col)


class TacticalDataset(Dataset):
    """Synthetic forced attack/defense positions; policy-only supervision."""

    def __init__(self, split: str, root: Path = TACTICS_ROOT, augment=False):
        data = np.load(root / f"{split}.npz")
        self.boards = data["boards"]
        self.players = data["players"]
        self.moves = data["moves"]
        self.augment = augment

    def __len__(self):
        return len(self.moves)

    def __getitem__(self, index):
        board = self.boards[index]
        current = int(self.players[index])
        features = np.zeros((4, 15, 15), dtype=np.float32)
        features[0] = board == current
        features[1] = board == -current
        if current == 1:
            features[3] = 1.0
        policy = int(self.moves[index])
        if self.augment:
            features, policy = transform(features, policy, np.random.randint(8))
        return (
            torch.from_numpy(features.copy()),
            policy,
            torch.tensor(0.0, dtype=torch.float32),
            torch.tensor(0.0, dtype=torch.float32),
        )


class MixedDataset(Dataset):
    """A stable 40% game / 60% tactical mixture that covers all tactics."""

    def __init__(self, games: Dataset, tactics: Dataset) -> None:
        self.games = games
        self.tactics = tactics
        self.length = max(len(games), int(np.ceil(len(tactics) / 0.6)))

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        slot = index % 5
        cycle = index // 5
        if slot < 2:
            return self.games[(cycle * 2 + slot) % len(self.games)]
        return self.tactics[(cycle * 3 + slot - 2) % len(self.tactics)]


def build_dataset(split: str, augment: bool = False) -> Dataset:
    games = GomokuDataset(split, augment=augment)
    tactics_path = TACTICS_ROOT / f"{split}.npz"
    if split in {"train", "validation"} and tactics_path.is_file():
        tactics = TacticalDataset(split, augment=augment)
        return MixedDataset(games, tactics)
    return games
