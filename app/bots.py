from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from training.models import build_model
from training.paths import OUTPUT_ROOT

from .omok_game import Color, OmokGame, Point, opponent


def nearby_moves(game: OmokGame, radius: int = 2) -> list[Point]:
    legal = game.legal_moves()
    occupied = {
        (row, col)
        for row in range(game.size)
        for col in range(game.size)
        if game.board[row][col] is not None
    }
    if not occupied:
        center = game.size // 2
        return [(center, center)]
    candidates = [
        point
        for point in legal
        if any(
            abs(point[0] - row) <= radius and abs(point[1] - col) <= radius
            for row, col in occupied
        )
    ]
    return candidates or legal


def immediate_move(game: OmokGame, color: Color) -> Point | None:
    trial = game.clone()
    trial.turn = color
    trial.game_over = False
    trial.winner = None
    trial.result = None
    for point in nearby_moves(trial):
        simulation = trial.clone()
        simulation.play(*point)
        if simulation.winner == color:
            return point
    return None


def line_profile(game: OmokGame, point: Point, color: Color) -> tuple[int, int, int]:
    """Return (fours, open_threes, longest) after hypothetically playing point."""
    row, col = point
    if game.board[row][col] is not None:
        return 0, 0, 0
    fours = open_threes = longest = 0
    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        count = 1
        open_ends = 0
        for sign in (-1, 1):
            nr, nc = row + dr * sign, col + dc * sign
            while (
                0 <= nr < game.size
                and 0 <= nc < game.size
                and game.board[nr][nc] == color
            ):
                count += 1
                nr += dr * sign
                nc += dc * sign
            if (
                0 <= nr < game.size
                and 0 <= nc < game.size
                and game.board[nr][nc] is None
            ):
                open_ends += 1
        longest = max(longest, count)
        if count == 4 and open_ends:
            fours += 1
        elif count == 3 and open_ends == 2:
            open_threes += 1
    return fours, open_threes, longest


def threat_score(game: OmokGame, point: Point, color: Color) -> float:
    fours, open_threes, longest = line_profile(game, point, color)
    if longest >= 5:
        return 1_000_000.0
    if fours >= 2:
        return 100_000.0
    if fours == 1 and open_threes:
        return 50_000.0
    if fours == 1:
        return 20_000.0
    if open_threes >= 2:
        return 10_000.0
    if open_threes == 1:
        return 1_000.0
    return float(longest)


def tactical_override(game: OmokGame) -> Point | None:
    """Hard tactical guard before heuristic or neural search."""
    win = immediate_move(game, game.turn)
    if win:
        return win
    block = immediate_move(game, opponent(game.turn))
    if block:
        return block

    points = nearby_moves(game)
    own = max(
        ((threat_score(game, point, game.turn), point) for point in points),
        default=(0.0, None),
    )
    enemy = max(
        ((threat_score(game, point, opponent(game.turn)), point) for point in points),
        default=(0.0, None),
    )

    # Create a forced four when available. Otherwise block the opponent's
    # four/double-three before consulting the learned policy.
    if own[0] >= 20_000 and own[0] >= enemy[0]:
        return own[1]
    if enemy[0] >= 10_000:
        return enemy[1]
    return None


class TacticalBot:
    """Fast deterministic fallback used before checkpoints exist."""

    def __init__(self, name: str, defense_weight: float = 1.0) -> None:
        self.name = name
        self.defense_weight = defense_weight

    @staticmethod
    def _line_score(game: OmokGame, point: Point, color: Color) -> float:
        row, col = point
        total = 0.0
        for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
            count = 1
            open_ends = 0
            for sign in (-1, 1):
                nr, nc = row + dr * sign, col + dc * sign
                while 0 <= nr < game.size and 0 <= nc < game.size and game.board[nr][nc] == color:
                    count += 1
                    nr += dr * sign
                    nc += dc * sign
                if 0 <= nr < game.size and 0 <= nc < game.size and game.board[nr][nc] is None:
                    open_ends += 1
            total += (10 ** min(count, 5)) * (1.0 + open_ends * 0.35)
        return total

    def choose_move(self, game: OmokGame) -> Point:
        forced = tactical_override(game)
        if forced:
            return forced
        center = (game.size - 1) / 2
        scored = []
        for point in nearby_moves(game):
            attack = self._line_score(game, point, game.turn)
            defense = self._line_score(game, point, opponent(game.turn))
            distance = abs(point[0] - center) + abs(point[1] - center)
            score = attack + defense * self.defense_weight - distance * 0.15
            scored.append((score + random.random() * 0.01, point))
        return max(scored)[1]


def encode_game(game: OmokGame) -> torch.Tensor:
    features = np.zeros((4, 15, 15), dtype=np.float32)
    for row in range(15):
        for col in range(15):
            stone = game.board[row][col]
            if stone == game.turn:
                features[0, row, col] = 1
            elif stone == opponent(game.turn):
                features[1, row, col] = 1
    if game.moves:
        row, col = game.moves[-1].point
        features[2, row, col] = 1
    if game.turn == "black":
        features[3] = 1
    return torch.from_numpy(features).unsqueeze(0)


@dataclass
class SearchNode:
    prior: float
    visits: int = 0
    value_sum: float = 0.0
    children: dict[int, "SearchNode"] = field(default_factory=dict)

    @property
    def value(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


class NeuralMctsBot:
    def __init__(
        self,
        model_name: str,
        checkpoint: Path,
        visits: int = 64,
        opening_moves: int = 16,
        temperature: float = 1.0,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
    ) -> None:
        self.name = model_name
        self.visits = visits
        self.opening_moves = opening_moves
        self.temperature = temperature
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(model_name).to(self.device)
        state = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.model.eval()

    @torch.inference_mode()
    def evaluate(self, game: OmokGame) -> tuple[torch.Tensor, float]:
        logits, value = self.model(encode_game(game).to(self.device))
        return logits[0], float(value[0].item())

    def expand(self, node: SearchNode, game: OmokGame) -> float:
        logits, value = self.evaluate(game)
        points = nearby_moves(game)
        actions = [row * 15 + col for row, col in points]
        indices = torch.tensor(actions, device=self.device)
        priors = torch.softmax(logits[indices], dim=0).cpu().tolist()
        node.children = {
            action: SearchNode(float(prior))
            for action, prior in zip(actions, priors)
        }
        return value

    @staticmethod
    def backup(path: list[SearchNode], value: float) -> None:
        for node in reversed(path):
            node.visits += 1
            node.value_sum += value
            value = -value

    def choose_move(self, game: OmokGame) -> Point:
        forced = tactical_override(game)
        if forced:
            return forced

        root = SearchNode(1.0)
        self.expand(root, game)
        if len(game.moves) < self.opening_moves and len(root.children) > 1:
            noise = np.random.dirichlet(
                [self.dirichlet_alpha] * len(root.children)
            )
            for child, sample in zip(root.children.values(), noise):
                child.prior = (
                    (1.0 - self.dirichlet_epsilon) * child.prior
                    + self.dirichlet_epsilon * float(sample)
                )
        for _ in range(self.visits):
            simulation = game.clone()
            node = root
            path = [node]
            while node.children:
                scale = math.sqrt(max(1, node.visits))
                action, node = max(
                    node.children.items(),
                    key=lambda item: -item[1].value
                    + 1.5 * item[1].prior * scale / (1 + item[1].visits),
                )
                simulation.play(*divmod(action, 15))
                path.append(node)
                if simulation.game_over:
                    break
            if simulation.game_over:
                # The child position is evaluated from the next player's view.
                value = 0.0 if simulation.winner is None else -1.0
            else:
                value = self.expand(node, simulation)
            self.backup(path, value)
        if len(game.moves) < self.opening_moves:
            actions = list(root.children)
            counts = np.asarray(
                [root.children[action].visits for action in actions],
                dtype=np.float64,
            )
            weights = np.power(counts, 1.0 / self.temperature)
            if weights.sum() > 0:
                action = int(np.random.choice(actions, p=weights / weights.sum()))
            else:
                action = max(root.children.items(), key=lambda item: item[1].prior)[0]
        else:
            action = max(root.children.items(), key=lambda item: item[1].visits)[0]
        return divmod(action, 15)


def latest_checkpoint(model_name: str) -> Path | None:
    candidates = list((OUTPUT_ROOT / model_name).glob("*/checkpoints/best.pt"))
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def create_bots():
    visits = int(os.environ.get("OMOK_MCTS_VISITS", "64"))
    opening_moves = int(os.environ.get("OMOK_OPENING_RANDOM_MOVES", "16"))
    temperature = float(os.environ.get("OMOK_OPENING_TEMPERATURE", "1.0"))
    dirichlet_alpha = float(os.environ.get("OMOK_DIRICHLET_ALPHA", "0.3"))
    dirichlet_epsilon = float(os.environ.get("OMOK_DIRICHLET_EPSILON", "0.25"))
    if visits < 1:
        raise ValueError("OMOK_MCTS_VISITS는 1 이상이어야 합니다.")
    if opening_moves < 0:
        raise ValueError("OMOK_OPENING_RANDOM_MOVES는 0 이상이어야 합니다.")
    if temperature <= 0:
        raise ValueError("OMOK_OPENING_TEMPERATURE는 0보다 커야 합니다.")
    if dirichlet_alpha <= 0:
        raise ValueError("OMOK_DIRICHLET_ALPHA는 0보다 커야 합니다.")
    if not 0 <= dirichlet_epsilon <= 1:
        raise ValueError("OMOK_DIRICHLET_EPSILON은 0~1 사이여야 합니다.")
    bots = {}
    for color, model_name, fallback in (
        ("black", "resnet8-96", TacticalBot("ResNet 준비 전 · 공격형", 0.9)),
        ("white", "nested14-128-48", TacticalBot("Nested 준비 전 · 균형형", 1.15)),
    ):
        checkpoint = latest_checkpoint(model_name)
        bots[color] = (
            NeuralMctsBot(
                model_name,
                checkpoint,
                visits,
                opening_moves,
                temperature,
                dirichlet_alpha,
                dirichlet_epsilon,
            )
            if checkpoint
            else fallback
        )
    return bots
