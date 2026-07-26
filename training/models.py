from __future__ import annotations

import torch
from torch import nn

BOARD_SIZE = 15
POLICY_SIZE = BOARD_SIZE * BOARD_SIZE


class PolicyValueHeads(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.policy = nn.Sequential(
            nn.Conv2d(channels, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(16 * BOARD_SIZE * BOARD_SIZE, POLICY_SIZE),
        )
        self.value = nn.Sequential(
            nn.Conv2d(channels, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(8 * BOARD_SIZE * BOARD_SIZE, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.policy(x), self.value(x).squeeze(-1)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.body(x))


class ResNet8x96(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(4, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*(ResidualBlock(96) for _ in range(8)))
        self.heads = PolicyValueHeads(96)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.heads(self.tower(self.stem(x)))


class NestedBottleneckBlock(nn.Module):
    def __init__(self, channels: int = 128, bottleneck: int = 48) -> None:
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, bottleneck, 1, bias=False),
            nn.BatchNorm2d(bottleneck),
            nn.ReLU(inplace=True),
        )
        self.inner = nn.Sequential(ResidualBlock(bottleneck), ResidualBlock(bottleneck))
        self.expand = nn.Sequential(
            nn.Conv2d(bottleneck, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.expand(self.inner(self.reduce(x))))


class Nested14x128x48(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(4, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(*(NestedBottleneckBlock() for _ in range(14)))
        self.heads = PolicyValueHeads(128)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.heads(self.tower(self.stem(x)))


def build_model(name: str) -> nn.Module:
    if name == "resnet8-96":
        return ResNet8x96()
    if name == "nested14-128-48":
        return Nested14x128x48()
    raise ValueError(f"알 수 없는 모델: {name}")


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
