from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from .dataset import build_dataset
from .models import build_model
from .train import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="고정 Test split 최종 평가")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_name = state["model_name"]
    model = build_model(model_name).to(device)
    model.load_state_dict(state["model"])
    loader = DataLoader(
        build_dataset("test"),
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    loss, accuracy = evaluate(model, loader, device)
    print(f"model={model_name} test_loss={loss:.4f} policy_top1={accuracy:.2%}")


if __name__ == "__main__":
    main()
