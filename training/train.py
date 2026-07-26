from __future__ import annotations

import argparse
import json
from datetime import datetime

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import build_dataset
from .models import build_model, parameter_count
from .paths import OUTPUT_ROOT


def parse_args():
    parser = argparse.ArgumentParser(description="오목 Policy-Value 지도학습")
    parser.add_argument("--model", choices=["resnet8-96", "nested14-128-48"], required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--resume")
    return parser.parse_args()


def evaluate(model, loader, device):
    model.eval()
    policy_loss_fn = nn.CrossEntropyLoss()
    value_loss_fn = nn.MSELoss()
    total_loss = total_correct = total = 0
    with torch.inference_mode():
        for features, policy, value, value_weight in loader:
            features = features.to(device)
            policy = policy.to(device)
            value = value.to(device)
            value_weight = value_weight.to(device)
            logits, prediction = model(features)
            policy_loss = policy_loss_fn(logits, policy)
            value_errors = (prediction - value).square()
            value_loss = (
                (value_errors * value_weight).sum()
                / value_weight.sum().clamp_min(1.0)
            )
            loss = policy_loss + value_loss
            total_loss += loss.item() * len(policy)
            total_correct += (logits.argmax(1) == policy).sum().item()
            total += len(policy)
    return total_loss / max(1, total), total_correct / max(1, total)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = OUTPUT_ROOT / args.model / datetime.now().strftime("%Y%m%d-%H%M%S")
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_set = build_dataset("train", augment=True)
    validation_set = build_dataset("validation")
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_set, batch_size=args.batch_size, num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = build_model(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    start_epoch = 0
    best_loss = float("inf")
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"])
        best_loss = float(state.get("best_loss", best_loss))

    config = vars(args) | {"device": str(device), "parameters": parameter_count(model)}
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    policy_loss_fn = nn.CrossEntropyLoss()
    value_loss_fn = nn.MSELoss()
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for features, policy, value, value_weight in progress:
            features = features.to(device)
            policy = policy.to(device)
            value = value.to(device)
            value_weight = value_weight.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, prediction = model(features)
            policy_loss = policy_loss_fn(logits, policy)
            value_errors = (prediction - value).square()
            value_loss = (
                (value_errors * value_weight).sum()
                / value_weight.sum().clamp_min(1.0)
            )
            loss = policy_loss + value_loss
            loss.backward()
            optimizer.step()
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                policy=f"{policy_loss.item():.4f}",
                value=f"{value_loss.item():.4f}",
            )

        val_loss, accuracy = evaluate(model, validation_loader, device)
        state = {
            "model_name": args.model,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_loss": min(best_loss, val_loss),
            "val_loss": val_loss,
            "accuracy": accuracy,
        }
        torch.save(state, checkpoint_dir / "latest.pt")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(state, checkpoint_dir / "best.pt")
        print(f"validation loss={val_loss:.4f} top1={accuracy:.2%}")


if __name__ == "__main__":
    main()
