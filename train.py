from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from emotion_net import EMOTION_CLASSES
from emotion_net.dataset import build_dataloaders
from emotion_net.model import create_emotion_model


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = False,
) -> tuple[float, float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_items = 0
    preds_all: list[int] = []
    targets_all: list[int] = []

    with torch.set_grad_enabled(is_train):
        for images, targets in tqdm(loader, desc="train" if is_train else "val", leave=False):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train and scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            bs = targets.size(0)
            total_loss += float(loss.item()) * bs
            total_items += bs
            preds_all.extend(logits.argmax(dim=1).detach().cpu().tolist())
            targets_all.extend(targets.detach().cpu().tolist())

    avg_loss = total_loss / max(total_items, 1)
    acc = float(accuracy_score(targets_all, preds_all))
    macro_f1 = float(f1_score(targets_all, preds_all, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


def main() -> None:
    seed = 42
    epochs = 15
    batch_size = 128
    lr = 3e-4
    weight_decay = 1e-4

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if use_amp else 'CPU'})")

    train_loader, val_loader, _, class_weights = build_dataloaders(
        batch_size=batch_size, image_size=112, seed=seed, num_workers=0
    )

    model = create_emotion_model(num_classes=len(EMOTION_CLASSES), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    weights_dir = Path("weights")
    results_dir = Path("results")
    weights_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "train_f1": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
    }

    best_val_f1 = -1.0
    best_path = weights_dir / "emotion_resnet18.pt"

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler, use_amp=use_amp
        )
        va_loss, va_acc, va_f1 = run_epoch(
            model, val_loader, criterion, device, use_amp=use_amp
        )
        scheduler.step()

        history["train_loss"].append(round(tr_loss, 6))
        history["train_acc"].append(round(tr_acc, 6))
        history["train_f1"].append(round(tr_f1, 6))
        history["val_loss"].append(round(va_loss, 6))
        history["val_acc"].append(round(va_acc, 6))
        history["val_f1"].append(round(va_f1, 6))

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss={tr_loss:.4f} acc={tr_acc:.4f} f1={tr_f1:.4f} | "
            f"val loss={va_loss:.4f} acc={va_acc:.4f} f1={va_f1:.4f}"
        )

        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            torch.save(
                {
                    "epoch": epoch,
                    "val_acc": va_acc,
                    "val_f1": va_f1,
                    "classes": EMOTION_CLASSES,
                    "state_dict": model.state_dict(),
                },
                best_path,
            )

    with (results_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved best weights to {best_path} (best val_f1={best_val_f1:.4f})")


if __name__ == "__main__":
    main()
