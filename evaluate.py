from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from emotion_net import EMOTION_CLASSES
from emotion_net.dataset import build_dataloaders
from emotion_net.model import create_emotion_model


def plot_training_curves(history_path: Path, out_path: Path) -> None:
    with history_path.open("r", encoding="utf-8") as f:
        hist = json.load(f)

    epochs = range(1, len(hist["train_loss"]) + 1)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    axes[0].plot(epochs, hist["train_loss"], "--", label="Train")
    axes[0].plot(epochs, hist["val_loss"], "-", linewidth=2, label="Val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    axes[1].plot(epochs, hist["train_f1"], "--", label="Train Macro-F1")
    axes[1].plot(epochs, hist["val_f1"], "-", linewidth=2, label="Val Macro-F1")
    axes[1].set_title("Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1")
    axes[1].set_ylim(0, 1.0)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(targets: list[int], preds: list[int], out_path: Path) -> None:
    cm = confusion_matrix(targets, preds, labels=list(range(len(EMOTION_CLASSES))))
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=150)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=EMOTION_CLASSES,
        yticklabels=EMOTION_CLASSES,
        ax=ax,
    )
    ax.set_title("FER-2013 Test Confusion Matrix (ResNet18)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader, _ = build_dataloaders(batch_size=128, image_size=112, seed=42, num_workers=0)

    ckpt_path = Path("weights/emotion_resnet18.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = create_emotion_model(num_classes=len(EMOTION_CLASSES), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    preds_all: list[int] = []
    targets_all: list[int] = []
    for images, targets in test_loader:
        logits = model(images.to(device, non_blocking=True))
        preds_all.extend(logits.argmax(dim=1).cpu().tolist())
        targets_all.extend(targets.tolist())

    acc = float(accuracy_score(targets_all, preds_all))
    macro_f1 = float(f1_score(targets_all, preds_all, average="macro", zero_division=0))
    report = classification_report(
        targets_all,
        preds_all,
        target_names=EMOTION_CLASSES,
        output_dict=True,
        zero_division=0,
    )

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "test_accuracy": round(acc, 6),
        "test_macro_f1": round(macro_f1, 6),
        "test_samples": len(targets_all),
        "per_class": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 4),
                "recall": round(float(report[cls]["recall"]), 4),
                "f1": round(float(report[cls]["f1-score"]), 4),
                "support": int(report[cls]["support"]),
            }
            for cls in EMOTION_CLASSES
        },
    }
    with (results_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    history_path = results_dir / "history.json"
    if history_path.exists():
        plot_training_curves(history_path, results_dir / "training_curves.png")
    plot_confusion_matrix(targets_all, preds_all, results_dir / "confusion_matrix.png")

    print(f"Test Accuracy: {acc:.4f} | Test Macro-F1: {macro_f1:.4f}")


if __name__ == "__main__":
    main()
