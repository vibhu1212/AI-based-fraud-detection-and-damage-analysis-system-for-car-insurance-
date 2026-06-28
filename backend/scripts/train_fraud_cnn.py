#!/usr/bin/env python3
"""
Train EfficientNet-B4 for M1 image fraud/tamper detection.

Expected prepared dataset layout:
  <data-dir>/
    train/{authentic,tampered}
    val/{authentic,tampered}
    test/{authentic,tampered}
    external_eval/{authentic,tampered}    # optional
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


@dataclass
class EvalMetrics:
    loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    tp: int
    tn: int
    fp: int
    fn: int


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10)], p=0.4),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_transform, eval_transform


def get_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    weights = models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b4(weights=weights)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(num_ftrs, num_classes),
    )
    return model


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> EvalMetrics:
    model.eval()
    total_loss = 0.0
    total = 0
    tp = tn = fp = fn = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * inputs.size(0)

            preds = outputs.argmax(dim=1)
            total += labels.size(0)

            tp += int(((preds == 1) & (labels == 1)).sum().item())
            tn += int(((preds == 0) & (labels == 0)).sum().item())
            fp += int(((preds == 1) & (labels == 0)).sum().item())
            fn += int(((preds == 0) & (labels == 1)).sum().item())

    accuracy = (tp + tn) / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-8)

    return EvalMetrics(
        loss=total_loss / max(total, 1),
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
    )


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    best_f1: float,
    class_to_idx: Dict[str, int],
    metrics: Dict[str, Dict],
    args: argparse.Namespace,
    image_size: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_f1": best_f1,
            "class_to_idx": class_to_idx,
            "tampered_class_idx": class_to_idx.get("tampered"),
            "image_size": image_size,
            "model_name": "efficientnet_b4",
            "args": vars(args),
            "metrics": metrics,
        },
        path,
    )


def build_datasets(data_dir: Path, image_size: int):
    train_tf, eval_tf = get_transforms(image_size)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"
    external_dir = data_dir / "external_eval"

    if not train_dir.exists() or not val_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(
            f"Prepared fraud dataset not found under {data_dir}. "
            "Expected train/ val/ test/ subdirectories."
        )

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)
    external_ds = datasets.ImageFolder(external_dir, transform=eval_tf) if external_dir.exists() else None
    return train_ds, val_ds, test_ds, external_ds


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def try_build_model(num_classes: int, pretrained: bool) -> Tuple[nn.Module, bool]:
    if pretrained:
        try:
            return get_model(num_classes=num_classes, pretrained=True), True
        except Exception as exc:
            print(f"[WARN] Could not load pretrained EfficientNet-B4 weights: {exc}")
            print("[WARN] Falling back to randomly initialized EfficientNet-B4.")
    return get_model(num_classes=num_classes, pretrained=False), False


def make_grad_scaler(device: torch.device):
    if device.type == "cuda":
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.amp.GradScaler("cpu", enabled=False)


def main():
    parser = argparse.ArgumentParser(description="Train EfficientNet-B4 for image fraud detection")
    parser.add_argument("--data-dir", type=str, default="backend/datasets/prepared/fraud_detection_v1")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=380)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--freeze-features-epochs", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--pretrained", dest="pretrained", action="store_true")
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.set_defaults(pretrained=True)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_dir = Path(args.data_dir)
    train_ds, val_ds, test_ds, external_ds = build_datasets(data_dir, args.image_size)

    class_to_idx = train_ds.class_to_idx
    train_targets = [label for _, label in train_ds.samples]
    class_counts = np.bincount(train_targets, minlength=len(class_to_idx))
    class_weights = torch.tensor(
        [len(train_targets) / max(count, 1) for count in class_counts],
        dtype=torch.float32,
        device=device,
    )

    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers)
    test_loader = make_loader(test_ds, args.batch_size, False, args.num_workers)
    external_loader = make_loader(external_ds, args.batch_size, False, args.num_workers) if external_ds else None

    model, used_pretrained = try_build_model(num_classes=len(class_to_idx), pretrained=args.pretrained)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = make_grad_scaler(device)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(1, args.patience // 2),
    )

    run_name = args.run_name or time.strftime("v1_%Y%m%d_%H%M%S")
    run_dir = Path("backend/runs/fraud_detection") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    history: Dict[str, Dict] = {}
    best_f1 = -1.0
    epochs_without_improvement = 0

    for epoch in range(args.epochs):
        if epoch == 0 and args.freeze_features_epochs > 0:
            for param in model.features.parameters():
                param.requires_grad = False
        elif epoch == args.freeze_features_epochs:
            for param in model.features.parameters():
                param.requires_grad = True

        model.train()
        running_loss = 0.0
        total = 0

        optimizer.zero_grad(set_to_none=True)
        for batch_idx, (inputs, labels) in enumerate(train_loader, start=1):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
                outputs = model(inputs)
                loss = criterion(outputs, labels) / max(args.grad_accum_steps, 1)

            scaler.scale(loss).backward()
            if batch_idx % max(args.grad_accum_steps, 1) == 0 or batch_idx == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item() * inputs.size(0) * max(args.grad_accum_steps, 1)
            total += inputs.size(0)

        train_loss = running_loss / max(total, 1)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_metrics.f1)
        history[f"epoch_{epoch + 1}"] = {
            "train_loss": round(train_loss, 6),
            "lr": optimizer.param_groups[0]["lr"],
            "val": asdict(val_metrics),
        }

        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"- train_loss={train_loss:.4f} "
            f"- val_loss={val_metrics.loss:.4f} "
            f"- val_acc={val_metrics.accuracy:.4f} "
            f"- val_f1={val_metrics.f1:.4f}"
        )

        if val_metrics.f1 > best_f1:
            best_f1 = val_metrics.f1
            epochs_without_improvement = 0
            save_checkpoint(
                run_dir / "weights" / "best.pt",
                model,
                optimizer,
                epoch + 1,
                best_f1,
                class_to_idx,
                history,
                args,
                args.image_size,
            )
            print(f"Saved best model with val_f1={best_f1:.4f}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                save_checkpoint(
                    run_dir / "weights" / "last.pt",
                    model,
                    optimizer,
                    epoch + 1,
                    best_f1,
                    class_to_idx,
                    history,
                    args,
                    args.image_size,
                )
                print(f"Early stopping after {epoch + 1} epochs (patience={args.patience})")
                break

        save_checkpoint(
            run_dir / "weights" / "last.pt",
            model,
            optimizer,
            epoch + 1,
            best_f1,
            class_to_idx,
            history,
            args,
            args.image_size,
        )

    best_path = run_dir / "weights" / "best.pt"
    # 🛡️ Security: Enforce weights_only=True to prevent arbitrary code execution on model loading
    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=False)

    final_metrics = {
        "val_best_f1": best_f1,
        "test": asdict(evaluate(model, test_loader, criterion, device)),
    }
    if external_loader is not None:
        final_metrics["external_eval"] = asdict(evaluate(model, external_loader, criterion, device))

    (run_dir / "metrics.json").write_text(
        json.dumps(
            {
                "class_to_idx": class_to_idx,
                "class_counts": class_counts.tolist(),
                "used_pretrained": used_pretrained,
                "history": history,
                "final_metrics": final_metrics,
                "args": vars(args),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps(final_metrics, indent=2))
    print(run_dir)


if __name__ == "__main__":
    main()
