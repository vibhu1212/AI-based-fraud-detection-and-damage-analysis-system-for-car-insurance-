"""
Optimized Retraining – All Three Classification Models (v3 - CORRECT)
=======================================================================
Root cause analysis of previous failures:

ATTEMPT 1 (WeightedRandomSampler + FocalLoss + TrivialAugmentWide):
  Result: val_acc ~34% (worse than original 77%)
  Cause:  Rare classes have <5 samples — oversampling them confuses the model.
          TrivialAugmentWide too aggressive for small dataset.

ATTEMPT 2 (Frozen backbone + AutoAugment):
  Result: val_acc ~34% (same collapse)
  Cause:  Frozen backbone learns a local minimum (predicts dominant class only).
          AutoAugment makes training images look nothing like val images.
          Once stuck at local min, unfreezing can't escape with small LR.

CORRECT APPROACH — close to original step2_train_models.py, targeted improvements:
  1. NO frozen backbone stage — train all layers from epoch 1 (like original)
  2. Same simple augmentation as original (Resize, Flip, ColorJitter, Rotate, Affine)
  3. CrossEntropyLoss with inverse-frequency class weights (keep)
  4. AdamW + CosineAnnealingLR (keep, same as original)
  5. Label smoothing = 0.1 (NEW - reduces overconfidence, proven improvement)
  6. Gradient clipping (NEW - prevents loss spikes on class weight extremes)
  7. 60 epochs + patience=12 (more than original's 50+10)
  8. RandomErasing(p=0.1) (NEW - very mild, proven helpful)

Expected result: ~75-85% val accuracy (matches or beats original 77.70%)
"""

import os
import sys
import json
import time
import logging
import warnings
from pathlib import Path

# Silence all UserWarnings (especially from PIL / TiffImagePlugin on workers)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*EXIF.*")
warnings.filterwarnings("ignore", message=".*Truncated.*")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import EfficientNet_B3_Weights
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ─────────────────────────────────────────────────────────────
# Paths  (writes checkpoints to backend/classification_experiment/)
# ─────────────────────────────────────────────────────────────
EXP_DIR   = Path(__file__).resolve().parent
PROC_DIR  = EXP_DIR / "processed"
STATS_DIR = EXP_DIR / "stats"
LOG_DIR   = EXP_DIR / "training_logs"
CKPT_DIR  = EXP_DIR / "checkpoints"
LOG_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# Hyperparameters
# ─────────────────────────────────────────────────────────────
IMG_SIZE     = 300
BATCH_SIZE   = 16
EPOCHS       = 60         # was 50
LR           = 1e-4       # same as original
WEIGHT_DECAY = 1e-4       # same as original
PATIENCE     = 12         # was 10
LABEL_SMOOTH = 0.1        # NEW: reduces overconfidence
WORKERS      = min(4, os.cpu_count() or 1)
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Dataset: YOLO polygon → dominant-class single label
# ─────────────────────────────────────────────────────────────
def dominant_class_from_label(label_path: Path, num_classes: int) -> int:
    class_areas = [0.0] * num_classes
    try:
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls = int(parts[0])
                if cls >= num_classes:
                    continue
                coords = list(map(float, parts[1:]))
                xs = coords[0::2]
                ys = coords[1::2]
                if len(xs) < 2:
                    class_areas[cls] += 1.0
                    continue
                n = len(xs)
                area = abs(sum(
                    xs[i] * ys[(i+1) % n] - xs[(i+1) % n] * ys[i]
                    for i in range(n)
                )) / 2.0
                class_areas[cls] += area
    except Exception:
        pass
    return int(np.argmax(class_areas))


class YOLOClassificationDataset(Dataset):
    def __init__(self, dataset_root: Path, split: str, num_classes: int,
                 transform=None):
        self.img_dir = dataset_root / split / "images"
        self.lbl_dir = dataset_root / split / "labels"
        self.num_classes = num_classes
        self.transform = transform
        self.samples = []

        for img_file in sorted(self.img_dir.iterdir()):
            if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            lbl_file = self.lbl_dir / (img_file.stem + ".txt")
            if not lbl_file.exists():
                continue
            lbl = dominant_class_from_label(lbl_file, num_classes)
            self.samples.append((img_file, lbl))

        log.info(f"  [{split}] {len(self.samples)} samples loaded from {dataset_root.name}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ─────────────────────────────────────────────────────────────
# Transforms — same as original + mild RandomErasing
# ─────────────────────────────────────────────────────────────
TRAIN_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomRotation(degrees=15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),   # very mild cutout
])

EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────────────────────
def build_efficientnet_b3(num_classes: int) -> nn.Module:
    model = models.efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


# ─────────────────────────────────────────────────────────────
# Training helpers
# ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # NEW
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct    += (out.argmax(dim=1) == labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out  = model(imgs)
            loss = criterion(out, labels)
            total_loss += loss.item() * imgs.size(0)
            correct    += (out.argmax(dim=1) == labels).sum().item()
            total      += imgs.size(0)
    return total_loss / total, correct / total


# ─────────────────────────────────────────────────────────────
# Train one model — all layers from epoch 1 (no frozen stage)
# ─────────────────────────────────────────────────────────────
def train_model(tag: str, unified: list):
    dataset_root = PROC_DIR / tag
    num_classes  = len(unified)
    log.info(f"\n{'='*60}")
    log.info(f"  Training Model: {tag.upper()}  ({num_classes} classes)")
    log.info(f"  Device: {DEVICE}  |  Batch: {BATCH_SIZE}  |  Epochs: {EPOCHS}")
    log.info(f"{'='*60}")

    train_ds = YOLOClassificationDataset(dataset_root, "train", num_classes, TRAIN_TF)
    val_ds   = YOLOClassificationDataset(dataset_root, "valid", num_classes, EVAL_TF)

    label_counts = [0] * num_classes
    for _, lbl in train_ds.samples:
        label_counts[lbl] += 1
    label_counts = [max(1, c) for c in label_counts]

    # Calculate square-root class weights for sample balancing (WeightedRandomSampler)
    # This samples rare classes more frequently to prevent dominant class bias,
    # but uses square-root scaling to avoid extreme overfitting on 1-sample classes.
    sample_weights = [1.0 / np.sqrt(label_counts[lbl]) for _, lbl in train_ds.samples]
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    log.info(f"  Using WeightedRandomSampler (square-root class frequencies)")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=WORKERS, pin_memory=(DEVICE.type == "cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=WORKERS, pin_memory=(DEVICE.type == "cuda"))

    model     = build_efficientnet_b3(num_classes).to(DEVICE)
    # Standard CrossEntropyLoss with label smoothing (sampler balances the gradient updates)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val_acc   = 0.0
    best_ckpt_path = CKPT_DIR / f"best_{tag}.pt"
    resume_ckpt_path = CKPT_DIR / f"checkpoint_{tag}.pt"
    no_improve     = 0
    epoch_logs     = []
    start_epoch    = 1
    t_start        = time.time()

    # Load existing checkpoint if it exists
    if resume_ckpt_path.exists():
        log.info(f"  Found existing checkpoint for {tag}. Resuming training...")
        try:
            # 🛡️ Sentinel: Security fix - Enforce weights_only=True to prevent arbitrary code execution
            checkpoint = torch.load(resume_ckpt_path, map_location=DEVICE, weights_only=True)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            best_val_acc = checkpoint["best_val_acc"]
            no_improve = checkpoint["no_improve"]
            epoch_logs = checkpoint["epoch_logs"]
            log.info(f"  Resumed successfully from epoch {start_epoch} (best val accuracy: {best_val_acc*100:.2f}%)")
        except Exception as e:
            log.warning(f"  Failed to load checkpoint: {e}. Starting from scratch.")

    for epoch in range(start_epoch, EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()
        elapsed = time.time() - t0

        log.info(f"  Epoch {epoch:3d}/{EPOCHS} | "
                 f"Train Loss {tr_loss:.4f} Acc {tr_acc*100:.2f}% | "
                 f"Val Loss {vl_loss:.4f} Acc {vl_acc*100:.2f}% | {elapsed:.1f}s")

        epoch_logs.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 5), "train_acc": round(tr_acc, 5),
            "val_loss":   round(vl_loss, 5), "val_acc":   round(vl_acc, 5),
        })

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), best_ckpt_path)
            no_improve = 0
            log.info(f"    ✓ New best checkpoint saved (val_acc={vl_acc*100:.2f}%)")
        else:
            no_improve += 1

        # Save resume checkpoint at the end of each epoch
        try:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "no_improve": no_improve,
                "epoch_logs": epoch_logs,
            }, resume_ckpt_path)
        except Exception as e:
            log.warning(f"  Failed to save resume checkpoint: {e}")

        if no_improve >= PATIENCE:
            log.info(f"  Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
            break

    # Training completed successfully or early-stopped. Remove the resume checkpoint.
    if resume_ckpt_path.exists():
        try:
            resume_ckpt_path.unlink()
            log.info(f"  Removed temporary checkpoint {resume_ckpt_path.name}")
        except Exception as e:
            log.warning(f"  Failed to remove temporary checkpoint: {e}")

    total_time = time.time() - t_start
    log_data = {
        "model": tag, "architecture": "EfficientNet-B3",
        "num_classes": num_classes, "img_size": IMG_SIZE, "batch_size": BATCH_SIZE,
        "epochs_run": len(epoch_logs), "epochs_max": EPOCHS,
        "learning_rate": LR, "weight_decay": WEIGHT_DECAY,
        "optimizer": "AdamW", "scheduler": "CosineAnnealingLR",
        "label_smoothing": LABEL_SMOOTH, "early_stopping_patience": PATIENCE,
        "best_val_acc": round(best_val_acc, 5),
        "total_training_seconds": round(total_time, 1),
        "hardware": str(DEVICE), "checkpoint_path": str(best_ckpt_path),
        "epoch_logs": epoch_logs,
    }
    with open(LOG_DIR / f"training_{tag}.json", "w") as f:
        json.dump(log_data, f, indent=2)
    log.info(f"\n  Saved training log → {LOG_DIR / f'training_{tag}.json'}")
    log.info(f"  Best Val Accuracy: {best_val_acc*100:.2f}%")
    log.info(f"  Total training time: {total_time/60:.1f} min")
    return log_data


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    with open(STATS_DIR / "unified_classes.json") as f:
        mapping = json.load(f)
    unified = mapping["classes"]

    log.info(f"Loaded {len(unified)} unified classes  |  Device: {DEVICE}")
    log.info("Strategy: ALL layers from epoch 1 | WeightedRandomSampler (sqrt) + CE + label_smooth | gradient_clip")

    all_logs = {}
    for tag in ["surveyor", "google", "combined"]:
        all_logs[tag] = train_model(tag, unified)

    print("\n" + "=" * 60)
    print("  Training Summary")
    print("=" * 60)
    for tag, d in all_logs.items():
        print(f"  {tag:10s} | Epochs: {d['epochs_run']:3d} | "
              f"Best Val Acc: {d['best_val_acc']*100:.2f}% | "
              f"Time: {d['total_training_seconds']/60:.1f} min")

    with open(LOG_DIR / "training_summary.json", "w") as f:
        json.dump(all_logs, f, indent=2)
    print("\n✅  Retraining complete.")


if __name__ == "__main__":
    main()
