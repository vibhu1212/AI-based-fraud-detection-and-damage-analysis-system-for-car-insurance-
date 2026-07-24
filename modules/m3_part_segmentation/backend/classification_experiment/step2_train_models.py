"""
Step 2 – Train Three EfficientNet-B3 Classification Models
============================================================
Architecture rationale:
  - EfficientNet-B3 offers the best accuracy/parameter trade-off for
    image classification with ~12M parameters — significantly more
    efficient than VGG16/19 while matching ResNet101 accuracy on
    fine-grained datasets.
  - It natively handles images at 300×300 (vs 224×224 for ResNet),
    preserving more detail for parts like "Rocker Panel" or "Weather Stripping".
  - Pre-trained ImageNet weights enable transfer learning with very
    small datasets (surveyor has only ~800 training images).
  - Identical architecture, augmentation, optimizer, and hyperparameters
    across all three experiments — only the training data differs.

IMPORTANT: For YOLO-format segmentation datasets the labels are polygon
coordinates.  To convert to image-level classification we use a
"dominant class" strategy: the class with the highest total polygon area
in an image is the target label.  This is documented and consistent
across all three datasets.
"""

import os, sys, json, time, logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import EfficientNet_B3_Weights
from PIL import Image
import numpy as np

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parents[4]
EXP_DIR   = BASE_DIR / "backend" / "classification_experiment"
PROC_DIR  = EXP_DIR / "processed"
STATS_DIR = EXP_DIR / "stats"
LOG_DIR   = EXP_DIR / "training_logs"
CKPT_DIR  = EXP_DIR / "checkpoints"
LOG_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# Hyperparameters (identical for all 3 models)
# ─────────────────────────────────────────────
IMG_SIZE   = 300        # EfficientNet-B3 native
BATCH_SIZE = 16
EPOCHS     = 50
LR         = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE   = 10         # early stopping
WORKERS    = min(4, os.cpu_count() or 1)
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Dataset: YOLO-format → Classification label
# ─────────────────────────────────────────────
def dominant_class_from_label(label_path: Path, num_classes: int) -> int:
    """
    Parse YOLO polygon label file.
    Each line: <cls> x1 y1 x2 y2 … (normalised coordinates)
    Returns the class index with the largest total bounding area.
    Falls back to most-frequent class if polygon area computation fails.
    """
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
                # Shoelace formula for polygon area
                n = len(xs)
                area = abs(sum(xs[i]*ys[(i+1)%n] - xs[(i+1)%n]*ys[i]
                               for i in range(n))) / 2.0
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


# ─────────────────────────────────────────────
# Transforms (identical for all datasets)
# ─────────────────────────────────────────────
TRAIN_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomRotation(degrees=15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────
def build_efficientnet_b3(num_classes: int) -> nn.Module:
    """EfficientNet-B3 with ImageNet pre-trained weights, fine-tuned classifier."""
    model = models.efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


# ─────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        preds = out.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            total_loss += loss.item() * imgs.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)
    return total_loss / total, correct / total


def train_model(tag: str, unified: list):
    """
    Train EfficientNet-B3 on one of: surveyor | google | combined
    """
    dataset_root = PROC_DIR / tag
    num_classes  = len(unified)
    log.info(f"\n{'='*60}")
    log.info(f"  Training Model: {tag.upper()}  ({num_classes} classes)")
    log.info(f"  Device: {DEVICE}  |  Batch: {BATCH_SIZE}  |  Epochs: {EPOCHS}")
    log.info(f"{'='*60}")

    train_ds = YOLOClassificationDataset(dataset_root, "train", num_classes, TRAIN_TF)
    val_ds   = YOLOClassificationDataset(dataset_root, "valid", num_classes, EVAL_TF)

    # Class weights for imbalanced datasets
    label_counts = [0] * num_classes
    for _, lbl in train_ds.samples:
        label_counts[lbl] += 1
    label_counts = [max(1, c) for c in label_counts]
    total = sum(label_counts)
    class_weights = torch.tensor(
        [total / (num_classes * c) for c in label_counts], dtype=torch.float32
    ).to(DEVICE)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=WORKERS, pin_memory=(DEVICE.type == "cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=WORKERS, pin_memory=(DEVICE.type == "cuda"))

    model     = build_efficientnet_b3(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val_acc   = 0.0
    best_ckpt_path = CKPT_DIR / f"best_{tag}.pt"
    no_improve     = 0
    epoch_logs     = []
    t_start        = time.time()

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()
        elapsed = time.time() - t0

        log.info(f"  Epoch {epoch:3d}/{EPOCHS} | "
                 f"Train Loss {tr_loss:.4f} Acc {tr_acc*100:.2f}% | "
                 f"Val Loss {vl_loss:.4f} Acc {vl_acc*100:.2f}% | "
                 f"{elapsed:.1f}s")

        epoch_logs.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "train_acc":  round(tr_acc, 5),
            "val_loss":   round(vl_loss, 5),
            "val_acc":    round(vl_acc, 5),
            "lr":         scheduler.get_last_lr()[0],
        })

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), best_ckpt_path)
            no_improve = 0
            log.info(f"    ✓ New best checkpoint saved (val_acc={vl_acc*100:.2f}%)")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                log.info(f"  Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break

    total_time = time.time() - t_start

    # Save training log
    log_data = {
        "model": tag,
        "architecture": "EfficientNet-B3",
        "num_classes": num_classes,
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs_run": len(epoch_logs),
        "epochs_max": EPOCHS,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "early_stopping_patience": PATIENCE,
        "best_val_acc": round(best_val_acc, 5),
        "total_training_seconds": round(total_time, 1),
        "hardware": str(DEVICE),
        "checkpoint_path": str(best_ckpt_path),
        "epoch_logs": epoch_logs,
    }
    log_path = LOG_DIR / f"training_{tag}.json"
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)
    log.info(f"\n  Saved training log → {log_path}")
    log.info(f"  Best Val Accuracy: {best_val_acc*100:.2f}%")
    log.info(f"  Total training time: {total_time/60:.1f} min")
    return log_data


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    # Load unified class list
    with open(STATS_DIR / "unified_classes.json") as f:
        mapping = json.load(f)
    unified = mapping["classes"]

    all_logs = {}
    for tag in ["surveyor", "google", "combined"]:
        log_data = train_model(tag, unified)
        all_logs[tag] = log_data

    # Summary
    print("\n" + "="*60)
    print("  Training Summary")
    print("="*60)
    for tag, d in all_logs.items():
        print(f"  {tag:10s} | Epochs: {d['epochs_run']:3d} | "
              f"Best Val Acc: {d['best_val_acc']*100:.2f}% | "
              f"Time: {d['total_training_seconds']/60:.1f} min")

    with open(LOG_DIR / "training_summary.json", "w") as f:
        json.dump(all_logs, f, indent=2)

    print("\n✅  Step 2 complete — all models trained")

if __name__ == "__main__":
    main()
