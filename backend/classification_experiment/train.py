"""
Multi-Label Classification: EfficientNet-B3 for Car Part Detection
===================================================================
ROOT CAUSE: 75-82% of images have MULTIPLE annotated parts.
Forcing single-label = model learns WRONG labels = low F1.

FIX: True multi-label classification with sigmoid + BCE loss.
"""

import os
import json
import time
import shutil
import logging
import warnings
from pathlib import Path
from collections import Counter, defaultdict

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*EXIF.*")
warnings.filterwarnings("ignore", message=".*Truncated.*")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import EfficientNet_B3_Weights
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

EXP_DIR = Path(__file__).resolve().parent
PROC_DIR = EXP_DIR / "processed"
STATS_DIR = EXP_DIR / "stats"
LOG_DIR = EXP_DIR / "training_logs"
CKPT_DIR = EXP_DIR / "checkpoints"
LOG_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
STATS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 300
BATCH_SIZE = 12
EPOCHS = 80
LR = 3e-4
WEIGHT_DECAY = 1e-3
PATIENCE = 15
POS_WEIGHT_SCALE = 2.0
WORKERS = min(4, os.cpu_count() or 1)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)

CLASS_MERGE_MAP = {
    "AC Condenser": "Radiator System",
    "Radiator": "Radiator System",
    "Radiator fan": "Radiator System",
    "Cooling Fan Assembly": "Radiator System",
    "CV Axle Joint": "Suspension System",
    "Front Control Arm": "Suspension System",
    "Shock Absorber Strut": "Suspension System",
    "Dashboard Airbag": "Airbag System",
    "Steering Wheel Airbag": "Airbag System",
    "Exhaust Muffler": "Exhaust System",
    "Catalytic Converter": "Exhaust System",
    "Warning Triangle Holder": "Misc Interior",
    "Weather Stripping": "Misc Interior",
    "Rocker Panel Running Board": "Misc Exterior",
    "Ultrasonic Parking Sensors": "Misc Exterior",
    "Plug in Hybrid Electric Vehicle": "Misc Exterior",
    "Roof": "Roof Panel",
    "Oil Pan Sump": "Engine Components",
    "Engine Mounts": "Engine Components",
}

MERGED_CLASSES = sorted([
    "Alloy Wheel", "Windshield", "Headlight Assembly", "Side View Mirror",
    "Hood -Bonnet", "Window Glass- Side", "Door Handle", "Taillight Assembly",
    "Front Grille", "Front Door", "Front Bumper Cover", "Tailgate Boot Lid",
    "Rear Bumper Cover", "Rear Door", "Front Fender", "Quarter Panel - Rear Side",
    "B-Pillar - Between doors", "Radiator System", "Suspension System",
    "Airbag System", "Exhaust System", "Misc Interior", "Misc Exterior",
    "Roof Panel", "Engine Components",
])

CLASS_TO_IDX = {name: i for i, name in enumerate(MERGED_CLASSES)}
NUM_CLASSES = len(MERGED_CLASSES)


def coco_to_multilabel(coco_json_path, class_mapping, merged_classes):
    with open(coco_json_path) as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}
    categories = {c["id"]: c["name"] for c in coco["categories"]}

    ann_by_img = defaultdict(list)
    for ann in coco["annotations"]:
        ann_by_img[ann["image_id"]].append(ann)

    results = []
    for img_id, img_info in images.items():
        file_name = img_info["file_name"]
        img_path = coco_json_path.parent / file_name
        if not img_path.exists():
            continue

        anns = ann_by_img.get(img_id, [])
        if not anns:
            continue

        try:
            with Image.open(img_path) as pil_img:
                w, h = pil_img.size
        except Exception:
            continue

        multi_label = set()
        for ann in anns:
            raw_name = categories.get(ann["category_id"], "")
            merged_name = class_mapping.get(raw_name, raw_name)
            if merged_name in merged_classes:
                idx = merged_classes.index(merged_name)
                multi_label.add(idx)

        if not multi_label:
            continue

        results.append({
            "img_path": str(img_path),
            "labels": sorted(multi_label),
            "width": w,
            "height": h,
        })

    return results


def save_multilabel_yolo(results, output_img_dir, output_lbl_dir):
    output_img_dir.mkdir(parents=True, exist_ok=True)
    output_lbl_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for r in results:
        img_path = Path(r["img_path"])
        shutil.copy2(img_path, output_img_dir / img_path.name)

        lbl_path = output_lbl_dir / (img_path.stem + ".txt")
        with open(lbl_path, "w") as f:
            for label_idx in r["labels"]:
                f.write(f"{label_idx}\n")

        saved += 1
    return saved


class MultiLabelDataset(Dataset):
    def __init__(self, dataset_root, split, num_classes, transform=None):
        self.img_dir = dataset_root / split / "images"
        self.lbl_dir = dataset_root / split / "labels"
        self.num_classes = num_classes
        self.transform = transform
        self.samples = []

        if not self.img_dir.exists():
            return

        for img_file in sorted(self.img_dir.iterdir()):
            if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            lbl_file = self.lbl_dir / (img_file.stem + ".txt")
            if not lbl_file.exists():
                continue

            labels = set()
            try:
                with open(lbl_file) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            idx = int(line.split()[0])
                            if idx < num_classes:
                                labels.add(idx)
            except Exception:
                continue

            if labels:
                self.samples.append((img_file, labels))

        log.info(f"  [{split}] {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, labels = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        target = torch.zeros(self.num_classes)
        for l in labels:
            target[l] = 1.0
        return img, target


class MultiLabelFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, inputs, targets):
        bce = F.binary_cross_entropy_with_logits(
            inputs, targets, pos_weight=self.pos_weight, reduction='none'
        )
        pt = torch.exp(-bce)
        focal = (1 - pt) ** self.gamma * bce
        return focal.mean()


def cutmix_data(x, y, alpha=1.0):
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    lam = np.random.beta(alpha, alpha)
    W, H = x.size(2), x.size(3)
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    x_mixed = x.clone()
    x_mixed[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    return x_mixed, y, y[index], lam


TRAIN_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomRotation(degrees=15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
])

EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_model(num_classes):
    model = models.efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for imgs, targets in loader:
        imgs, targets = imgs.to(device), targets.to(device)

        r = np.random.rand()
        if r < 0.5:
            idx = torch.randperm(imgs.size(0)).to(device)
            lam = np.random.beta(1.0, 1.0)
            W, H = imgs.size(2), imgs.size(3)
            cut_rat = np.sqrt(1.0 - lam)
            cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
            cx, cy = np.random.randint(W), np.random.randint(H)
            bbx1, bby1 = np.clip(cx - cut_w // 2, 0, W), np.clip(cy - cut_h // 2, 0, H)
            bbx2, bby2 = np.clip(cx + cut_w // 2, 0, W), np.clip(cy + cut_h // 2, 0, H)
            imgs_mixed = imgs.clone()
            imgs_mixed[:, :, bbx1:bbx2, bby1:bby2] = imgs[idx, :, bbx1:bbx2, bby1:bby2]
            actual_lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
            targets_mixed = actual_lam * targets + (1 - actual_lam) * targets[idx]
            imgs, targets = imgs_mixed, targets_mixed

        with torch.autocast(device_type='cuda', enabled=True):
            out = model(imgs)
            loss = criterion(out, targets)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * imgs.size(0)
        total_samples += imgs.size(0)

    return total_loss / total_samples


def evaluate(model, loader, threshold=0.5):
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(DEVICE)
            with torch.autocast(device_type='cuda', enabled=True):
                out = model(imgs)
            probs = torch.sigmoid(out).cpu()
            preds = (probs >= threshold).float()
            all_preds.append(preds)
            all_targets.append(targets)

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    per_class_tp = (all_preds * all_targets).sum(dim=0)
    per_class_fp = (all_preds * (1 - all_targets)).sum(dim=0)
    per_class_fn = ((1 - all_preds) * all_targets).sum(dim=0)

    precision = per_class_tp / (per_class_tp + per_class_fp + 1e-8)
    recall = per_class_tp / (per_class_tp + per_class_fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    exact_match = ((all_preds == all_targets).all(dim=1)).float().mean().item()
    sample_f1 = f1.mean().item()
    macro_f1 = f1.mean().item()

    hamming = (all_preds != all_targets).float().mean().item()

    return {
        "macro_f1": macro_f1,
        "sample_f1": sample_f1,
        "exact_match": exact_match,
        "hamming_loss": hamming,
        "per_class_f1": f1.numpy(),
        "per_class_precision": precision.numpy(),
        "per_class_recall": recall.numpy(),
    }


def compute_pos_weights(dataset_root, split, num_classes):
    lbl_dir = dataset_root / split / "labels"
    if not lbl_dir.exists():
        return torch.ones(num_classes)

    counts = np.zeros(num_classes)
    total = 0
    for lbl_file in lbl_dir.glob("*.txt"):
        try:
            with open(lbl_file) as f:
                for line in f:
                    idx = int(line.strip().split()[0])
                    if idx < num_classes:
                        counts[idx] += 1
            total += 1
        except Exception:
            pass

    pos_freq = counts / max(total, 1)
    neg_freq = 1.0 - pos_freq
    pos_freq = np.clip(pos_freq, 0.01, 0.99)
    neg_freq = np.clip(neg_freq, 0.01, 0.99)
    weights = neg_freq / pos_freq
    weights = np.clip(weights, 1.0, 10.0)

    return torch.FloatTensor(weights)


def prepare_data():
    log.info("Preparing multi-label datasets...")

    DATASET1 = Path("/home/kartikay/Desktop/car detection/My First Project 2.v1i.coco")
    DATASET2 = Path("/home/kartikay/Desktop/car detection/My First Project.v1i.coco")

    for tag, coco_dir in [("surveyor", DATASET1), ("google", DATASET2)]:
        log.info(f"\n  Processing {tag}...")
        for split in ["train", "valid", "test"]:
            coco_json = coco_dir / split / "_annotations.coco.json"
            out_dir = PROC_DIR / tag / split
            img_dir = out_dir / "images"
            lbl_dir = out_dir / "labels"

            if img_dir.exists() and lbl_dir.exists():
                n = len(list(img_dir.glob("*")))
                if n > 0:
                    log.info(f"    {split}: already has {n} images")
                    continue

            results = coco_to_multilabel(coco_json, CLASS_MERGE_MAP, MERGED_CLASSES)
            saved = save_multilabel_yolo(results, img_dir, lbl_dir)
            log.info(f"    {split}: saved {saved} multi-label images")

    log.info("\n  Creating combined dataset...")
    for split in ["train", "valid", "test"]:
        comb_dir = PROC_DIR / "combined" / split
        comb_img = comb_dir / "images"
        comb_lbl = comb_dir / "labels"
        comb_img.mkdir(parents=True, exist_ok=True)
        comb_lbl.mkdir(parents=True, exist_ok=True)

        if len(list(comb_img.glob("*"))) > 0:
            log.info(f"    {split}: already exists")
            continue

        for src_tag in ["surveyor", "google"]:
            src_img = PROC_DIR / src_tag / split / "images"
            src_lbl = PROC_DIR / src_tag / split / "labels"
            if not src_img.exists():
                continue

            for img_file in src_img.glob("*"):
                shutil.copy2(img_file, comb_img / f"{src_tag}_{img_file.name}")
                src_lbl_file = src_lbl / (img_file.stem + ".txt")
                if src_lbl_file.exists():
                    shutil.copy2(src_lbl_file, comb_lbl / f"{src_tag}_{img_file.stem}.txt")

        n = len(list(comb_img.glob("*")))
        log.info(f"    {split}: {n} combined images")


def train_model(tag):
    dataset_root = PROC_DIR / tag

    log.info(f"\n{'='*60}")
    log.info(f"  Training: {tag.upper()} ({NUM_CLASSES} classes, multi-label)")
    log.info(f"  Device: {DEVICE} | Batch: {BATCH_SIZE} | Epochs: {EPOCHS}")
    log.info(f"{'='*60}")

    train_ds = MultiLabelDataset(dataset_root, "train", NUM_CLASSES, TRAIN_TF)
    val_ds = MultiLabelDataset(dataset_root, "valid", NUM_CLASSES, EVAL_TF)

    if len(train_ds) == 0:
        log.error(f"  No training data!")
        return None

    pos_weights = compute_pos_weights(dataset_root, "train", NUM_CLASSES).to(DEVICE)
    pos_weights = pos_weights * POS_WEIGHT_SCALE

    log.info(f"  Pos weights range: [{pos_weights.min():.2f}, {pos_weights.max():.2f}]")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=WORKERS, pin_memory=True)

    model = build_model(NUM_CLASSES).to(DEVICE)
    criterion = MultiLabelFocalLoss(gamma=2.0, pos_weight=pos_weights)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    warmup_epochs = 5
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - warmup_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda')

    best_f1 = 0.0
    best_ckpt = CKPT_DIR / f"best_{tag}.pt"
    resume_path = CKPT_DIR / f"checkpoint_{tag}.pt"
    no_improve = 0
    epoch_logs = []
    start_epoch = 1
    t_start = time.time()

    if resume_path.exists():
        try:
            ckpt = torch.load(resume_path, map_location=DEVICE)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            best_f1 = ckpt["best_f1"]
            no_improve = ckpt["no_improve"]
            epoch_logs = ckpt["epoch_logs"]
            log.info(f"  Resumed from epoch {start_epoch} (best F1={best_f1:.4f})")
        except Exception as e:
            log.warning(f"  Checkpoint error: {e}")

    for epoch in range(start_epoch, EPOCHS + 1):
        t0 = time.time()

        if epoch <= warmup_epochs:
            for pg in optimizer.param_groups:
                pg['lr'] = LR * (epoch / warmup_epochs)

        tr_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE, scaler)

        if epoch > warmup_epochs:
            scheduler.step()

        metrics = evaluate(model, val_loader, threshold=0.5)
        elapsed = time.time() - t0

        log.info(f"  Epoch {epoch:3d}/{EPOCHS} | "
                 f"Loss {tr_loss:.4f} | "
                 f"F1 {metrics['macro_f1']:.4f} | "
                 f"Exact {metrics['exact_match']:.4f} | "
                 f"Hamming {metrics['hamming_loss']:.4f} | {elapsed:.1f}s")

        epoch_logs.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "val_f1": round(metrics["macro_f1"], 5),
            "val_exact_match": round(metrics["exact_match"], 5),
            "val_hamming": round(metrics["hamming_loss"], 5),
        })

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save(model.state_dict(), best_ckpt)
            no_improve = 0
            log.info(f"    ✓ New best F1={best_f1:.4f}")
        else:
            no_improve += 1

        try:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_f1": best_f1,
                "no_improve": no_improve,
                "epoch_logs": epoch_logs,
            }, resume_path)
        except Exception:
            pass

        if no_improve >= PATIENCE:
            log.info(f"  Early stopping at epoch {epoch}")
            break

    if resume_path.exists():
        try:
            resume_path.unlink()
        except:
            pass

    total_time = time.time() - t_start

    log_data = {
        "model": tag,
        "num_classes": NUM_CLASSES,
        "merged_classes": MERGED_CLASSES,
        "best_f1": round(best_f1, 5),
        "epochs_run": len(epoch_logs),
        "total_time_min": round(total_time / 60, 1),
        "epoch_logs": epoch_logs,
    }

    with open(LOG_DIR / f"training_{tag}.json", "w") as f:
        json.dump(log_data, f, indent=2)

    log.info(f"  Best F1: {best_f1:.4f} | Time: {total_time/60:.1f} min")
    return log_data


def main():
    log.info(f"Multi-label classification: {NUM_CLASSES} classes")
    log.info(f"Classes: {MERGED_CLASSES}")

    prepare_data()

    all_logs = {}
    for tag in ["surveyor", "google", "combined"]:
        all_logs[tag] = train_model(tag)

    print("\n" + "=" * 60)
    print("  Training Summary")
    print("=" * 60)
    for tag, d in all_logs.items():
        if d:
            print(f"  {tag:10s} | Epochs: {d['epochs_run']:3d} | "
                  f"Best F1: {d['best_f1']:.4f} | "
                  f"Time: {d['total_time_min']:.1f} min")

    with open(LOG_DIR / "training_summary.json", "w") as f:
        json.dump(all_logs, f, indent=2)

    with open(STATS_DIR / "merged_classes.json", "w") as f:
        json.dump({
            "classes": MERGED_CLASSES,
            "class_to_idx": CLASS_TO_IDX,
            "num_classes": NUM_CLASSES,
            "merge_map": CLASS_MERGE_MAP,
        }, f, indent=2)

    print("\n✅ Training complete!")


if __name__ == "__main__":
    main()
