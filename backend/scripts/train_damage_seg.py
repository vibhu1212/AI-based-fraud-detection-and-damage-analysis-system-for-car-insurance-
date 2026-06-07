#!/usr/bin/env python3
"""
M4 — Damage Segmentation Training Script
Trains YOLO11m-seg on 7-class damage polygon dataset.

Dataset: backend/datasets/prepared/damage_seg/data.yaml
  - 14,898 train / 4,258 val images
  - 7 classes: broken-part, dent, light-damage, major-damage, paint-damage, scratch, windscreen-damage
  - Polygon segmentation masks (COCO-converted)

Target: mAP50 >= 0.60 on validation set (segmentation task is harder than detection)
"""
import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ultralytics import YOLO
import torch

# ── Configuration ────────────────────────────────────────────────────────────
DATA_YAML = str(Path("backend/datasets/prepared/damage_detection/data_seg.yaml").resolve())
MODEL_SIZE = "yolo11s-seg.pt"  # Small segmentation model (fits RTX 3050 6GB)
EPOCHS = 100
BATCH_SIZE = 2      # RTX 3050 6GB — limited VRAM for segmentation
IMG_SIZE = 480      # Reduced from 640 to fit in VRAM
DEVICE = 0 if torch.cuda.is_available() else "cpu"
PROJECT = str(Path("backend/runs/damage_segmentation").resolve())
NAME = "yolo11s_damage_seg_v1"

# Hyperparameters
OPTIMIZER = "AdamW"
LR0 = 0.001
LRF = 0.01
WARMUP_EPOCHS = 3
WEIGHT_DECAY = 0.0005
PATIENCE = 25
SAVE_PERIOD = 10
WORKERS = 0  # Avoid multiprocessing issues


def find_latest_checkpoint(project_dir: Path) -> Path | None:
    """Return most-recently-modified last.pt across all run subdirs."""
    candidates = sorted(
        project_dir.glob("*/weights/last.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def main():
    print("=" * 70)
    print("M4: DAMAGE SEGMENTATION TRAINING — YOLO11m-seg")
    print("=" * 70)

    # GPU check
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / 1e9
        print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB)")
        if vram_gb < 5.0:
            global BATCH_SIZE
            BATCH_SIZE = 2
            print(f"  Low VRAM — batch size reduced to {BATCH_SIZE}")
    else:
        print("No GPU — using CPU (will be very slow)")

    # Data check
    data_path = Path(DATA_YAML)
    if not data_path.exists():
        print(f"Data file not found: {DATA_YAML}")
        return
    print(f"Dataset: {DATA_YAML}")

    # Load base model
    print(f"\nLoading base model: {MODEL_SIZE}")
    model = YOLO(MODEL_SIZE)

    # Check for checkpoint to resume
    runs_dir = Path(PROJECT)
    resume_path = find_latest_checkpoint(runs_dir)

    if resume_path:
        print(f"\nResuming from: {resume_path}")
        model = YOLO(str(resume_path))
        results = model.train(resume=True)
    else:
        print(f"\nStarting fresh training:")
        print(f"  Epochs:     {EPOCHS}")
        print(f"  Batch size: {BATCH_SIZE}")
        print(f"  Image size: {IMG_SIZE}")
        print(f"  Device:     {DEVICE}")
        print(f"  Optimizer:  {OPTIMIZER}  LR={LR0}")

        results = model.train(
            data=str(data_path),
            epochs=EPOCHS,
            batch=BATCH_SIZE,
            imgsz=IMG_SIZE,
            device=DEVICE,
            project=PROJECT,
            name=NAME,
            exist_ok=True,
            optimizer=OPTIMIZER,
            lr0=LR0,
            lrf=LRF,
            warmup_epochs=WARMUP_EPOCHS,
            weight_decay=WEIGHT_DECAY,
            patience=PATIENCE,
            save_period=SAVE_PERIOD,
            workers=WORKERS,
            verbose=True,
            plots=True,
            cache=False,
            # ── Augmentation ──────────────────────────────────────
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=5.0,
            translate=0.1,
            scale=0.5,
            shear=2.0,
            perspective=0.0005,
            flipud=0.0,
            fliplr=0.5,
            mosaic=0.5,
            mixup=0.0,
            copy_paste=0.0,
            auto_augment=None,
            erasing=0.4,
            close_mosaic=15,
            # ── Segmentation-specific ────────────────────────────
            overlap_mask=True,
            mask_ratio=4,
        )

    print("\nTraining complete!")
    print(f"Best weights: {PROJECT}/{NAME}/weights/best.pt")

    # Validation
    best_ckpt = Path(PROJECT) / NAME / "weights" / "best.pt"
    if best_ckpt.exists():
        print("\nRunning validation on best weights...")
        best_model = YOLO(str(best_ckpt))
        metrics = best_model.val(data=str(data_path), verbose=True)
        print(f"\nValidation Metrics:")
        print(f"  mAP50 (box):    {metrics.box.map50:.4f}")
        print(f"  mAP50-95 (box): {metrics.box.map:.4f}")
        print(f"  Precision:      {metrics.box.mp:.4f}")
        print(f"  Recall:         {metrics.box.mr:.4f}")
        if hasattr(metrics, 'seg'):
            print(f"  mAP50 (seg):    {metrics.seg.map50:.4f}")
            print(f"  mAP50-95 (seg): {metrics.seg.map:.4f}")

    # Copy best model to production models directory
    out_path = Path("backend/models/yolo11s_damage_seg.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if best_ckpt.exists():
        import shutil
        shutil.copy2(best_ckpt, out_path)
        print(f"\nProduction model: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"\nbest.pt not found at: {best_ckpt}")

    print("\nDone!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train YOLO11m-seg for damage segmentation")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch", type=int, default=BATCH_SIZE)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.epochs != EPOCHS:
        EPOCHS = args.epochs
    if args.batch != BATCH_SIZE:
        BATCH_SIZE = args.batch

    main()
