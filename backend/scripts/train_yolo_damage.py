#!/usr/bin/env python3
"""
Damage Detection Model Training Script
Trains YOLO11m on merged 42-class damage detection dataset.

Dataset: backend/datasets/prepared/damage_detection/data.yaml
  - 15,016 train images / 4,290 val images / 2,146 test images
  - 42 classes: dent, scratch, crack, glass damage, paint damage, etc.

Target: mAP50 >= 0.75 on validation set
"""

import os
from pathlib import Path
from ultralytics import YOLO
import torch

# ── Configuration ────────────────────────────────────────────────────────────
DATA_YAML    = "backend/datasets/prepared/damage_detection/data.yaml"
MODEL_SIZE   = "yolo11m.pt"   # Medium model: best speed/accuracy tradeoff
EPOCHS       = 100
# Batch=8 provides significantly more stable gradients than batch=1.
# On RTX 3050 (6 GB) YOLO11m at 640px fits at batch=8 with disk cache.
BATCH_SIZE   = 8
IMG_SIZE     = 640
DEVICE       = 0 if torch.cuda.is_available() else "cpu"
PROJECT      = "backend/runs/damage_detection"
NAME         = "yolo11m_damage_v1"

# Hyperparameters
OPTIMIZER    = "AdamW"
LR0          = 0.001
LRF          = 0.01   # Final LR = LR0 * LRF (cosine decay)
WARMUP_EPOCHS = 3
WEIGHT_DECAY = 0.0005
PATIENCE     = 20
SAVE_PERIOD  = 5
WORKERS      = 0      # 0 = avoid multiprocessing paging issues on Windows/Linux

# ── Helpers ──────────────────────────────────────────────────────────────────

def find_latest_checkpoint(project_dir: Path) -> Path | None:
    """Return the most-recently-modified last.pt across ALL run subdirs."""
    candidates = sorted(
        project_dir.glob("*/weights/last.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def main():
    print("=" * 60)
    print("🔧 Damage Detection Model Training (42 classes)")
    print("=" * 60)

    # GPU check
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / 1e9
        print(f"✅ GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)")
        # Downgrade batch size if < 5 GB
        global BATCH_SIZE
        if vram_gb < 5.0:
            BATCH_SIZE = 4
            print(f"⚠️  Low VRAM detected — reducing batch size to {BATCH_SIZE}")
    else:
        print("⚠️  No GPU — using CPU (will be very slow)")

    # Data check
    data_path = Path(DATA_YAML)
    if not data_path.exists():
        print(f"❌ Data file not found: {DATA_YAML}")
        return
    print(f"✅ Dataset: {DATA_YAML}")
    print(f"   42 damage classes, ~15k train / ~4.3k val images")

    # Load base model
    print(f"\n📦 Loading base model: {MODEL_SIZE}")
    model = YOLO(MODEL_SIZE)

    # Check for existing checkpoint to resume
    runs_dir = Path(PROJECT)
    resume_path = find_latest_checkpoint(runs_dir)

    if resume_path:
        print(f"\n🔄 RESUMING from checkpoint: {resume_path}")
        model = YOLO(str(resume_path))
        results = model.train(resume=True)
    else:
        print(f"\n🚀 Starting fresh training...")
        print(f"   Epochs:       {EPOCHS}")
        print(f"   Batch size:   {BATCH_SIZE}")
        print(f"   Image size:   {IMG_SIZE}")
        print(f"   Device:       {DEVICE}")
        print(f"   Optimizer:    {OPTIMIZER}  LR={LR0}")

        results = model.train(
            data=str(data_path),
            epochs=EPOCHS,
            batch=BATCH_SIZE,
            imgsz=IMG_SIZE,
            device=DEVICE,
            project=PROJECT,
            name=NAME,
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
            cache="disk",           # Disk cache prevents RAM OOM
            # ── Augmentation pipeline ──────────────────────────────────
            # Colour augmentation: important for diverse lighting in
            # Indian road photos (harsh sun, shadows, night shots)
            hsv_h=0.015,            # Hue variation
            hsv_s=0.7,              # Saturation variation
            hsv_v=0.4,              # Value (brightness) variation
            # Geometric augmentation
            degrees=5.0,            # Small rotation (dashboard angle)
            translate=0.1,
            scale=0.5,              # Scale jitter for close-up vs far shots
            shear=2.0,
            perspective=0.0005,
            flipud=0.0,             # Vehicles are not upside-down
            fliplr=0.5,             # Left-right flip (works for car damage)
            # Advanced augmentation
            mosaic=1.0,             # Mosaic: critical for multi-damage scenes
            mixup=0.1,              # Light mixup for boundary generalisation
            copy_paste=0.1,         # Copy-paste for rare class augmentation
            auto_augment="randaugment",  # Auto policy on top
            erasing=0.4,            # Random erasing for occlusion robustness
        )

    print("\n✅ Training complete!")
    print(f"   Best weights: {PROJECT}/{NAME}/weights/best.pt")

    # Validation
    print("\n📊 Running validation on best weights...")
    best_ckpt = Path(PROJECT) / NAME / "weights" / "best.pt"
    if best_ckpt.exists():
        best_model = YOLO(str(best_ckpt))
        metrics = best_model.val(data=str(data_path), verbose=True)
        print(f"\n📈 Validation Metrics:")
        print(f"   mAP50:      {metrics.box.map50:.4f}  (target ≥ 0.75)")
        print(f"   mAP50-95:   {metrics.box.map:.4f}")
        print(f"   Precision:  {metrics.box.mp:.4f}")
        print(f"   Recall:     {metrics.box.mr:.4f}")
        if metrics.box.map50 >= 0.75:
            print(f"\n🎯 Target achieved! mAP50 = {metrics.box.map50:.4f}")
        else:
            print(f"\n⚠️  Target not met. Consider more epochs or data.")

    # Copy best model to models directory
    out_path = Path("backend/models/yolo11m_damage_detection.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if best_ckpt.exists():
        import shutil
        shutil.copy2(best_ckpt, out_path)
        print(f"\n✅ Production model saved to: {out_path}")
    else:
        print(f"\n⚠️  best.pt not found at expected path: {best_ckpt}")
        # Fallback: find any best.pt
        fallback = find_latest_checkpoint(runs_dir)
        if fallback:
            shutil.copy2(fallback, out_path)
            print(f"   Used fallback: {fallback}")

    print("\n🎉 Damage detection training complete!")
    print("   Next: update damage_analyzer_enhanced.py to load this model")


if __name__ == "__main__":
    main()

