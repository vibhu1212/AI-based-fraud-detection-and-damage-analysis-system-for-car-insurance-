#!/usr/bin/env python3
"""
M4 Damage Segmentation — Local Training Script
===============================================
GPU    : RTX 3050 (6 GB VRAM)
Model  : YOLO11l-seg  (large, best accuracy for available VRAM)
Dataset: 14,898 train / 4,258 val  — 7 damage classes (polygon masks)

Features
--------
* Full checkpoint resume — safe to Ctrl+C and restart anytime
* Gradient accumulation (effective batch 32 on 6 GB)
* AMP (automatic mixed precision) — cuts VRAM usage ~40%
* Advanced augmentation: mosaic, mixup, copy-paste, HSV, geometric
* Cosine LR schedule with warmup + final linear decay
* Real-time TensorBoard logging
* Auto saves best.pt + last.pt after every epoch
* Post-training export to ONNX + TorchScript for deployment

Usage
-----
  # First run (fresh training):
      python train_m4_local.py

  # Resume after interruption:
      python train_m4_local.py --resume

  # Override model size:
      python train_m4_local.py --model yolo11m-seg.pt --epochs 100

  # Dry run to check config:
      python train_m4_local.py --dry-run

  # Export best.pt only:
      python train_m4_local.py --export
"""

import argparse
import os
import sys
import json
import shutil
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR  = Path(__file__).resolve().parent
BACKEND     = SCRIPT_DIR.parent
ROOT        = BACKEND.parent
DATASET     = BACKEND / "datasets" / "prepared" / "damage_detection"
DATA_YAML   = DATASET / "data_seg.yaml"
RUNS_DIR    = BACKEND / "runs" / "damage_seg"
MODELS_DIR  = BACKEND / "models"

# ---------------------------------------------------------------------------
# Training Configuration
# ---------------------------------------------------------------------------
CONFIG = {
    # Model ---------------------------------------------------------------
    # yolo11l-seg: 27.7M params, 132.9 GFLOPs — fits 6GB with AMP + batch=4
    # Fallback: yolo11m-seg.pt (12M params) if you see OOM
    "model"           : "yolo11l-seg.pt",
    "run_name"        : "yolo11l_damage_seg_local",

    # Dataset -------------------------------------------------------------
    "data"            : str(DATA_YAML),
    "imgsz"           : 640,

    # Training schedule ---------------------------------------------------
    "epochs"          : 150,
    "patience"        : 30,   # Early stopping (epochs without improvement)

    # Memory / batch ------------------------------------------------------
    # RTX 3050 6 GB: batch=2 + nbs=32  ->  grad_accum=16x -> effective batch=32
    # multi_scale is disabled: with mosaic it creates 1280x1280 tiles -> OOM on 6 GB
    # Mosaic itself already provides scale diversity, so accuracy is not impacted.
    "batch"           : 2,
    "nbs"             : 32,

    # Optimizer -----------------------------------------------------------
    "optimizer"       : "AdamW",
    "lr0"             : 0.001,
    "lrf"             : 0.01,
    "momentum"        : 0.937,
    "weight_decay"    : 0.0005,
    "warmup_epochs"   : 5.0,
    "warmup_momentum" : 0.8,
    "warmup_bias_lr"  : 0.1,

    # Augmentation --------------------------------------------------------
    "hsv_h"           : 0.015,
    "hsv_s"           : 0.7,
    "hsv_v"           : 0.4,
    "degrees"         : 5.0,
    "translate"       : 0.1,
    "scale"           : 0.5,
    "shear"           : 2.0,
    "perspective"     : 0.0,
    "flipud"          : 0.05,
    "fliplr"          : 0.5,
    "mosaic"          : 1.0,   # Critical for generalization
    "mixup"           : 0.15,
    "copy_paste"      : 0.3,   # Excellent for segmentation tasks
    "erasing"         : 0.4,
    "crop_fraction"   : 1.0,

    # Loss weights --------------------------------------------------------
    "box"             : 7.5,
    "cls"             : 0.5,
    "dfl"             : 1.5,

    # Training flags ------------------------------------------------------
    "amp"             : True,   # ESSENTIAL on 6 GB — halves VRAM use
    "cache"           : False,  # Don't RAM-cache (saves 15+ GB)
    "workers"         : 8,
    "device"          : 0,
    "exist_ok"        : True,
    "save"            : True,
    "save_period"     : 1,      # Checkpoint every epoch
    "plots"           : True,
    "verbose"         : True,
    "seed"            : 42,
    "deterministic"   : False,
    "single_cls"      : False,
    "rect"            : False,  # Disabled — conflicts with mosaic
    "cos_lr"          : True,   # Cosine LR schedule
    "close_mosaic"    : 20,     # Disable mosaic last 20 epochs for convergence
    "overlap_mask"    : True,
    "mask_ratio"      : 4,
    "dropout"         : 0.0,
    "fraction"        : 1.0,
    "profile"         : False,
    "freeze"          : None,
    "multi_scale"     : False,  # DISABLED: causes OOM on 6 GB with mosaic (1280x1280 tiles)
    "label_smoothing" : 0.0,
}


def parse_args():
    p = argparse.ArgumentParser(description="M4 Local Training — YOLO11l Damage Segmentation")
    p.add_argument("--resume",    action="store_true", help="Resume from last checkpoint")
    p.add_argument("--model",     default=None,        help="Override model (e.g. yolo11m-seg.pt)")
    p.add_argument("--epochs",    type=int,            help="Override epoch count")
    p.add_argument("--batch",     type=int,            help="Override batch size")
    p.add_argument("--imgsz",     type=int,            help="Override image size")
    p.add_argument("--dry-run",   action="store_true", help="Print config and exit")
    p.add_argument("--export",    action="store_true", help="Only export best.pt")
    p.add_argument("--run-name",  default=None,        help="Override run name")
    return p.parse_args()


def check_vram_and_advise(config):
    """Auto-tune batch based on detected VRAM."""
    try:
        import torch
        if not torch.cuda.is_available():
            print("WARNING: No CUDA GPU — training on CPU will be very slow.")
            config["device"] = "cpu"
            config["amp"]    = False
            config["batch"]  = 2
            return config

        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        name    = torch.cuda.get_device_name(0)
        print(f"GPU : {name}")
        print(f"VRAM: {vram_gb:.1f} GB")

        if vram_gb < 5:
            print("  < 5 GB VRAM: switching to yolo11m-seg.pt, batch=1")
            config["model"]       = "yolo11m-seg.pt"
            config["batch"]       = 1
            config["multi_scale"] = False
        elif vram_gb < 7:
            # RTX 3050: batch=2, no multi_scale. Mosaic gives scale diversity anyway.
            print("  6 GB VRAM: yolo11l-seg.pt, batch=2, AMP=ON, multi_scale=OFF  (RTX 3050 optimal)")
            config["batch"]       = 2
            config["multi_scale"] = False
        elif vram_gb < 12:
            print("  8-11 GB VRAM: yolo11l-seg.pt, batch=4, multi_scale=ON")
            config["batch"]       = 4
            config["multi_scale"] = True
        else:
            print("  12+ GB VRAM: yolo11l-seg.pt, batch=8, multi_scale=ON")
            config["batch"]       = 8
            config["multi_scale"] = True
    except ImportError:
        print("WARNING: PyTorch not found.")
    return config


def find_resume_checkpoint(run_name):
    """Find the most recent last.pt checkpoint."""
    candidates = []
    # Direct path
    direct = RUNS_DIR / run_name / "weights" / "last.pt"
    if direct.exists():
        candidates.append(direct)
    # Glob for Ultralytics-suffixed variants
    for p in RUNS_DIR.glob(f"{run_name}*/weights/last.pt"):
        candidates.append(p)

    if candidates:
        # Most recently modified
        best = max(candidates, key=lambda p: p.stat().st_mtime)
        print(f"Found checkpoint: {best}")
        return best
    return None


def get_epoch_from_checkpoint(ckpt_path):
    """Read last epoch number from checkpoint."""
    try:
        import torch
        # 🛡️ Sentinel: Enforce weights_only=True to prevent arbitrary code execution (CWE-502)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        return int(ckpt.get("epoch", -1))
    except Exception as e:
        print(f"Could not read epoch: {e}")
        return -1


def validate_dataset():
    """Sanity-check dataset before training."""
    print("\nValidating dataset...")
    assert DATA_YAML.exists(), f"Missing data.yaml: {DATA_YAML}"

    for split in ["train", "val"]:
        imgs  = DATASET / split / "images"
        lbls  = DATASET / split / "labels"
        assert imgs.exists(), f"Missing: {imgs}"
        assert lbls.exists(), f"Missing: {lbls}"
        n_i = len(list(imgs.glob("*.jpg"))) + len(list(imgs.glob("*.png")))
        n_l = len(list(lbls.glob("*.txt")))
        print(f"  {split:5s}: {n_i:6,} images | {n_l:6,} labels")
        if n_i != n_l:
            print(f"  WARNING: count mismatch in {split}/")

    # Verify segmentation format (polygon, not bbox)
    sample = list((DATASET / "train" / "labels").glob("*.txt"))[:3]
    for sl in sample:
        for line in sl.read_text().strip().split("\n")[:1]:
            fields = line.split()
            if 0 < len(fields) < 7:
                print(f"  WARNING: Possible bbox-only label: {sl.name} ({len(fields)} fields)")
    print("Dataset validation OK\n")


def export_model(best_pt):
    """Export to ONNX + copy to backend/models/."""
    print("\nExporting model...")
    from ultralytics import YOLO
    model = YOLO(str(best_pt))

    # ONNX
    try:
        model.export(format="onnx", imgsz=640, simplify=True, opset=17, dynamic=False)
        print("  ONNX export: OK")
    except Exception as e:
        print(f"  ONNX export failed: {e}")

    # TorchScript
    try:
        model.export(format="torchscript", imgsz=640)
        print("  TorchScript export: OK")
    except Exception as e:
        print(f"  TorchScript export failed: {e}")

    # Copy to deployment dir
    dest = MODELS_DIR / "yolo11l_damage_seg.pt"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, dest)
    print(f"  Copied to: {dest}")


def main():
    args = parse_args()

    # Apply CLI overrides
    cfg = dict(CONFIG)
    if args.model   : cfg["model"]    = args.model
    if args.epochs  : cfg["epochs"]   = args.epochs
    if args.batch   : cfg["batch"]    = args.batch
    if args.imgsz   : cfg["imgsz"]    = args.imgsz
    if args.run_name: cfg["run_name"] = args.run_name

    run_name = cfg.pop("run_name")

    # VRAM auto-tune
    cfg = check_vram_and_advise(cfg)

    # Dry run
    if args.dry_run:
        print(f"\n=== DRY RUN ===")
        print(f"  Run name : {run_name}")
        print(f"  Runs dir : {RUNS_DIR / run_name}")
        print(f"  Data     : {cfg['data']}")
        for k, v in sorted(cfg.items()):
            print(f"  {k:20s}: {v}")
        sys.exit(0)

    # Validate dataset
    validate_dataset()

    # Export-only mode
    if args.export:
        best_pt = RUNS_DIR / run_name / "weights" / "best.pt"
        if not best_pt.exists():
            print(f"ERROR: No best.pt at {best_pt}")
            sys.exit(1)
        export_model(best_pt)
        sys.exit(0)

    # Resume logic
    resume_from = None
    if args.resume:
        resume_from = find_resume_checkpoint(run_name)
        if resume_from is None:
            print("No checkpoint found — starting fresh.")
        else:
            last_epoch = get_epoch_from_checkpoint(resume_from)
            remaining  = cfg["epochs"] - (last_epoch + 1)
            print(f"Resuming from epoch {last_epoch + 1} / {cfg['epochs']}  ({remaining} remaining)")
            if remaining <= 0:
                print("Training complete. Use --export to export the model.")
                sys.exit(0)

    # Banner
    grad_accum = cfg["nbs"] // cfg["batch"]
    print("\n" + "=" * 58)
    print("  M4 DAMAGE SEGMENTATION — LOCAL TRAINING")
    print(f"  Model    : {cfg['model']}")
    print(f"  Run name : {run_name}")
    print(f"  Epochs   : {cfg['epochs']}")
    print(f"  Batch    : {cfg['batch']}  (grad_accum={grad_accum}x -> effective={cfg['nbs']})")
    print(f"  AMP      : {cfg['amp']}")
    print(f"  Mosaic   : {cfg['mosaic']}  CopyPaste: {cfg['copy_paste']}  Mixup: {cfg['mixup']}")
    print(f"  Resume   : {resume_from or 'No (fresh)'}")
    print("=" * 58 + "\n")

    try:
        from ultralytics import YOLO

        # Load model
        if resume_from:
            model = YOLO(str(resume_from))
        else:
            model = YOLO(cfg["model"])

        # Build train kwargs (exclude 'model' key)
        train_kwargs = {k: v for k, v in cfg.items() if k != "model"}
        train_kwargs["project"] = str(RUNS_DIR)
        train_kwargs["name"]    = run_name
        if resume_from:
            train_kwargs["resume"] = True

        # Start training
        results = model.train(**train_kwargs)

        # Post-training
        best_pt = RUNS_DIR / run_name / "weights" / "best.pt"
        print(f"\nTraining complete!")
        print(f"  Best model : {best_pt}")
        print(f"\nMonitor with:")
        print(f"  tensorboard --logdir {RUNS_DIR / run_name}")
        print(f"\nExport with:")
        print(f"  python train_m4_local.py --export")

        if best_pt.exists():
            export_model(best_pt)

    except KeyboardInterrupt:
        print("\nTraining paused (Ctrl+C).")
        print(f"  Resume with: python {Path(__file__).name} --resume")
        sys.exit(0)

    except Exception as e:
        import traceback
        traceback.print_exc()
        if "out of memory" in str(e).lower() or "cuda out" in str(e).lower():
            print("\nGPU Out-of-Memory — try one of:")
            print("  python train_m4_local.py --batch 2")
            print("  python train_m4_local.py --imgsz 512")
            print("  python train_m4_local.py --model yolo11m-seg.pt")
        sys.exit(1)


if __name__ == "__main__":
    main()
