"""
retrain_combined.py – Retrain ONLY the Combined model with corrected hyperparameters.

Root-cause of the first failure:
  The Combined dataset has 1,853 training images (2× Surveyor/Google).
  Each epoch therefore takes ~57s vs ~30s for the smaller datasets.
  With PATIENCE=10, early stopping fired at epoch 11 while the model was
  still in its ascending phase — train acc had only reached 52% and the
  val set hadn't been fully explored yet.

  Additionally, the combined dataset mixes two visually different
  distributions (clean surveyor photos + noisy video frames), creating
  a harder loss landscape that needs more warm-up before val acc rises.

Fixes applied (combined only — surveyor/google checkpoints kept):
  1. PATIENCE  10 → 20    (gives model space to escape local plateaus)
  2. EPOCHS    50 → 80    (enough budget to reach convergence)
  3. LR        1e-4 → 5e-5 (softer LR for noisier mixed distribution)
  4. SCHEDULER T_max=80   (cosine schedule aligned to new epoch budget)

Surveyor (67%) and Google (77.70%) checkpoints are NOT overwritten.
"""

import os, json, time, logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Re-use helpers from step2
import sys
sys.path.insert(0, str(Path(__file__).parent))
from step2_train_models import (
    YOLOClassificationDataset,
    build_efficientnet_b3,
    train_one_epoch,
    evaluate,
    TRAIN_TF,
    EVAL_TF,
)

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parents[4]
EXP_DIR   = BASE_DIR / "backend" / "classification_experiment"
PROC_DIR  = EXP_DIR / "processed"
STATS_DIR = EXP_DIR / "stats"
LOG_DIR   = EXP_DIR / "training_logs"
CKPT_DIR  = EXP_DIR / "checkpoints"

# ─────────────────────────────────────────────
# CORRECTED hyperparameters for combined only
# ─────────────────────────────────────────────
EPOCHS       = 80
LR           = 5e-5       # gentler for mixed distribution
WEIGHT_DECAY = 1e-4
PATIENCE     = 20         # proportional to 2× dataset size
BATCH_SIZE   = 16
WORKERS      = min(4, os.cpu_count() or 1)
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)

RESUME_CKPT = None  # set dynamically in main()


def save_resume_state(path: Path, epoch: int, model, optimizer, scheduler,
                      best_val_acc: float, no_improve: int, epoch_logs: list):
    """Save full training state so we can resume from any epoch."""
    torch.save({
        "epoch":        epoch,
        "model_state":  model.state_dict(),
        "optim_state":  optimizer.state_dict(),
        "sched_state":  scheduler.state_dict(),
        "best_val_acc": best_val_acc,
        "no_improve":   no_improve,
        "epoch_logs":   epoch_logs,
    }, path)


def load_resume_state(path: Path, model, optimizer, scheduler):
    """Load resume state. Returns (start_epoch, best_val_acc, no_improve, epoch_logs)."""
    # 🛡️ Sentinel: Enforce weights_only=True to prevent CWE-502 arbitrary code execution
    state = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state["model_state"])
    optimizer.load_state_dict(state["optim_state"])
    scheduler.load_state_dict(state["sched_state"])
    return (state["epoch"] + 1,       # start from next epoch
            state["best_val_acc"],
            state["no_improve"],
            state["epoch_logs"])


def main():
    # Load class list
    with open(STATS_DIR / "unified_classes.json") as f:
        mapping = json.load(f)
    unified = mapping["classes"]
    num_classes = len(unified)

    tag = "combined"
    dataset_root = PROC_DIR / tag
    resume_path  = CKPT_DIR / f"resume_{tag}.pt"   # saved every epoch
    best_path    = CKPT_DIR / f"best_{tag}.pt"      # best val checkpoint

    log.info(f"\n{'='*60}")
    log.info(f"  RETRAIN: {tag.upper()}  ({num_classes} classes)")
    log.info(f"  LR={LR}  PATIENCE={PATIENCE}  EPOCHS={EPOCHS}")
    log.info(f"  Device: {DEVICE}")
    if resume_path.exists():
        log.info(f"  ► Resume checkpoint found: {resume_path}")
    log.info(f"{'='*60}")

    train_ds = YOLOClassificationDataset(dataset_root, "train", num_classes, TRAIN_TF)
    val_ds   = YOLOClassificationDataset(dataset_root, "valid", num_classes, EVAL_TF)

    # Class weights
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
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=WORKERS, pin_memory=(DEVICE.type == "cuda"))

    model     = build_efficientnet_b3(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    # ── Resume or fresh start ────────────────────────────────────
    if resume_path.exists():
        start_epoch, best_val_acc, no_improve, epoch_logs = \
            load_resume_state(resume_path, model, optimizer, scheduler)
        log.info(f"  Resumed from epoch {start_epoch - 1}  "
                 f"(best_val_acc={best_val_acc*100:.2f}%  no_improve={no_improve})")
    else:
        start_epoch  = 1
        best_val_acc = 0.0
        no_improve   = 0
        epoch_logs   = []

    t_start = time.time()

    for epoch in range(start_epoch, EPOCHS + 1):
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
            torch.save(model.state_dict(), best_path)
            no_improve = 0
            log.info(f"    ✓ New best checkpoint saved (val_acc={vl_acc*100:.2f}%)")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                log.info(f"  Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                resume_path.unlink(missing_ok=True)  # clean up on natural finish
                break

        # ── Save resume state after every epoch ──────────────────
        save_resume_state(resume_path, epoch, model, optimizer, scheduler,
                          best_val_acc, no_improve, epoch_logs)

    total_time = time.time() - t_start

    # Update training log (overwrite combined entry)
    log_data = {
        "model": tag,
        "architecture": "EfficientNet-B3",
        "num_classes": num_classes,
        "img_size": 300,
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
        "checkpoint_path": str(best_path),
        "epoch_logs": epoch_logs,
        "retrain_note": "Retrained with LR=5e-5, PATIENCE=20, EPOCHS=80 — fixed premature early stop",
    }

    # Save individual log
    log_path = LOG_DIR / f"training_{tag}.json"
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)

    # Merge into training_summary.json
    summary_path = LOG_DIR / "training_summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
        summary[tag] = log_data
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

    log.info(f"\n  Best Val Accuracy: {best_val_acc*100:.2f}%")
    log.info(f"  Total training time: {total_time/60:.1f} min")
    log.info(f"  Checkpoint: {best_path}")
    print(f"\n✅  Combined retrain complete — best val acc: {best_val_acc*100:.2f}%")
    print(f"\n   Now run Steps 3 & 4 to regenerate evaluation + Excel:")
    print(f"   python3 run_all.py --steps 3 4")

if __name__ == "__main__":
    main()
