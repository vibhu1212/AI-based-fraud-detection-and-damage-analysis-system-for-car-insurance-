"""
Post-Training Pipeline: Evaluate all models + Update Excel Sheet
=================================================================
Run after retrain_all_models.py completes.

1. Runs inference on train/valid/test splits for all 3 models
2. Writes full_splits_metrics.json
3. Calls update_weekly_schedule_sheet.py to refresh the Excel tab

Usage:
    cd /home/kartikay/Desktop/car\ detection/backend/classification_experiment
    python evaluate_and_update.py
"""

import os, sys, json, time
import warnings
from pathlib import Path

# Silence all UserWarnings (especially from PIL / TiffImagePlugin on workers)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*EXIF.*")
warnings.filterwarnings("ignore", message=".*Truncated.*")

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms, models
from torchvision.models import EfficientNet_B3_Weights
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

BASE_DIR  = Path(__file__).resolve().parents[2]
EXP_DIR   = Path(__file__).resolve().parent
PROC_DIR  = EXP_DIR / "processed"
STATS_DIR = EXP_DIR / "stats"
CKPT_DIR  = EXP_DIR / "checkpoints"
EVAL_DIR  = EXP_DIR / "evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE   = 300
BATCH_SIZE = 16
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORKERS    = min(4, os.cpu_count() or 1)

EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ─── import helpers from retrain script ────────────────────────
sys.path.insert(0, str(EXP_DIR))
from retrain_all_models import (
    YOLOClassificationDataset,
    build_efficientnet_b3,
    dominant_class_from_label,
)


def run_inference(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            preds = model(imgs).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


def evaluate_model(tag: str, unified: list) -> dict:
    num_classes  = len(unified)
    ckpt_path    = CKPT_DIR / f"best_{tag}.pt"
    dataset_root = PROC_DIR / tag

    print(f"\n{'='*60}")
    print(f"  Evaluating: {tag.upper()}")
    print(f"{'='*60}")

    if not ckpt_path.exists():
        print(f"  WARNING: {ckpt_path} not found. Skipping.")
        return {}

    model = build_efficientnet_b3(num_classes).to(DEVICE)
    # 🛡️ Sentinel: Security fix - Enforce weights_only=True to prevent arbitrary code execution
    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)

    result = {}
    for split in ["train", "valid", "test"]:
        print(f"  Running {split}...")
        ds = YOLOClassificationDataset(dataset_root, split, num_classes, EVAL_TF)
        if len(ds) == 0:
            print(f"  Empty split {split}. Skipping.")
            continue

        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=WORKERS, pin_memory=(DEVICE.type == "cuda"))
        t0 = time.time()
        y_true, y_pred = run_inference(model, loader)
        elapsed = time.time() - t0

        acc = float(accuracy_score(y_true, y_pred))
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(num_classes)), zero_division=0
        )

        classes = {}
        for i, cls_name in enumerate(unified):
            classes[cls_name] = {
                "precision": round(float(precision[i]), 4),
                "recall":    round(float(recall[i]),    4),
                "f1":        round(float(f1[i]),        4),
                "support":   int(support[i]),
            }

        result[split] = {
            "accuracy":         round(acc, 4),
            "macro_precision":  round(float(np.mean(precision)), 4),
            "macro_recall":     round(float(np.mean(recall)),    4),
            "macro_f1":         round(float(np.mean(f1)),        4),
            "inference_seconds": round(elapsed, 2),
            "classes": classes,
        }
        print(f"    Acc={acc*100:.2f}%  Macro-F1={np.mean(f1)*100:.2f}%  ({elapsed:.1f}s)")

    return result


def main():
    with open(STATS_DIR / "unified_classes.json") as f:
        mapping = json.load(f)
    unified = mapping["classes"]

    print(f"Device: {DEVICE}")
    print(f"Classes: {len(unified)}")

    full_results = {}
    for tag in ["surveyor", "google", "combined"]:
        full_results[tag] = evaluate_model(tag, unified)

    out_path = EVAL_DIR / "full_splits_metrics.json"
    with open(out_path, "w") as f:
        json.dump(full_results, f, indent=2)
    print(f"\n✅ Saved full_splits_metrics.json → {out_path}")

    # ─── Print summary table ─────────────────────────────────────
    print("\n" + "=" * 72)
    print(f"{'Model':<12} {'Split':<8} {'Accuracy':>9} {'MacroF1':>9} {'MacroRec':>9} {'MacroPrec':>10}")
    print("=" * 72)
    for tag, splits in full_results.items():
        for split, metrics in splits.items():
            print(f"  {tag:<10} {split:<8} "
                  f"{metrics['accuracy']*100:>8.2f}% "
                  f"{metrics['macro_f1']*100:>8.2f}% "
                  f"{metrics['macro_recall']*100:>8.2f}% "
                  f"{metrics['macro_precision']*100:>9.2f}%")
    print("=" * 72)

    # ─── Update Excel ─────────────────────────────────────────────
    print("\nUpdating Excel report...")
    update_script = BASE_DIR / \
        "modules" / "m3_part_segmentation" / "backend" / \
        "classification_experiment" / "update_weekly_schedule_sheet.py"

    if update_script.exists():
        import subprocess
        result = subprocess.run(
            [sys.executable, str(update_script)],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print(f"✅ Excel updated: {result.stdout.strip()}")
        else:
            print(f"⚠️  Excel update failed: {result.stderr.strip()}")
    else:
        print(f"  Excel update script not found at {update_script}")

    print("\n✅ Evaluation and update complete!")


if __name__ == "__main__":
    main()
