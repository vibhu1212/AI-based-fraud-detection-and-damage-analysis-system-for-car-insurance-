"""
Rebuild all evaluation artifacts from the NEW fine-tuned models.
==================================================================
Reads best_surveyor.pt, best_google.pt, best_combined.pt from checkpoints/
and regenerates:
  - evaluation/eval_{tag}.json
  - evaluation/all_results.json
  - evaluation/comparative_analysis.json
  - evaluation/confusion_matrix_{tag}.png
  - classification_experiment_results.xlsx  (root)

Usage:
  cd /home/kartikay/Desktop/car\ detection
  backend/venv/bin/python3 backend/classification_experiment/rebuild_eval_from_new_models.py
"""

import os, sys, json, time, warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*EXIF.*")
warnings.filterwarnings("ignore", message=".*Truncated.*")

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms, models
from sklearn.metrics import (
    precision_recall_fscore_support, accuracy_score,
    confusion_matrix, classification_report
)
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ── paths ──────────────────────────────────────────────────────────────────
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

print(f"Device: {DEVICE}")

# ── helpers from retrain script ────────────────────────────────────────────
sys.path.insert(0, str(EXP_DIR))
from retrain_all_models import (
    YOLOClassificationDataset,
    build_efficientnet_b3,
    dominant_class_from_label,
)


def load_model(tag: str, num_classes: int):
    ckpt = CKPT_DIR / f"best_{tag}.pt"
    if not ckpt.exists():
        print(f"  ❌ Checkpoint not found: {ckpt}")
        return None
    m = build_efficientnet_b3(num_classes).to(DEVICE)
    # 🛡️ Sentinel: Security fix - Enforce weights_only=True to prevent arbitrary code execution
    state = torch.load(ckpt, map_location=DEVICE, weights_only=True)
    m.load_state_dict(state)
    m.eval()
    mtime = datetime.fromtimestamp(ckpt.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    print(f"  ✅ Loaded {ckpt.name}  (saved: {mtime})")
    return m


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


def get_loader(dataset_root, split, num_classes):
    ds = YOLOClassificationDataset(dataset_root, split, num_classes, EVAL_TF)
    if len(ds) == 0:
        return None, 0
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=WORKERS, pin_memory=(DEVICE.type == "cuda"))
    return loader, len(ds)


def evaluate_all_splits(tag: str, unified: list):
    num_classes = len(unified)
    dataset_root = PROC_DIR / tag
    model = load_model(tag, num_classes)
    if model is None:
        return None

    result = {}
    for split in ["train", "valid", "test"]:
        loader, n = get_loader(dataset_root, split, num_classes)
        if loader is None:
            print(f"    Skipping empty split: {split}")
            continue

        print(f"    {split}: {n} samples...", end="", flush=True)
        t0 = time.time()
        y_true, y_pred = run_inference(model, loader)
        elapsed = time.time() - t0

        acc = float(accuracy_score(y_true, y_pred))
        prec, rec, f1, sup = precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(num_classes)), zero_division=0
        )
        classes = {}
        for i, cls_name in enumerate(unified):
            classes[cls_name] = {
                "precision": round(float(prec[i]), 4),
                "recall":    round(float(rec[i]),  4),
                "f1":        round(float(f1[i]),   4),
                "support":   int(sup[i]),
            }
        result[split] = {
            "accuracy":         round(acc, 4),
            "macro_precision":  round(float(np.mean(prec)), 4),
            "macro_recall":     round(float(np.mean(rec)),  4),
            "macro_f1":         round(float(np.mean(f1)),   4),
            "weighted_f1":      round(float(np.average(f1, weights=sup+1e-10)), 4),
            "inference_seconds": round(elapsed, 2),
            "n_samples":        int(n),
            "classes": classes,
        }
        print(f"  Acc={acc*100:.2f}%  MacroF1={np.mean(f1)*100:.2f}%  ({elapsed:.1f}s)")

    return result


def generate_confusion_matrix_plot(tag: str, unified: list):
    """Run test-split inference and save confusion matrix PNG."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import matplotlib
        matplotlib.use("Agg")
    except ImportError:
        print("  ⚠ matplotlib not available — skipping confusion matrix plot")
        return

    num_classes = len(unified)
    dataset_root = PROC_DIR / tag
    model = load_model(tag, num_classes)
    if model is None:
        return

    # Use test split; fall back to valid
    for split in ["test", "valid"]:
        loader, n = get_loader(dataset_root, split, num_classes)
        if loader:
            break
    if loader is None:
        return

    y_true, y_pred = run_inference(model, loader)
    cm_arr = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # Row-normalise
    row_sums = cm_arr.sum(axis=1, keepdims=True).astype(float)
    cm_norm  = np.divide(cm_arr, row_sums, where=row_sums > 0)

    # Filter to classes with any support
    has_support = cm_arr.sum(axis=1) > 0
    valid_idx   = np.where(has_support)[0]
    cm_plot     = cm_norm[np.ix_(valid_idx, valid_idx)]
    labels_plot = [unified[i] for i in valid_idx]

    n_cls = len(labels_plot)
    fig_size = max(10, n_cls * 0.35)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm_plot, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=range(n_cls), yticks=range(n_cls),
        xticklabels=labels_plot, yticklabels=labels_plot,
        xlabel="Predicted", ylabel="True",
        title=f"Confusion Matrix – {tag.capitalize()} Model (retrained {datetime.now().strftime('%Y-%m-%d')})",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)

    thresh = cm_plot.max() / 2.0
    for i in range(n_cls):
        for j in range(n_cls):
            v = cm_plot[i, j]
            if v > 0:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v > thresh else "black", fontsize=6)

    plt.tight_layout()
    out = EVAL_DIR / f"confusion_matrix_{tag}.png"
    plt.savefig(out, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"    📊 Saved confusion matrix → {out.name}")


def build_all_results(full_splits: dict, unified: list) -> dict:
    """Build the all_results.json structure the frontend reads."""
    model_results = {}
    for tag, splits in full_splits.items():
        test_split  = splits.get("test",  {})
        valid_split = splits.get("valid", {})
        per_class   = test_split.get("classes", {})
        model_results[tag] = {
            "model":                   tag,
            "test_samples":            test_split.get("n_samples", 0),
            "val_samples":             valid_split.get("n_samples", 0),
            "inference_time_seconds":  test_split.get("inference_seconds", 0),
            "trained_at":              datetime.now().strftime("%Y-%m-%d"),
            "overall": {
                "accuracy":           test_split.get("accuracy", 0),
                "macro_precision":    test_split.get("macro_precision", 0),
                "macro_recall":       test_split.get("macro_recall", 0),
                "macro_f1":           test_split.get("macro_f1", 0),
                "weighted_precision": test_split.get("macro_precision", 0),
                "weighted_recall":    test_split.get("accuracy", 0),
                "weighted_f1":        test_split.get("weighted_f1", 0),
            },
            "validation": {
                "accuracy": valid_split.get("accuracy", 0),
                "macro_f1": valid_split.get("macro_f1", 0),
            },
            "per_class": per_class,
        }

    # Build comparative
    overall_comp = {t: model_results[t]["overall"] for t in model_results}
    all_classes  = unified

    per_class_comp = {}
    for cls in all_classes:
        per_class_comp[cls] = {}
        for tag in model_results:
            per_class_comp[cls][tag] = model_results[tag]["per_class"].get(cls, {
                "precision": 0, "recall": 0, "f1": 0, "support": 0
            })

    # Analysis
    best_tag = max(overall_comp, key=lambda t: overall_comp[t]["macro_f1"])
    worst_tag = min(overall_comp, key=lambda t: overall_comp[t]["macro_f1"])

    difficult = [c for c in all_classes
                 if all(per_class_comp[c][t].get("f1", 0) < 0.3 for t in model_results)]
    improved  = [c for c in all_classes
                 if per_class_comp[c].get("combined", {}).get("f1", 0) >
                    max(per_class_comp[c].get("surveyor", {}).get("f1", 0),
                        per_class_comp[c].get("google",   {}).get("f1", 0))]

    comparative = {
        "overall_comparison":             overall_comp,
        "per_class_comparison":           per_class_comp,
        "analysis": {
            "best_model_by_macro_f1":     best_tag,
            "worst_model_by_macro_f1":    worst_tag,
            "consistently_difficult_classes": difficult,
            "improved_by_combined_dataset":   improved,
        },
    }

    return {
        "unified_classes":  unified,
        "model_results":    model_results,
        "comparative":      comparative,
        "generated_at":     datetime.now().isoformat(),
    }


def main():
    # 1) load classes
    with open(STATS_DIR / "unified_classes.json") as f:
        unified = json.load(f)["classes"]
    print(f"Classes: {len(unified)}")

    # 2) evaluate each model across all splits
    full_splits = {}
    for tag in ["surveyor", "google", "combined"]:
        print(f"\n{'='*60}")
        print(f"  Evaluating NEW model: {tag.upper()}")
        print(f"{'='*60}")
        res = evaluate_all_splits(tag, unified)
        if res:
            full_splits[tag] = res

    # 3) save full_splits_metrics.json  (already done by evaluate_and_update.py, but refresh)
    fpath = EVAL_DIR / "full_splits_metrics.json"
    with open(fpath, "w") as f:
        json.dump(full_splits, f, indent=2)
    print(f"\n✅ full_splits_metrics.json → {fpath}")

    # 4) build and save all_results.json
    all_results = build_all_results(full_splits, unified)
    apath = EVAL_DIR / "all_results.json"
    with open(apath, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"✅ all_results.json → {apath}")

    # 5) save per-model eval_{tag}.json
    for tag in all_results["model_results"]:
        edata = all_results["model_results"][tag]
        epath = EVAL_DIR / f"eval_{tag}.json"
        with open(epath, "w") as f:
            json.dump(edata, f, indent=2)
        print(f"✅ eval_{tag}.json → {epath}")

    # 6) save comparative_analysis.json
    cpath = EVAL_DIR / "comparative_analysis.json"
    with open(cpath, "w") as f:
        json.dump(all_results["comparative"], f, indent=2)
    print(f"✅ comparative_analysis.json → {cpath}")

    # 7) regenerate confusion matrix PNGs
    print("\n📊 Generating confusion matrix images...")
    for tag in ["surveyor", "google", "combined"]:
        generate_confusion_matrix_plot(tag, unified)

    # 8) print summary
    print("\n" + "="*72)
    print(f"{'Model':<12} {'Split':<8} {'Accuracy':>9} {'MacroF1':>9} {'MacroRec':>9} {'MacroPrec':>10}")
    print("="*72)
    for tag, splits in full_splits.items():
        for split, m in splits.items():
            print(f"  {tag:<10} {split:<8} {m['accuracy']*100:>8.2f}%"
                  f" {m['macro_f1']*100:>8.2f}%"
                  f" {m['macro_recall']*100:>8.2f}%"
                  f" {m['macro_precision']*100:>9.2f}%")
    print("="*72)

    # 9) call Excel updater
    excel_script = (BASE_DIR / "modules" / "m3_part_segmentation" / "backend"
                    / "classification_experiment" / "update_weekly_schedule_sheet.py")
    if excel_script.exists():
        import subprocess
        r = subprocess.run([sys.executable, str(excel_script)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            print(f"\n✅ Excel updated: {r.stdout.strip()}")
        else:
            print(f"\n⚠ Excel update failed: {r.stderr.strip()}")
    else:
        print(f"\n⚠ Excel script not found: {excel_script}")

    print("\n✅ All evaluation artifacts rebuilt from NEW models.")


if __name__ == "__main__":
    main()
