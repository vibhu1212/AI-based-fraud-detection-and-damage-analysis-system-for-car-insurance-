"""
Step 3 – Evaluate All Three Models on Test Sets
=================================================
Produces:
  - Per-class precision, recall, F1, support
  - Overall accuracy, macro F1, weighted F1
  - Confusion matrices (saved as PNG + CSV)
  - Classification reports (JSON + TXT)
  - Comparative analysis JSON
"""

import json, time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, models
from torchvision.models import EfficientNet_B3_Weights
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_recall_fscore_support
)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from PIL import Image

# ─────────────────────────────────────────────
# Paths (same layout as step2)
# ─────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parents[4]
EXP_DIR   = BASE_DIR / "backend" / "classification_experiment"
PROC_DIR  = EXP_DIR / "processed"
STATS_DIR = EXP_DIR / "stats"
CKPT_DIR  = EXP_DIR / "checkpoints"
EVAL_DIR  = EXP_DIR / "evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE   = 300
BATCH_SIZE = 16
WORKERS    = min(4, __import__("os").cpu_count() or 1)
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ── Import helpers from step 2 ──────────────────────────────────
from step2_train_models import (
    YOLOClassificationDataset,
    build_efficientnet_b3,
    dominant_class_from_label,
)


# ─────────────────────────────────────────────
# Inference helper
# ─────────────────────────────────────────────
def run_inference(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            out  = model(imgs)
            preds = out.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


# ─────────────────────────────────────────────
# Confusion matrix plot
# ─────────────────────────────────────────────
def save_confusion_matrix(cm, class_names, tag, out_dir: Path):
    fig, ax = plt.subplots(figsize=(20, 18))
    # Normalise by true label for readability
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    sns.heatmap(cm_norm, annot=False, fmt=".2f", cmap="Blues", ax=ax,
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.3, linecolor="gray")
    ax.set_title(f"Confusion Matrix – {tag.upper()} Model (row-normalised)",
                 fontsize=14, pad=12)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    path = out_dir / f"confusion_matrix_{tag}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    # Also save raw CSV
    np.savetxt(out_dir / f"confusion_matrix_{tag}.csv", cm, delimiter=",", fmt="%d")
    print(f"  Confusion matrix → {path}")


# ─────────────────────────────────────────────
# Evaluate one model
# ─────────────────────────────────────────────
def evaluate_model(tag: str, unified: list) -> dict:
    num_classes  = len(unified)
    dataset_root = PROC_DIR / tag
    ckpt_path    = CKPT_DIR / f"best_{tag}.pt"

    print(f"\n{'='*60}")
    print(f"  Evaluating: {tag.upper()}")
    print(f"{'='*60}")

    # Load model
    model = build_efficientnet_b3(num_classes).to(DEVICE)
    # 🛡️ Sentinel: Enforce weights_only=True to prevent CWE-502 arbitrary code execution
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))

    # Build test loader
    test_ds = YOLOClassificationDataset(dataset_root, "test", num_classes, EVAL_TF)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=WORKERS)

    print(f"  Test samples: {len(test_ds)}")

    t0 = time.time()
    y_true, y_pred = run_inference(model, test_loader)
    inf_time = time.time() - t0

    # ── Metrics ──────────────────────────────────────────────────
    acc = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)),
        zero_division=0
    )
    macro_f1    = float(np.mean(f1))
    weighted_f1 = float(np.average(f1, weights=support))
    macro_prec  = float(np.mean(precision))
    macro_rec   = float(np.mean(recall))
    weighted_prec = float(np.average(precision, weights=support))
    weighted_rec  = float(np.average(recall,    weights=support))

    # ── Per-class dict ───────────────────────────────────────────
    per_class = {}
    for i, cls_name in enumerate(unified):
        per_class[cls_name] = {
            "precision": round(float(precision[i]), 4),
            "recall":    round(float(recall[i]),    4),
            "f1":        round(float(f1[i]),        4),
            "support":   int(support[i]),
        }

    # ── Classification report text ───────────────────────────────
    report_txt = classification_report(
        y_true, y_pred,
        labels=list(range(num_classes)),
        target_names=unified,
        zero_division=0
    )
    (EVAL_DIR / f"classification_report_{tag}.txt").write_text(report_txt)

    # ── Confusion matrix ─────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    save_confusion_matrix(cm, unified, tag, EVAL_DIR)

    # ── Also save val metrics ─────────────────────────────────────
    val_ds = YOLOClassificationDataset(dataset_root, "valid", num_classes, EVAL_TF)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=WORKERS)
    yv_true, yv_pred = run_inference(model, val_loader)
    val_acc = accuracy_score(yv_true, yv_pred)
    _, _, val_f1, val_sup = precision_recall_fscore_support(
        yv_true, yv_pred, labels=list(range(num_classes)), zero_division=0)
    val_macro_f1 = float(np.mean(val_f1))

    result = {
        "model": tag,
        "test_samples": len(test_ds),
        "val_samples":  len(val_ds),
        "inference_time_seconds": round(inf_time, 2),
        "overall": {
            "accuracy":       round(float(acc), 4),
            "macro_precision": round(macro_prec, 4),
            "macro_recall":    round(macro_rec,  4),
            "macro_f1":        round(macro_f1,   4),
            "weighted_precision": round(weighted_prec, 4),
            "weighted_recall":    round(weighted_rec,  4),
            "weighted_f1":        round(weighted_f1,   4),
        },
        "validation": {
            "accuracy":  round(float(val_acc), 4),
            "macro_f1":  round(val_macro_f1, 4),
        },
        "per_class": per_class,
    }

    # Save per-model JSON
    out_path = EVAL_DIR / f"eval_{tag}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Results saved → {out_path}")
    print(f"  Accuracy: {acc*100:.2f}%  Macro-F1: {macro_f1*100:.2f}%  "
          f"Weighted-F1: {weighted_f1*100:.2f}%")

    return result


# ─────────────────────────────────────────────
# Comparative analysis
# ─────────────────────────────────────────────
def generate_comparative_report(results: dict, unified: list):
    print("\n[Comparative Analysis]")

    # Overall comparison table
    comp_overall = {}
    for tag, r in results.items():
        comp_overall[tag] = r["overall"]

    # Per-class comparison
    comp_per_class = {}
    for cls in unified:
        comp_per_class[cls] = {}
        for tag, r in results.items():
            comp_per_class[cls][tag] = r["per_class"].get(cls, {"precision":0,"recall":0,"f1":0,"support":0})

    # Best model overall
    best_tag = max(results, key=lambda t: results[t]["overall"]["macro_f1"])
    worst_tag = min(results, key=lambda t: results[t]["overall"]["macro_f1"])

    # Classes consistently difficult (F1 < 0.3 in all models)
    hard_classes = []
    for cls in unified:
        f1s = [comp_per_class[cls][t]["f1"] for t in results]
        if all(f < 0.3 for f in f1s):
            hard_classes.append(cls)

    # Classes improved by combination (combined F1 > max(surveyor,google) + 0.05)
    improved_by_combined = []
    for cls in unified:
        if "combined" not in results:
            break
        c_f1 = comp_per_class[cls].get("combined", {}).get("f1", 0)
        best_single = max(
            comp_per_class[cls].get("surveyor",{}).get("f1",0),
            comp_per_class[cls].get("google",{}).get("f1",0),
        )
        if c_f1 > best_single + 0.05:
            improved_by_combined.append({"class": cls, "combined_f1": c_f1, "best_single_f1": best_single})

    # Classes hurt by noisy internet data (google F1 < surveyor F1 - 0.05)
    hurt_by_google = []
    for cls in unified:
        if "google" not in results or "surveyor" not in results:
            break
        g_f1 = comp_per_class[cls].get("google",{}).get("f1",0)
        s_f1 = comp_per_class[cls].get("surveyor",{}).get("f1",0)
        if g_f1 < s_f1 - 0.05 and s_f1 > 0.1:
            hurt_by_google.append({"class": cls, "google_f1": g_f1, "surveyor_f1": s_f1})

    comp = {
        "overall_comparison": comp_overall,
        "per_class_comparison": comp_per_class,
        "analysis": {
            "best_model_by_macro_f1": best_tag,
            "worst_model_by_macro_f1": worst_tag,
            "consistently_difficult_classes": hard_classes,
            "improved_by_combined_dataset": improved_by_combined,
            "hurt_by_noisy_google_data": hurt_by_google,
        },
    }

    out_path = EVAL_DIR / "comparative_analysis.json"
    with open(out_path, "w") as f:
        json.dump(comp, f, indent=2)
    print(f"  Comparative analysis → {out_path}")

    # Print summary
    print("\n  OVERALL RESULTS:")
    print(f"  {'Model':12s} {'Accuracy':>10} {'Macro-F1':>10} {'Weighted-F1':>12}")
    print("  " + "-"*46)
    for tag, ov in comp_overall.items():
        print(f"  {tag:12s} {ov['accuracy']*100:9.2f}% {ov['macro_f1']*100:9.2f}% {ov['weighted_f1']*100:11.2f}%")

    print(f"\n  Best model:  {best_tag}")
    print(f"  Worst model: {worst_tag}")
    if hard_classes:
        print(f"  Hard classes ({len(hard_classes)}): {', '.join(hard_classes[:5])}{'...' if len(hard_classes)>5 else ''}")

    return comp


# ─────────────────────────────────────────────
# Per-class bar chart comparison
# ─────────────────────────────────────────────
def plot_per_class_f1(comp_per_class, unified, out_dir):
    tags = ["surveyor", "google", "combined"]
    colors = {"surveyor": "#7c3aed", "google": "#3b82f6", "combined": "#10b981"}
    x = np.arange(len(unified))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(20, len(unified)), 8))
    for i, tag in enumerate(tags):
        f1s = [comp_per_class[cls].get(tag, {}).get("f1", 0) for cls in unified]
        ax.bar(x + i*width - width, f1s, width, label=tag.capitalize(), color=colors[tag], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(unified, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Class F1 Score Comparison – Three Models")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:.2f}"))
    plt.tight_layout()
    plt.savefig(out_dir / "per_class_f1_comparison.png", dpi=150)
    plt.close()
    print(f"  Per-class F1 plot → {out_dir / 'per_class_f1_comparison.png'}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    with open(STATS_DIR / "unified_classes.json") as f:
        mapping = json.load(f)
    unified = mapping["classes"]

    results = {}
    for tag in ["surveyor", "google", "combined"]:
        results[tag] = evaluate_model(tag, unified)

    comp = generate_comparative_report(results, unified)
    plot_per_class_f1(comp["per_class_comparison"], unified, EVAL_DIR)

    # Master results JSON
    master = {
        "unified_classes": unified,
        "model_results":   results,
        "comparative":     comp,
    }
    with open(EVAL_DIR / "all_results.json", "w") as f:
        json.dump(master, f, indent=2)

    print("\n✅  Step 3 complete — all evaluations done")
    print(f"   Results in: {EVAL_DIR}")

if __name__ == "__main__":
    main()
