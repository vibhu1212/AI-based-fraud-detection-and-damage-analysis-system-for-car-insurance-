import os
import json
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

# Paths
BASE_DIR  = Path(__file__).resolve().parents[4]
EXP_DIR   = BASE_DIR / "backend" / "classification_experiment"
PROC_DIR  = EXP_DIR / "processed"
STATS_DIR = EXP_DIR / "stats"
CKPT_DIR  = EXP_DIR / "checkpoints"
EVAL_DIR  = EXP_DIR / "evaluation"

IMG_SIZE   = 300
BATCH_SIZE = 16
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EVAL_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Import helpers from step2
import sys
sys.path.append(str(Path(__file__).resolve().parent))
from step2_train_models import YOLOClassificationDataset, build_efficientnet_b3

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

def main():
    # Load class mapping
    with open(STATS_DIR / "unified_classes.json") as f:
        mapping = json.load(f)
    unified = mapping["classes"]
    num_classes = len(unified)

    full_results = {}

    for tag in ["surveyor", "google", "combined"]:
        print(f"Evaluating {tag.upper()} model...")
        ckpt_path = CKPT_DIR / f"best_{tag}.pt"
        if not ckpt_path.exists():
            print(f"Warning: Checkpoint {ckpt_path} not found. Skipping.")
            continue

        model = build_efficientnet_b3(num_classes).to(DEVICE)
        # 🛡️ Sentinel: Enforce weights_only=True to prevent CWE-502 arbitrary code execution
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))

        full_results[tag] = {}
        dataset_root = PROC_DIR / tag

        for split in ["train", "valid", "test"]:
            print(f"  Running inference on {split} set...")
            ds = YOLOClassificationDataset(dataset_root, split, num_classes, EVAL_TF)
            loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

            if len(ds) == 0:
                print(f"  Empty split {split} for {tag}. Skipping.")
                continue

            y_true, y_pred = run_inference(model, loader)
            
            acc = accuracy_score(y_true, y_pred)
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true, y_pred, labels=list(range(num_classes)), zero_division=0
            )

            split_metrics = {
                "accuracy": float(acc),
                "macro_precision": float(np.mean(precision)),
                "macro_recall": float(np.mean(recall)),
                "macro_f1": float(np.mean(f1)),
                "classes": {}
            }

            for idx, cls_name in enumerate(unified):
                split_metrics["classes"][cls_name] = {
                    "precision": float(precision[idx]),
                    "recall": float(recall[idx]),
                    "f1": float(f1[idx]),
                    "support": int(support[idx])
                }
            
            full_results[tag][split] = split_metrics

    # Save to JSON
    out_path = EVAL_DIR / "full_splits_metrics.json"
    with open(out_path, "w") as f:
        json.dump(full_results, f, indent=2)
    print(f"All splits metrics successfully saved to {out_path}")

if __name__ == "__main__":
    main()
