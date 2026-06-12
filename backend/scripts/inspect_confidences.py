#!/usr/bin/env python3
import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# Initialize path to backend root
BACKEND = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND))

def inspect_confidences():
    model_path = BACKEND / "runs" / "damage_seg" / "yolo11l_damage_seg_local" / "weights" / "best.pt"
    if not model_path.exists():
        print(f"Model not found at {model_path}")
        return

    model = YOLO(str(model_path))
    quickshare_dir = Path("/home/kartikay/Desktop/car detection/datasets/QuickShare_2603162320")
    image_paths = sorted(quickshare_dir.glob("*.jpg"))

    print(f"Loaded model: {model_path.name}")
    print(f"Class names: {model.names}")
    print(f"Found {len(image_paths)} images.")

    class_confidences = {cid: [] for cid in model.names}

    for idx, img_path in enumerate(image_paths, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Run model at a very low confidence threshold
        results = model.predict(img, conf=0.05, verbose=False)
        for r in results:
            if r.boxes is not None:
                classes = r.boxes.cls.cpu().numpy().astype(int)
                confidences = r.boxes.conf.cpu().numpy()
                for cid, conf in zip(classes, confidences):
                    class_confidences[cid].append(float(conf))

    print("\n" + "=" * 60)
    print("RAW CONFIDENCE DISTRIBUTION BY CLASS")
    print("=" * 60)
    for cid, confs in class_confidences.items():
        name = model.names[cid]
        if len(confs) == 0:
            print(f"Class {cid:02d} ({name:18s}) -> No detections at conf >= 0.05")
        else:
            confs = sorted(confs)
            avg = np.mean(confs)
            p25 = np.percentile(confs, 25)
            p50 = np.percentile(confs, 50)
            p75 = np.percentile(confs, 75)
            print(f"Class {cid:02d} ({name:18s}) -> Count: {len(confs):4d} | Min: {confs[0]:.3f} | 25%: {p25:.3f} | Median: {p50:.3f} | 75%: {p75:.3f} | Max: {confs[-1]:.3f} | Avg: {avg:.3f}")

if __name__ == '__main__':
    inspect_confidences()
