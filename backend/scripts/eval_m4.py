#!/usr/bin/env python3
"""Evaluate an M4 damage-segmentation checkpoint on a specific split and write
the metrics to JSON — the M4 twin of ``eval_m3.py``.

Run it with the **same** ``--data`` and ``--split`` for the baseline weights and
for the retrained weights; the comparison in Phase 9 is only valid because both
numbers come from this script over identical images.

Caveat carried from decision D-03: the ground truth is rectangle masks derived
from bounding boxes, so mask mAP ≈ box mAP and does NOT measure polygon quality.

Usage
-----
    backend/venv/bin/python backend/scripts/eval_m4.py \
        --weights backend/runs/damage_seg/yolo11l_damage_seg_local/weights/best.pt \
        --data    backend/datasets/prepared/m4_damage_seg/data.yaml \
        --split   test \
        --out     backend/runs/damage_seg/eval_baseline_v0_test.json \
        --label   "baseline (old checkpoint, 133-epoch run)"
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def _per_class(metrics, names, key_primary="seg"):
    """Best-effort per-class metrics; {} when unavailable (never invented)."""
    out = {}
    try:
        m = getattr(metrics, key_primary)
        ap50, ap = m.ap50, m.maps
        p, r, f1 = getattr(m, "p", None), getattr(m, "r", None), getattr(m, "f1", None)
    except Exception:
        try:
            m = metrics.box
            ap50, ap = m.ap50, m.maps
            p, r, f1 = getattr(m, "p", None), getattr(m, "r", None), getattr(m, "f1", None)
        except Exception:
            return {}

    def _f(v):
        try:
            f = float(v)
            return round(f, 6) if f == f else None
        except Exception:
            return None

    for i, name in enumerate(names):
        if i < len(ap50):
            entry = {"ap50": _f(ap50[i]),
                     "ap50_95": _f(ap[i]) if i < len(ap) else None}
            if p is not None and i < len(p):
                entry["precision"] = _f(p[i])
            if r is not None and i < len(r):
                entry["recall"] = _f(r[i])
            if f1 is not None and i < len(f1):
                entry["f1"] = _f(f1[i])
            out[name] = entry
    return out


def _confusion(metrics, names):
    try:
        cm = getattr(metrics, "confusion_matrix", None)
        mat = getattr(cm, "matrix", None)
        if mat is None:
            return None
        import numpy as np
        arr = np.asarray(mat, dtype=float)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            return None
        return {"shape": list(arr.shape),
                "labels": list(names) + ["background"],
                "matrix": [[int(round(v)) for v in row] for row in arr.tolist()]}
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--label", default="", help="free-text tag stored in the JSON")
    ap.add_argument("--task", default="segment", choices=["segment"],
                    help="M4 is a segmentation module; kept explicit for the record")
    args = ap.parse_args()

    import yaml
    from ultralytics import YOLO

    names = yaml.safe_load(args.data.read_text()).get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]

    model = YOLO(str(args.weights))
    ckpt_names = model.names
    ckpt_list = [ckpt_names[k] for k in sorted(ckpt_names)] if isinstance(ckpt_names, dict) \
        else list(ckpt_names)
    # class-order safety (finding A-05): report, don't silently proceed on mismatch
    order_match = (ckpt_list == names)
    if not order_match:
        print(f"[WARN] class order mismatch!\n  data.yaml: {names}\n  weights : {ckpt_list}")

    t0 = time.time()
    metrics = model.val(data=str(args.data), split=args.split, imgsz=args.imgsz,
                        batch=args.batch, device=args.device, task=args.task,
                        verbose=False)
    elapsed = time.time() - t0

    data_root = args.data.parent
    img_dir = data_root / "images" / args.split
    n_images = len([p for p in img_dir.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}]) \
        if img_dir.exists() else 0

    box, seg = metrics.box, metrics.seg
    payload = {
        "weights": str(args.weights),
        "data": str(args.data),
        "split": args.split,
        "task": args.task,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "images": int(n_images),
        "nc": len(names),
        "class_order_match": order_match,
        "class_names_data_yaml": names,
        "class_names_weights": ckpt_list,
        "label": args.label,
        "eval_seconds": round(elapsed, 2),
        "ground_truth": {
            "kind": "rectangle masks derived from bbox labels (decision D-03)",
            "implication": "mask mAP ~= box mAP; NOT a polygon-quality measure",
        },
        "box": {"map50": round(float(box.map50), 6),
                "map50_95": round(float(box.map), 6),
                "precision": round(float(box.mp), 6),
                "recall": round(float(box.mr), 6)},
        "seg": {"map50": round(float(seg.map50), 6),
                "map50_95": round(float(seg.map), 6),
                "precision": round(float(seg.mp), 6),
                "recall": round(float(seg.mr), 6)},
        "per_class": _per_class(metrics, names),
        "confusion_matrix": _confusion(metrics, names),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1))

    print(f"\n{args.label or args.weights}  [{args.split}, {payload['images']} images]")
    print(f"  Box   mAP@50 {payload['box']['map50']:.4f}   mAP@50-95 {payload['box']['map50_95']:.4f}"
          f"   P {payload['box']['precision']:.4f}  R {payload['box']['recall']:.4f}")
    print(f"  Mask  mAP@50 {payload['seg']['map50']:.4f}   mAP@50-95 {payload['seg']['map50_95']:.4f}"
          f"   P {payload['seg']['precision']:.4f}  R {payload['seg']['recall']:.4f}")
    if payload["per_class"]:
        zero = [n for n, v in payload["per_class"].items() if not v["ap50"]]
        print(f"  classes with AP50 == 0: {len(zero)}/{len(names)}")
        if zero:
            print(f"    {zero}")
    print(f"\n  -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
