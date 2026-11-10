#!/usr/bin/env python3
"""Phase 10 — side-by-side visual comparison of baseline vs retrained M4.

Renders, for the same held-out images:
  * the ground-truth rectangle masks (D-03) drawn on the image,
  * predictions from the **baseline** checkpoint,
  * predictions from the **retrained** checkpoint,

stacked vertically with a labelled banner, so the improvement (or its absence)
can be seen rather than asserted. Numbers come from the Phase 5 / Phase 9 JSONs;
this script only adds the pictures.

Nothing here writes into any dataset: outputs go to
``backend/runs/damage_seg/comparisons/``.

Usage:
    backend/venv/bin/python backend/scripts/compare_m4_visuals.py \
        --split test --n 12 --seed 7
    backend/venv/bin/python backend/scripts/compare_m4_visuals.py --split test \
        --baseline .../eval_baseline_v0_test.json   # read the recorded metrics
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "backend"
DATA = BACKEND / "datasets" / "prepared" / "m4_damage_seg"
BASELINE = BACKEND / "runs" / "damage_seg" / "yolo11l_damage_seg_local" / "weights" / "best.pt"
TRAINED = BACKEND / "runs" / "damage_seg" / "m4_yolo11l_seg_v1" / "weights" / "best.pt"
OUT = BACKEND / "runs" / "damage_seg" / "comparisons"

GT_COLOR = (255, 215, 0)        # gold: ground truth
BASE_COLOR = (60, 60, 230)      # red-ish: baseline
NEW_COLOR = (0, 200, 90)        # green: retrained
BANNER = (24, 24, 24)


def load_names() -> list[str]:
    import yaml
    names = yaml.safe_load((DATA / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    return list(names)


def draw_gt(img, label_path: Path, names: list[str]):
    """Ground truth = the rectangle polygon stored in the prepared label file."""
    import cv2
    import numpy as np

    if not label_path.exists():
        return img, 0
    n = 0
    for ln in label_path.read_text(errors="ignore").splitlines():
        f = ln.split()
        if len(f) != 9:                      # <cls> x1 y1 ... x4 y4
            continue
        cid = int(f[0])
        pts = np.array([[float(f[1 + 2 * i]), float(f[2 + 2 * i])] for i in range(4)])
        h, w = img.shape[:2]
        pix = (pts * [w, h]).astype(np.int32)
        cv2.polylines(img, [pix], True, GT_COLOR, 2, cv2.LINE_AA)
        label = names[cid] if 0 <= cid < len(names) else str(cid)
        cv2.putText(img, f"GT {label}", (int(pix[0][0]), max(14, int(pix[0][1]) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, GT_COLOR, 1, cv2.LINE_AA)
        n += 1
    return img, n


def draw_pred(img, model, names: list[str], color, title: str, conf: float):
    import cv2

    if model is None:
        cv2.putText(img, f"{title}: weights not available (training pending)",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        return img, 0
    res = model.predict(img, conf=conf, iou=0.45, imgsz=640, verbose=False)[0]
    n = 0
    if res.boxes is not None and len(res.boxes):
        for b in res.boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            cid = int(b.cls[0])
            cf = float(b.conf[0])
            name = names[cid] if 0 <= cid < len(names) else str(cid)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, f"{name} {cf:.2f}", (x1, max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            if res.masks is not None and getattr(res.masks, "xy", None) is not None \
                    and len(res.masks.xy) > n:
                import numpy as np
                poly = np.array(res.masks.xy[n], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [poly], True, color, 1, cv2.LINE_AA)
            n += 1
    cv2.putText(img, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return img, n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=12, help="images to render")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--conf", type=float, default=0.15,
                    help="display threshold; same value as M4's CONF_THRESHOLD")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--weights", type=Path, default=TRAINED,
                    help="retrained checkpoint to render (default: E0 best.pt)")
    ap.add_argument("--tag", default="trained",
                    help="label used in filenames/metrics lookup so E3 renders "
                         "(--tag e3) never overwrite E0's comparison files")
    args = ap.parse_args()

    import cv2

    from ultralytics import YOLO

    names = load_names()
    img_dir = DATA / "images" / args.split
    lbl_dir = DATA / "labels" / args.split
    imgs = sorted(p for p in img_dir.iterdir()
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not imgs:
        print(f"[FAIL] no images in {img_dir}")
        return 1

    rng = random.Random(args.seed)
    sample = rng.sample(imgs, min(args.n, len(imgs)))

    # filename prefix: default tag keeps E0's original names (backward
    # compatible); any other tag (e3) writes alongside, never overwriting.
    prefix = "" if args.tag == "trained" else f"{args.tag}_"
    run_label = ("m4_yolo11l_seg_v1" if args.tag == "trained"
                 else f"m4_yolo11l_seg_{args.tag}")

    base_model = YOLO(str(BASELINE)) if BASELINE.exists() else None
    new_model = YOLO(str(args.weights)) if args.weights.exists() else None
    print(f"baseline: {'loaded' if base_model else 'MISSING (' + str(BASELINE) + ')'}")
    print(f"retrained ({run_label}): "
          f"{'loaded' if new_model else 'MISSING — ' + str(args.weights)}")

    # recorded metrics, so the picture carries its numbers
    metrics = {}
    for tag, path in (("baseline", BACKEND / "runs" / "damage_seg" /
                       f"eval_baseline_v0_{args.split}.json"),
                      ("trained", BACKEND / "runs" / "damage_seg" /
                       f"eval_{args.tag}_{args.split}.json")):
        if path.exists():
            d = json.loads(path.read_text())
            metrics[tag] = (f"box mAP50 {d['box']['map50']:.4f} | "
                            f"mask mAP50 {d['seg']['map50']:.4f}")

    args.out.mkdir(parents=True, exist_ok=True)
    written = []
    for p in sample:
        gt = cv2.imread(str(p))
        if gt is None:
            continue
        base = gt.copy()
        new = gt.copy()

        gt, n_gt = draw_gt(gt, lbl_dir / (p.stem + ".txt"), names)
        _, n_b = draw_pred(base, base_model, names, BASE_COLOR,
                           "BASELINE (old checkpoint)", args.conf)
        _, n_n = draw_pred(new, new_model, names, NEW_COLOR,
                           f"RETRAINED ({run_label})", args.conf)

        panels = []
        for img, banner in (
            (gt, f"GROUND TRUTH (rectangle masks, D-03)  instances={n_gt}"),
            (base, "BASELINE  " + metrics.get("baseline", "metrics: run eval_m4.py first")),
            (new, "RETRAINED  " + metrics.get("trained", "metrics: run eval_m4.py after training")),
        ):
            strip = __import__("numpy").full((34, img.shape[1], 3), BANNER, dtype="uint8")
            cv2.putText(strip, banner, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            panels.append(__import__("numpy").vstack([strip, img]))

        import numpy as np
        stacked = np.vstack(panels)
        out = args.out / f"{prefix}{args.split}_{p.stem[:60]}.png"
        cv2.imwrite(str(out), stacked)
        written.append(str(out))
        print(f"  {p.name}: GT {n_gt} | baseline {n_b} | retrained {n_n} -> {out.name}")

    manifest = {
        "split": args.split, "n": len(written), "seed": args.seed,
        "conf_threshold": args.conf, "tag": args.tag,
        "baseline_weights": str(BASELINE), "baseline_exists": BASELINE.exists(),
        "trained_weights": str(args.weights),
        "trained_exists": args.weights.exists(),
        "metrics": metrics,
        "outputs": [str(w) for w in written],
        "note": "predictions drawn at the same conf for both models",
    }
    (args.out / f"comparison_{prefix}{args.split}_manifest.json").write_text(
        json.dumps(manifest, indent=1))
    print(f"\n{len(written)} comparisons -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
