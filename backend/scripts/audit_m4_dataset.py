#!/usr/bin/env python3
"""Phase 4 — M4 dataset audit (read-only over the raw export).

Audits the preserved Roboflow export in
``backend/datasets/m4_roboflow_raw/damage-assesment-ibg3w_v1_yolov8`` WITHOUT
modifying a single byte of it (the tree is chmod 0444/0555), and writes its
findings to ``backend/datasets/m4_audit/``:

  * image/label counts, orphans both ways
  * corrupt / unreadable images, dimension histogram
  * exact-duplicate images (sha256) and duplicate label content
  * per-class instance counts under the Roboflow -> M4 name mapping, including
    the explicit ``Crumpled -> major-damage`` decision (D-01)
  * invalid geometry (out-of-range / zero-area / non-finite boxes), empty labels,
    unknown class ids
  * class imbalance stats
  * split inventory (the export is 100% train: no leakage is possible, but also
    no held-out data — see D-08)
  * class-name comparison: Roboflow vs M4 contract vs the existing checkpoint
  * visual overlays of sampled images (saved as PNG, never as data)

Usage:
    backend/venv/bin/python backend/scripts/audit_m4_dataset.py
    backend/venv/bin/python backend/scripts/audit_m4_dataset.py --overlays 40

The report the user reads is ``M4_DATASET_AUDIT.md`` at the repo root; this
script is its evidence source and emits ``audit_report.json`` next to the
overlays.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "backend" / "datasets" / "m4_roboflow_raw" / "damage-assesment-ibg3w_v1_yolov8"
OUT = REPO / "backend" / "datasets" / "m4_audit"

# ── class contract ──────────────────────────────────────────────────────────
# Roboflow order comes from the export's data.yaml; M4 order is the contract in
# modules/m4_damage/service.py (DAMAGE_CLASSES). Mapping is by NAME, never by
# index (Phase 1 finding A-05): the two orders differ.
ROBOFLOW_NAMES = ["Broken Part", "Crumpled", "Dent", "Light Damage",
                  "Paint Damage", "Scratch", "Windscreen Damage"]
M4_NAMES = ["broken-part", "dent", "light-damage", "major-damage",
            "paint-damage", "scratch", "windscreen-damage"]
# D-01: the single deliberate rename; everything else is a slug conversion.
ROBOFLOW_TO_M4 = {
    "Broken Part": "broken-part",
    "Crumpled": "major-damage",      # <- decision D-01 (user-approved)
    "Dent": "dent",
    "Light Damage": "light-damage",
    "Paint Damage": "paint-damage",
    "Scratch": "scratch",
    "Windscreen Damage": "windscreen-damage",
}
IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def slug(name: str) -> str:
    return name.strip().lower().replace(" ", "-")


# ── scanning ────────────────────────────────────────────────────────────────
def scan(raw: Path) -> dict:
    import cv2

    rep: dict = {"raw_dir": str(raw)}

    imgs = sorted(p for p in raw.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMG_SUFFIXES)
    lbls = sorted(p for p in raw.rglob("*.txt")
                  if p.suffix == ".txt" and "README" not in p.name
                  and p.name != "data.yaml")
    # Roboflow puts README*.txt at the root; exclude non-label txt by directory.
    lbls = [p for p in lbls if p.parent.name == "labels"]
    rep["counts"] = {"images": len(imgs), "labels": len(lbls)}

    img_stems = {p.stem for p in imgs}
    lbl_stems = {p.stem for p in lbls}
    rep["orphans"] = {
        "images_without_label": sorted(img_stems - lbl_stems)[:50],
        "labels_without_image": sorted(lbl_stems - img_stems)[:50],
        "n_images_without_label": len(img_stems - lbl_stems),
        "n_labels_without_image": len(lbl_stems - img_stems),
    }

    # splits present on disk
    splits: collections.Counter = collections.Counter()
    for p in imgs:
        parts = p.relative_to(raw).parts
        splits[parts[0] if len(parts) > 1 else "(flat)"] += 1
    rep["splits_on_disk"] = dict(splits)

    # image integrity + dimensions + exact duplicates
    dims: collections.Counter = collections.Counter()
    corrupt: list[str] = []
    sha_img: dict[str, list[str]] = collections.defaultdict(list)
    small: list[tuple[str, int, int]] = []
    for p in imgs:
        try:
            data = p.read_bytes()
        except OSError as exc:
            corrupt.append(f"{p.name}: unreadable ({exc})")
            continue
        sha_img[hashlib.sha256(data).hexdigest()].append(p.name)
        arr = cv2.imdecode(__import__("numpy").frombuffer(data, __import__("numpy").uint8),
                           cv2.IMREAD_COLOR)
        if arr is None:
            corrupt.append(f"{p.name}: cv2 failed to decode")
            continue
        h, w = arr.shape[:2]
        dims[f"{w}x{h}"] += 1
        if min(h, w) < 320:
            small.append((p.name, w, h))
    rep["image_integrity"] = {
        "corrupt": corrupt,
        "n_corrupt": len(corrupt),
        "dimensions": dict(dims.most_common(20)),
        "n_distinct_dimensions": len(dims),
        "smaller_than_320_on_a_side": small[:20],
        "n_smaller_than_320": len(small),
    }
    dups = {k: v for k, v in sha_img.items() if len(v) > 1}
    rep["duplicate_images"] = {
        "n_groups": len(dups),
        "n_extra_copies": sum(len(v) - 1 for v in dups.values()),
        "groups": [v for v in list(dups.values())[:20]],
    }

    # labels: geometry + classes
    per_class_rf: collections.Counter = collections.Counter()
    unknown_ids: collections.Counter = collections.Counter()
    invalid: list[str] = []
    empty_files: list[str] = []
    n_lines = 0
    areas: list[float] = []          # normalised box area (w*h)
    per_image_boxes: collections.Counter = collections.Counter()
    dup_label_hash: dict[str, list[str]] = collections.defaultdict(list)
    line_shape_bad = 0

    for p in lbls:
        txt = p.read_text(errors="ignore")
        dup_label_hash[hashlib.sha256(txt.encode()).hexdigest()].append(p.name)
        lines = [ln for ln in txt.splitlines() if ln.strip()]
        if not lines:
            empty_files.append(str(p.relative_to(raw)))
            per_image_boxes[p.stem] = 0
            continue
        per_image_boxes[p.stem] = len(lines)
        for i, ln in enumerate(lines, 1):
            parts = ln.split()
            n_lines += 1
            if len(parts) != 5:
                line_shape_bad += 1
                if len(invalid) < 40:
                    invalid.append(f"{p.name}:{i}: expected 5 fields, got {len(parts)}")
                continue
            try:
                cid = int(parts[0])
                x, y, w, h = (float(v) for v in parts[1:])
            except ValueError:
                line_shape_bad += 1
                if len(invalid) < 40:
                    invalid.append(f"{p.name}:{i}: non-numeric fields")
                continue
            if not all(map(__import__("math").isfinite, (x, y, w, h))):
                if len(invalid) < 40:
                    invalid.append(f"{p.name}:{i}: non-finite coordinate")
                continue
            if cid < 0 or cid >= len(ROBOFLOW_NAMES):
                unknown_ids[cid] += 1
                continue
            per_class_rf[ROBOFLOW_NAMES[cid]] += 1
            if w <= 0 or h <= 0:
                if len(invalid) < 40:
                    invalid.append(f"{p.name}:{i}: zero/negative area (w={w}, h={h})")
                continue
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                if len(invalid) < 40:
                    invalid.append(f"{p.name}:{i}: outside [0,1] (x={x}, y={y}, w={w}, h={h})")
                continue
            if x - w / 2 < -1e-6 or y - h / 2 < -1e-6 or x + w / 2 > 1 + 1e-6 or y + h / 2 > 1 + 1e-6:
                if len(invalid) < 40:
                    invalid.append(f"{p.name}:{i}: box escapes image bounds")
                continue
            areas.append(w * h)

    dup_labels = {k: v for k, v in dup_label_hash.items() if len(v) > 1}
    rep["labels"] = {
        "total_lines": n_lines,
        "malformed_lines": line_shape_bad,
        "invalid_geometry_samples": invalid[:40],
        "n_invalid_flagged": len(invalid),
        "empty_label_files": empty_files[:40],
        "n_empty_label_files": len(empty_files),
        "unknown_class_ids": {str(k): v for k, v in unknown_ids.items()},
        "duplicate_label_content_groups": len(dup_labels),
        "images_with_zero_boxes": sum(1 for v in per_image_boxes.values() if v == 0),
        "images_labelled": len(per_image_boxes),
    }

    # class frequencies under the mapping (D-01)
    freq_m4 = collections.Counter()
    for name, n in per_class_rf.items():
        freq_m4[ROBOFLOW_TO_M4.get(name, slug(name))] += n
    total = sum(freq_m4.values()) or 1
    rep["class_frequency"] = {
        "total_instances": total,
        "roboflow": {k: v for k, v in per_class_rf.most_common()},
        "m4_mapped": {k: v for k, v in freq_m4.most_common()},
        "m4_mapped_pct": {k: round(100 * v / total, 2) for k, v in freq_m4.most_common()},
        "imbalance_max_over_min": (
            round(max(freq_m4.values()) / min(freq_m4.values()), 1)
            if freq_m4 and min(freq_m4.values()) else None
        ),
        "mapping": ROBOFLOW_TO_M4,
    }

    # box area distribution (tells us how much a rectangle mask will cover)
    if areas:
        areas.sort()

        def pct(p: float) -> float:
            return round(areas[min(len(areas) - 1, int(p / 100 * len(areas)))], 5)
        rep["box_area_norm"] = {
            "n": len(areas), "min": pct(0), "p25": pct(25), "median": pct(50),
            "p75": pct(75), "p95": pct(95), "max": pct(100),
            "mean": round(sum(areas) / len(areas), 5),
        }

    # per-image box counts (how sparse is the labelling)
    if per_image_boxes:
        vals = sorted(per_image_boxes.values())
        rep["boxes_per_image"] = {
            "min": vals[0], "median": vals[len(vals) // 2], "max": vals[-1],
            "mean": round(sum(vals) / len(vals), 2),
            "images": len(vals),
        }

    return rep


# ── class-contract comparison ───────────────────────────────────────────────
def class_contract() -> dict:
    ckpt_names = None
    ckpt_path = (REPO / "backend" / "runs" / "damage_seg" /
                 "yolo11l_damage_seg_local" / "weights" / "best.pt")
    if ckpt_path.exists():
        try:
            from ultralytics import YOLO

            ckpt_names = YOLO(str(ckpt_path)).names
            ckpt_names = [ckpt_names[k] for k in sorted(ckpt_names)]
        except Exception as exc:                       # noqa: BLE001
            ckpt_names = f"<unreadable: {type(exc).__name__}: {exc}>"

    m4_contract = None
    svc = REPO / "modules" / "m4_damage" / "service.py"
    if svc.exists():
        import re

        txt = svc.read_text(errors="ignore")
        m = re.search(r"DAMAGE_CLASSES\s*=\s*\[(.*?)\]", txt, re.S)
        if m:
            m4_contract = re.findall(r"['\"]([^'\"]+)['\"]", m.group(1))

    rf_mapped = [ROBOFLOW_TO_M4.get(n, slug(n)) for n in ROBOFLOW_NAMES]
    positional_ok = (ckpt_names == rf_mapped) if isinstance(ckpt_names, list) else None

    return {
        "roboflow_export_order": ROBOFLOW_NAMES,
        "roboflow_export_mapped_to_m4": rf_mapped,
        "m4_service_contract": m4_contract,
        "existing_checkpoint_names": ckpt_names,
        "orders_identical": positional_ok,
        "note": ("index-wise comparison; A-05 requires mapping BY NAME because "
                 "the orders differ (Crumpled sits at index 1 in the export but "
                 "major-damage is index 3 in the checkpoint)"),
    }


# ── overlays ────────────────────────────────────────────────────────────────
def overlays(raw: Path, n: int, seed: int = 42) -> list[str]:
    import cv2
    import numpy as np

    rng = random.Random(seed)
    imgs = sorted(p for p in raw.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMG_SUFFIXES)
    if not imgs:
        return []
    sample = rng.sample(imgs, min(n, len(imgs)))
    odir = OUT / "overlays"
    odir.mkdir(parents=True, exist_ok=True)
    palette = {name: (60 + 30 * i % 255, 200 - 25 * i % 200, 90 + 20 * i % 160)
               for i, name in enumerate(ROBOFLOW_NAMES)}

    written = []
    for p in sample:
        arr = cv2.imread(str(p))
        if arr is None:
            continue
        h, w = arr.shape[:2]
        lbl = p.with_suffix(".txt")
        if not lbl.exists():                      # Roboflow keeps them apart
            lbl = p.parent.parent / "labels" / (p.stem + ".txt")
        if lbl.exists():
            for ln in lbl.read_text(errors="ignore").splitlines():
                f = ln.split()
                if len(f) != 5:
                    continue
                try:
                    cid = int(f[0])
                    cx, cy, bw, bh = (float(v) for v in f[1:])
                except ValueError:
                    continue
                if cid < 0 or cid >= len(ROBOFLOW_NAMES):
                    continue
                name = ROBOFLOW_NAMES[cid]
                x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                col = palette[name]
                cv2.rectangle(arr, (x1, y1), (x2, y2), col, 2)
                # rectangle mask outline (dashed-corner style: thicker corners)
                cv2.line(arr, (x1, y1), (min(x1 + 18, x2), y1), col, 4)
                cv2.line(arr, (x2, y2), (max(x2 - 18, x1), y2), col, 4)
                tag = f"{name} -> {ROBOFLOW_TO_M4[name]}"
                cv2.putText(arr, tag, (x1, max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
        out = odir / f"overlay_{p.stem[:60]}.png"
        cv2.imwrite(str(out), arr)
        written.append(str(out.relative_to(REPO)))
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--overlays", type=int, default=24,
                    help="number of sample overlays to render (0 = none)")
    args = ap.parse_args()

    if not args.raw.is_dir():
        print(f"[FAIL] raw export not found: {args.raw}")
        return 1

    # never write into the original
    if str(args.out).startswith(str(args.raw)):
        print("[FAIL] refusing to write inside the read-only raw export")
        return 1

    print(f"auditing (read-only): {args.raw}")
    rep = scan(args.raw)
    rep["class_contract"] = class_contract()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.overlays:
        rep["overlays"] = overlays(args.raw, args.overlays)

    # the raw tree must be byte-identical after the audit: assert read-only.
    # Checked on OWNER bits (0o222 == any write bit anywhere), because a check
    # that only inspects the "others" field passed while the top directory was
    # still owner-writable — found by a manual stat, so the test was strengthened
    # rather than the finding being quietly accepted.
    tree = [args.raw] + [p for p in args.raw.rglob("*")]
    writable = [str(p.relative_to(args.raw) if p != args.raw else p)
                for p in tree if p.stat().st_mode & 0o222]
    rep["raw_readonly"] = not writable
    rep["raw_writable_paths"] = writable[:20]

    path = args.out / "audit_report.json"
    path.write_text(json.dumps(rep, indent=1, default=str))
    print(f"\nreport: {path}")

    c = rep["counts"]
    print(f"images={c['images']} labels={c['labels']} "
          f"orphans(img-no-lbl={rep['orphans']['n_images_without_label']}, "
          f"lbl-no-img={rep['orphans']['n_labels_without_image']})")
    print(f"corrupt images: {rep['image_integrity']['n_corrupt']} | "
          f"duplicate image groups: {rep['duplicate_images']['n_groups']}")
    print(f"labels: lines={rep['labels']['total_lines']} "
          f"malformed={rep['labels']['malformed_lines']} "
          f"empty_files={rep['labels']['n_empty_label_files']} "
          f"zero_box_images={rep['labels']['images_with_zero_boxes']}")
    cf = rep["class_frequency"]
    print(f"instances={cf['total_instances']} imbalance(max/min)={cf['imbalance_max_over_min']}")
    print("per-class (m4 names):", cf["m4_mapped"])
    print("class contract orders identical:", rep["class_contract"]["orders_identical"])
    print("overlays:", len(rep.get("overlays", [])))
    print("raw tree still read-only:", rep["raw_readonly"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
