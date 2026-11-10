#!/usr/bin/env python3
"""Phase 4/5 — prepare the M4 training dataset from the read-only Roboflow export.

What it does (all writes go to a NEW directory; ``m4_roboflow_raw`` is never
touched — the source tree stays chmod 0444/0555):

  1. Reads the 1,526 images + 1,526 bbox label files of v1.
  2. Applies the **name-based** class mapping Roboflow -> M4
     (``Crumpled -> major-damage``, decision D-01). Indices are never reused:
     the export order and the M4 contract order differ (audit §2.5, finding A-05).
  3. Derives a **rectangle mask polygon** for every box (decision D-03): the 4
     corners of the bbox, written as a YOLO-seg line
     ``<m4_class_id> x1 y1 x2 y2 x3 y3 x4 y4`` so Ultralytics ``task=segment``
     can train on it. ``--mask-source bbox`` is the only mode in this version and
     is recorded in the manifest; the raw 5-value labels stay available, so this
     step is fully reversible.
  4. Creates the held-out split the export lacks (decision D-08):
     seeded shuffle, 64/16/20 train/val/test (M3 convention), then a
     class-coverage repair so **every** class appears in train, val and test.
     The 123 empty (negative) images are kept and split like any other.
  5. Writes ``images/<split>``, ``labels/<split>``, ``data.yaml`` (M4 class
     order), ``split.json`` and ``manifest.json`` with counts, per-class
     coverage, the bidirectional mapping and the seed.

Usage:
    backend/venv/bin/python backend/scripts/prepare_m4_dataset.py --seed 42
    backend/venv/bin/python backend/scripts/prepare_m4_dataset.py --seed 42 --force
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "backend" / "datasets" / "m4_roboflow_raw" / "damage-assesment-ibg3w_v1_yolov8"
OUT = REPO / "backend" / "datasets" / "prepared" / "m4_damage_seg"

SPLIT_RATIOS = {"train": 0.64, "val": 0.16, "test": 0.20}   # M3 convention

# Roboflow export order (data.yaml of v1)
ROBOFLOW_NAMES = ["Broken Part", "Crumpled", "Dent", "Light Damage",
                  "Paint Damage", "Scratch", "Windscreen Damage"]
# M4 contract order (modules/m4_damage/service.py DAMAGE_CLASSES == ckpt .names)
M4_NAMES = ["broken-part", "dent", "light-damage", "major-damage",
            "paint-damage", "scratch", "windscreen-damage"]
# D-01 — the single deliberate rename, applied by NAME.
ROBOFLOW_TO_M4 = {"Broken Part": "broken-part", "Crumpled": "major-damage",
                  "Dent": "dent", "Light Damage": "light-damage",
                  "Paint Damage": "paint-damage", "Scratch": "scratch",
                  "Windscreen Damage": "windscreen-damage"}

M4_ID = {name: i for i, name in enumerate(M4_NAMES)}          # target ids
RF_TO_M4_ID = {i: M4_ID[ROBOFLOW_TO_M4[ROBOFLOW_NAMES[i]]]   # source id -> target id
               for i in range(len(ROBOFLOW_NAMES))}
IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# splitting (mirrors prepare_m3_roboflow.split_stems / repair_rare_class_coverage)
# --------------------------------------------------------------------------- #
def split_stems(stems: list[str], seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    shuffled = sorted(stems)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * SPLIT_RATIOS["train"])
    n_val = int(n * SPLIT_RATIOS["val"])
    return {s: ("train" if i < n_train else "val" if i < n_train + n_val else "test")
            for i, s in enumerate(shuffled)}


def repair_class_coverage(assignment: dict[str, str],
                          label_of: dict[str, list[str]]) -> list[dict]:
    """Guarantee every M4 class is present in train, val and test.

    Same donor rule as M3: a donor must keep at least one instance of the class,
    and nothing may ever be removed from train (owner rule — training must see
    every class).
    """
    def counts() -> dict[str, dict[int, list[str]]]:
        acc = {s: collections.defaultdict(list) for s in SPLIT_RATIOS}
        for stem, sp in assignment.items():
            for ln in label_of.get(stem, []):
                parts = ln.split()
                if len(parts) == 9:                       # rectangle mask line
                    acc[sp][int(parts[0])].append(stem)
                elif len(parts) == 5:                     # raw bbox line
                    acc[sp][RF_TO_M4_ID[int(parts[0])]].append(stem)
        return acc

    moves: list[dict] = []
    for target in ("val", "test"):
        other = "test" if target == "val" else "val"
        for cls in range(len(M4_NAMES)):
            cur = counts()
            if cur[target][cls]:
                continue
            for src in ("train", other):
                if len(cur[src][cls]) - 1 < 1:
                    continue
                stem = cur[src][cls][0]
                assignment[stem] = target
                moves.append({"class": M4_NAMES[cls], "from": src,
                              "to": target, "stem": stem})
                break

    final = counts()
    empty_train = [M4_NAMES[c] for c in range(len(M4_NAMES)) if not final["train"][c]]
    if empty_train:
        raise RuntimeError(f"classes with no training instances: {empty_train}")
    return moves


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true",
                    help="replace an existing prepared dataset (raw is never affected)")
    ap.add_argument("--mask-source", choices=["bbox"], default="bbox",
                    help="mask derivation mode; 'bbox' = 4-corner rectangle (D-03)")
    args = ap.parse_args()

    if not args.raw.is_dir():
        print(f"[FAIL] raw export missing: {args.raw}")
        return 1
    if str(args.out).startswith(str(args.raw)):
        print("[FAIL] refusing to write inside the read-only raw export")
        return 1
    if args.out.exists():
        if not args.force:
            print(f"[FAIL] {args.out} exists — pass --force to rebuild it")
            return 1
        shutil.rmtree(args.out)

    imgs = sorted(p for p in (args.raw / "train" / "images").rglob("*")
                  if p.suffix.lower() in IMG_SUFFIXES)
    lbl_dir = args.raw / "train" / "labels"
    lbls = {p.stem: p for p in lbl_dir.glob("*.txt")}
    stems = [p.stem for p in imgs]
    print(f"source: {len(imgs)} images, {len(lbls)} label files (read-only)")

    missing = [s for s in stems if s not in lbls]
    if missing:
        print(f"[FAIL] {len(missing)} images lack a label file (first: {missing[:3]})")
        return 1

    # ---- parse labels -> (m4_class_id, raw bbox) per line ------------------ #
    lines_of: dict[str, list[str]] = {}
    polygon_lines: dict[str, list[str]] = {}
    dropped: list[str] = []
    n_raw = n_mask = 0
    for stem in stems:
        raw_txt = lbls[stem].read_text(errors="ignore")
        out_lines: list[str] = []
        for ln in raw_txt.splitlines():
            f = ln.split()
            if len(f) != 5:
                if ln.strip():
                    dropped.append(f"{stem}: {ln[:60]}")
                continue
            try:
                rf_id = int(f[0])
                x, y, w, h = (float(v) for v in f[1:])
            except ValueError:
                dropped.append(f"{stem}: {ln[:60]}")
                continue
            if rf_id not in RF_TO_M4_ID:
                dropped.append(f"{stem}: unknown class id {rf_id}")
                continue
            if not (0 < w <= 1 and 0 < h <= 1):
                dropped.append(f"{stem}: non-positive/oversize box w={w} h={h}")
                continue
            n_raw += 1
            # rectangle mask: 4 corners of the normalised bbox (D-03)
            x1, y1 = x - w / 2, y - h / 2
            x2, y2 = x + w / 2, y - h / 2
            x3, y3 = x + w / 2, y + h / 2
            x4, y4 = x - w / 2, y + h / 2
            coords = [min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2, x3, y3, x4, y4)]
            out_lines.append(f"{RF_TO_M4_ID[rf_id]} " +
                             " ".join(f"{c:.6f}" for c in coords))
            n_mask += 1
        lines_of[stem] = out_lines
        polygon_lines[stem] = out_lines
    if dropped:
        print(f"[WARN] dropped {len(dropped)} unusable lines (first 5): {dropped[:5]}")

    # ---- split ------------------------------------------------------------- #
    assignment = split_stems(sorted(stems), args.seed)
    moves = repair_class_coverage(assignment, lines_of)
    print(f"split seed={args.seed} ratios={SPLIT_RATIOS} "
          f"-> counts={dict(collections.Counter(assignment.values()))}")
    print(f"coverage repair moves: {len(moves)}")

    # ---- write the prepared copy ------------------------------------------ #
    for split in SPLIT_RATIOS:
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)

    per_split: dict[str, dict] = {s: {"images": 0, "labels": 0, "instances": 0,
                                      "negative_images": 0}
                                  for s in SPLIT_RATIOS}
    per_class_split: dict[str, dict] = {s: collections.Counter() for s in SPLIT_RATIOS}
    copied_bytes = 0
    img_by_stem = {p.stem: p for p in imgs}

    for stem in stems:
        split = assignment[stem]
        src_img = img_by_stem[stem]
        dst_img = args.out / "images" / split / src_img.name
        dst_lbl = args.out / "labels" / split / f"{stem}.txt"
        shutil.copy2(src_img, dst_img)              # copy, never move
        copied_bytes += dst_img.stat().st_size
        txt = "\n".join(polygon_lines[stem])
        dst_lbl.write_text(txt + ("\n" if txt else ""))
        per_split[split]["images"] += 1
        if txt:
            per_split[split]["labels"] += 1
            per_split[split]["instances"] += len(polygon_lines[stem])
            for ln in polygon_lines[stem]:
                per_class_split[split][M4_NAMES[int(ln.split()[0])]] += 1
        else:
            per_split[split]["negative_images"] += 1

    # data.yaml in M4 contract order
    data_yaml = (args.out / "data.yaml")
    data_yaml.write_text(
        "path: " + str(args.out) + "\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        f"nc: {len(M4_NAMES)}\n"
        "names: [" + ", ".join(f"'{n}'" for n in M4_NAMES) + "]\n"
    )

    # ---- manifest ---------------------------------------------------------- #
    coverage_ok = {s: sorted(per_class_split[s]) == sorted(M4_NAMES)
                   for s in SPLIT_RATIOS}
    manifest = {
        "dataset": "m4_damage_seg",
        "created_for": "M4 retraining (phases 4-12)",
        "source": {
            "provider": "Roboflow",
            "workspace": "anubhavs-workspace-8ocqt",
            "project": "damage-assesment-ibg3w",
            "version": 1,
            "project_type": "object-detection",
            "export_format": "yolov8",
            "raw_dir": str(args.raw),
            "raw_readonly": True,
            "raw_zip_sha256": "da90b7e255146268… (full value in "
                              "damage-assesment-ibg3w_v1_yolov8_download_manifest.json)",
            "license": "CC BY 4.0",
        },
        "class_mapping": {
            "policy": "by NAME, never by index (finding A-05)",
            "roboflow_order": ROBOFLOW_NAMES,
            "m4_order": M4_NAMES,
            "forward": ROBOFLOW_TO_M4,
            "reverse": {v: k for k, v in ROBOFLOW_TO_M4.items()},
            "note": "Crumpled -> major-damage is decision D-01 (user-approved); "
                    "it is the only semantic rename",
        },
        "masks": {
            "source": args.mask_source,
            "derivation": "4-corner rectangle polygon of each bbox (decision D-03)",
            "ground_truth": "bbox-only upstream: COCO export had 0 polygons in "
                            "3,685 instances; no -seg format exists for this "
                            "project type",
            "consequence": "mask IoU ~= box IoU; polygon-quality claims are NOT "
                           "supportable from this ground truth",
            "reversible": "raw 5-value labels remain in m4_roboflow_raw",
        },
        "split": {
            "seed": args.seed,
            "ratios": SPLIT_RATIOS,
            "counts": per_split,
            "coverage_repair_moves": moves,
            "class_coverage_complete": coverage_ok,
            "per_class_instances": {s: dict(per_class_split[s]) for s in SPLIT_RATIOS},
        },
        "counts": {
            "source_images": len(stems),
            "source_instances_raw_bbox": n_raw,
            "written_instances_rectangle_mask": n_mask,
            "dropped_lines": len(dropped),
            "negative_images_total": sum(v["negative_images"] for v in per_split.values()),
            "copied_bytes": copied_bytes,
        },
        "config": {"seed": args.seed, "split_ratios": SPLIT_RATIOS,
                   "mask_source": args.mask_source},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))

    # ---- verify ------------------------------------------------------------- #
    problems: list[str] = []
    # raw source untouched: assert no write bit anywhere in the preserved export
    raw_tree = [args.raw] + [p for p in args.raw.rglob("*")]
    raw_writable = [str(p) for p in raw_tree if p.stat().st_mode & 0o222]
    if raw_writable:
        problems.append(f"raw export has {len(raw_writable)} writable paths "
                        f"(first: {raw_writable[:3]})")
    for split in SPLIT_RATIOS:
        n_i = len(list((args.out / "images" / split).iterdir()))
        n_l = len(list((args.out / "labels" / split).iterdir()))
        if n_i != per_split[split]["images"]:
            problems.append(f"{split}: {n_i} images on disk vs manifest "
                            f"{per_split[split]['images']}")
        if n_l != per_split[split]["images"]:
            problems.append(f"{split}: {n_l} label files vs {n_i} images")
        if not coverage_ok[split]:
            missing_cls = sorted(set(M4_NAMES) - set(per_class_split[split]))
            problems.append(f"{split}: missing classes {missing_cls}")
    total_img = sum(v["images"] for v in per_split.values())
    if total_img != len(stems):
        problems.append(f"total images {total_img} != source {len(stems)}")

    print("\nprepared:")
    for s, d in per_split.items():
        print(f"  {s}: {d}")
    print(f"  class coverage (train/val/test all 7): "
          f"{coverage_ok['train']}/{coverage_ok['val']}/{coverage_ok['test']}")
    print(f"  raw source untouched (no write bits anywhere): "
          f"{not raw_writable}")
    print(f"manifest: {args.out / 'manifest.json'}")
    if problems:
        print("[FAIL]")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"[OK] prepared dataset at {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
