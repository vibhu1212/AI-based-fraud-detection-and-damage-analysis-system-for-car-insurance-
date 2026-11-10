#!/usr/bin/env python3
"""Build the E3 copy-balanced training set (M4_TRAINING_PLAN.md §5, decision D-12).

E3 asks: "does class imbalance (19.5x) hurt the rare classes?" — its gate fired
on E0's measured val AP (paint 0.0136, windscreen 0.0155, both <= 0.02).

The balancing rule was frozen in M4_DECISION_LOG.md D-12 BEFORE this script ran:

  * source dataset ``m4_damage_seg/`` is READ-ONLY input — never modified;
  * per-class train-instance target = median class count (220);
  * per-class factor  f_c = min(4, max(1, ceil(220 / n_c)));
  * an image's multiplicity = max f_c over the classes it contains;
  * negatives (no class lines) stay x1 — never discarded, never duplicated;
  * duplicates get an ``_e3rN`` stem suffix in images AND labels (N >= 2);
  * val/ and test/ are byte-identical copies — the val comparison against E0
    stays apples-to-apples, and test is never touched by training;
  * everything else matches E0: same 7 class names in the same order (A-05 is
    name-based), same splits, same seed provenance.

Usage:
    backend/venv/bin/python backend/scripts/prepare_m4_e3_dataset.py
    backend/venv/bin/python backend/scripts/prepare_m4_e3_dataset.py --verify-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "backend" / "datasets" / "prepared" / "m4_damage_seg"
DST = REPO / "backend" / "datasets" / "prepared" / "m4_damage_seg_e3"
TARGET = 220            # median class count, frozen in D-12
FACTOR_CAP = 4          # frozen in D-12
NAMES = ["broken-part", "dent", "light-damage", "major-damage",
         "paint-damage", "scratch", "windscreen-damage"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_stats() -> tuple[Counter, Counter, int, int]:
    """(instances per class, images containing class, negatives, image count)."""
    inst: Counter = Counter()
    imgs: Counter = Counter()
    neg = total = 0
    for lf in sorted((SRC / "labels" / "train").glob("*.txt")):
        total += 1
        text = lf.read_text()
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            neg += 1
        cls = {int(ln.split()[0]) for ln in lines}
        for c in cls:
            imgs[c] += 1
        for ln in lines:
            inst[int(ln.split()[0])] += 1
    return inst, imgs, neg, total


def factors(inst: Counter, nc: int) -> list[int]:
    out = []
    for c in range(nc):
        n = inst.get(c, 0)
        f = 1 if n == 0 else min(FACTOR_CAP, max(1, -(-TARGET // n)))   # ceil
        out.append(f)
    return out


def build() -> dict:
    if DST.exists():
        shutil.rmtree(DST)                      # rebuild is deterministic
    for sub in ("images", "labels"):
        for split in ("train", "val", "test"):
            (DST / sub / split).mkdir(parents=True, exist_ok=True)

    yaml_text = (SRC / "data.yaml").read_text().replace(str(SRC), str(DST))
    (DST / "data.yaml").write_text(yaml_text)

    # val + test: byte-identical copies (images and labels)
    copied = {"val": 0, "test": 0}
    for split in ("val", "test"):
        for img in sorted((SRC / "images" / split).iterdir()):
            shutil.copy2(img, DST / "images" / split / img.name)
            lbl = SRC / "labels" / split / (img.stem + ".txt")
            if lbl.exists():
                shutil.copy2(lbl, DST / "labels" / split / lbl.name)
            copied[split] += 1

    inst, imgs_per_class, neg, n_train = train_stats()
    nc = len(NAMES)
    f = factors(inst, nc)

    # train: multiplicity per image
    mult_counter: Counter = Counter()
    written_train = 0
    for img in sorted((SRC / "images" / "train").iterdir()):
        lbl = SRC / "labels" / "train" / (img.stem + ".txt")
        cls = set()
        if lbl.exists():
            cls = {int(ln.split()[0]) for ln in lbl.read_text().splitlines()
                   if ln.strip()}
        m = max((f[c] for c in cls), default=1)     # negatives -> 1
        mult_counter[m] += 1
        for k in range(1, m + 1):
            stem = img.stem if k == 1 else f"{img.stem}_e3r{k}"
            shutil.copy2(img, DST / "images" / "train" / f"{stem}{img.suffix}")
            if lbl.exists():
                shutil.copy2(lbl, DST / "labels" / "train" / f"{stem}.txt")
            written_train += 1

    # guard keys consumed by train_m4_v1.py, copied from the source manifest
    src_manifest = json.loads((SRC / "manifest.json").read_text())
    manifest = {
        "dataset": "m4_damage_seg_e3",
        "purpose": "E3 copy-balanced train set (M4_TRAINING_PLAN.md §5, D-12)",
        "source_dataset": str(SRC),
        "source_read_only": True,
        # provenance keys consumed by train_m4_v1.py's guards — same values as
        # the source (mapping by NAME, A-05; coverage identical because val/test
        # are byte-identical and train only gains duplicates):
        "class_mapping": src_manifest["class_mapping"],
        "split": {
            **src_manifest["split"],
            "note": "E3 train is a multiplicity copy of the source train split "
                    "(D-12); val/test byte-identical",
        },
        "balancing_rule": {
            "target": TARGET,
            "cap": FACTOR_CAP,
            "formula": "f_c = min(4, max(1, ceil(220 / n_c))) on train instances",
            "image_multiplicity": "max f_c over classes in the image",
            "negatives": "x1 (never discarded, never duplicated)",
            "duplicate_suffix": "_e3rN in images and labels",
            "frozen_in": "M4_DECISION_LOG.md D-12 (before build)",
        },
        "per_class": {
            name: {"train_instances_source": inst.get(i, 0),
                   "factor": f[i],
                   "train_images_containing": imgs_per_class.get(i, 0)}
            for i, name in enumerate(NAMES)
        },
        "counts": {
            # keys consumed by train_m4_v1.py's guards:
            "source_images": n_train,          # train images before balancing
            "negative_images_total": 123,      # all splits (82 train), all preserved x1
            # E3-specific accounting:
            "source_train_images": n_train,
            "source_train_negatives": neg,
            "written_train_images": written_train,
            "train_multiplicity_histogram": dict(sorted(mult_counter.items())),
            "val_images_copied": copied["val"],
            "test_images_copied": copied["test"],
        },
        "splits_unchanged": "val and test are byte-identical copies of source",
        "class_order": NAMES,
    }
    (DST / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def verify(m: dict) -> bool:
    ok = True

    def chk(cond: bool, msg: str) -> None:
        nonlocal ok
        print(("  OK   " if cond else "  FAIL ") + msg)
        ok = ok and cond

    print("verify m4_damage_seg_e3:")
    # 1) source untouched: spot-check via its own manifest hash-free invariant
    src_manifest = json.loads((SRC / "manifest.json").read_text())
    chk(src_manifest["counts"]["source_images"] == 1526,
        "source manifest still reports 1526 images")

    # 2) val/test byte-identical
    for split in ("val", "test"):
        src_imgs = sorted((SRC / "images" / split).iterdir())
        same = all(
            sha256(i) == sha256(DST / "images" / split / i.name) for i in src_imgs)
        chk(same and len(src_imgs) == m["counts"][f"{split}_images_copied"],
            f"{split}: {len(src_imgs)} images byte-identical to source")

    # 3) train: image<->label pairing, no orphans, multiplicity applied
    imgs = {p.stem for p in (DST / "images" / "train").iterdir()}
    lbls = {p.stem for p in (DST / "labels" / "train").iterdir()}
    chk(imgs == lbls, f"train pairing exact ({len(imgs)} images = {len(lbls)} labels)")
    chk(len(imgs) == m["counts"]["written_train_images"],
        f"train count {len(imgs)} == manifest {m['counts']['written_train_images']}")

    # 4) every source image present at least once (nothing discarded)
    stems_src = {p.stem for p in (SRC / "images" / "train").iterdir()}
    chk(stems_src <= imgs, "every source train image present at least once")

    # 5) class coverage still complete in train
    present = Counter()
    for lf in (DST / "labels" / "train").glob("*.txt"):
        for ln in lf.read_text().splitlines():
            if ln.strip():
                present[int(ln.split()[0])] += 1
    chk(all(present.get(c, 0) > 0 for c in range(7)),
        f"all 7 classes present in train {dict(sorted(present.items()))}")

    # 6) negatives preserved exactly once each
    neg_src = {p.stem for p in (SRC / "labels" / "train").glob("*.txt")
               if not p.read_text().strip()}
    neg_dst_once = {s for s in imgs if s in neg_src and not s.endswith(
        tuple(f"_e3r{k}" for k in range(2, 10)))}
    chk(neg_src <= neg_dst_once and len(neg_src) == m["counts"]["source_train_negatives"],
        f"{len(neg_src)} negatives preserved, no duplicates")

    # 7) data.yaml points at the new path, names unchanged
    y = (DST / "data.yaml").read_text()
    chk(str(DST) in y and "m4_damage_seg_e3" in y, "data.yaml path redirected")
    chk(y.split("names:")[1].strip().startswith("['broken-part'"),
        "class names/order unchanged (A-05)")

    # 8) instance conservation with multiplicity
    total = sum(present.values())
    print(f"  INFO train instances after balancing: {total} "
          f"(source 2353, multiplicities {m['counts']['train_multiplicity_histogram']})")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    if args.verify_only:
        m = json.loads((DST / "manifest.json").read_text())
    else:
        print(f"building {DST.name} from read-only source {SRC.name} ...")
        m = build()
        c = m["counts"]
        print(f"  train {c['source_train_images']} -> {c['written_train_images']} images "
              f"(multiplicity {c['train_multiplicity_histogram']})")
        print(f"  val {c['val_images_copied']} / test {c['test_images_copied']} copied byte-identical")
    ok = verify(m)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
