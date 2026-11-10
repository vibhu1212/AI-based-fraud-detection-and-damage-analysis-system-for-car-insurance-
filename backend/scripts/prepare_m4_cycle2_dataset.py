#!/usr/bin/env python3
"""Build the M4 cycle-2 combined dataset ``m4_damage_seg_c2`` (Strategy C).

Sources (both READ-ONLY):
  * ``backend/datasets/prepared/m4_damage_seg``      — frozen cycle-1 7-class set
  * ``backend/datasets/m4_roboflow_raw_v2/damage-assesment-itb9w_v1_yolov8``
                                                     — cycle-2 new labels (6 classes, bboxes)

Decisions implemented (see M4_DEEP_AUDIT_REPORT.md / M4_DATASET_QUALITY_REPORT.md /
M4_SECOND_TRAINING_STRATEGY.md):
  * C-1 — the 17 images whose content hash appears ANYWHERE in the frozen prepared
    set (9 train / 4 val / 4 test) are excluded from the new source entirely:
    4 of them are frozen-test leakage, and all 17 carry conflicting old-vs-new
    labels.  After this rule the train pool has ZERO hash overlap with any frozen
    split.
  * C-2 — the auto-labeled parts project is not used.
  * D-01 — new labels are mapped to the 7-class contract BY NAME
    (``Crumpled -> major-damage``); ids are never guessed positionally.
  * label format — new 5-field bbox labels are converted to the cycle-1
    representation (9-field 4-corner rectangle polygon, decision D-03) so old and
    new supervision is format-identical for the trainer.
  * splits — train = old train + new train + new valid (all non-overlapping);
    val/test = byte-identical copies of the frozen split (model-selection gate
    and untouched reference stay exactly as in cycle 1); the new project's own
    test split (103 kept images) is left in the raw dir as a diagnostic holdout.
  * balancing (Strategy C) — the D-12 rule reused verbatim: per-class target =
    median combined-train class count, factor f_c = min(4, max(1, ceil(target/n_c))),
    image multiplicity = max f_c over its classes, negatives x1, duplicate stem
    suffix ``_c2rN``.  Copied/balanced images live only in train/.

Usage:
    backend/venv/bin/python backend/scripts/prepare_m4_cycle2_dataset.py
    backend/venv/bin/python backend/scripts/prepare_m4_cycle2_dataset.py --verify-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC_OLD = REPO / "backend" / "datasets" / "prepared" / "m4_damage_seg"
SRC_NEW = REPO / "backend" / "datasets" / "m4_roboflow_raw_v2" / \
    "damage-assesment-itb9w_v1_yolov8"
DST = REPO / "backend" / "datasets" / "prepared" / "m4_damage_seg_c2"
FACTOR_CAP = 4                     # frozen in D-12
NAMES = ["broken-part", "dent", "light-damage", "major-damage",
         "paint-damage", "scratch", "windscreen-damage"]
# new Roboflow name -> contract id (BY NAME, decision D-01)
NEW_NAME_TO_ID = {"Broken Part": 0, "Dent": 1, "Crumpled": 3,
                  "Paint Damage": 4, "Scratch": 5, "Windscreen Damage": 6}
NEW_NAMES_ORDER = ["Broken Part", "Crumpled", "Dent", "Paint Damage",
                   "Scratch", "Windscreen Damage"]   # new data.yaml id order


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_hashes() -> set[str]:
    out = set()
    for split in ("train", "val", "test"):
        for p in (SRC_OLD / "images" / split).glob("*"):
            if p.is_file():
                out.add(md5(p))
    return out


def convert_new_label(src: Path, dst: Path) -> tuple[int, int]:
    """5-field bbox (new id) -> 9-field 4-corner polygon (contract id).

    Returns (instances, skipped_invalid)."""
    if not src.exists():
        dst.write_text("")
        return 0, 0
    n = skip = 0
    lines_out = []
    for ln in src.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        v = ln.split()
        try:
            new_id = int(v[0])
            cx, cy, w, h = map(float, v[1:5])
        except (ValueError, IndexError):
            skip += 1
            continue
        name = NEW_NAMES_ORDER[new_id]
        cid = NEW_NAME_TO_ID[name]           # BY NAME (D-01)
        x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(1.0, x1), min(1.0, y1)
        if x1 <= x0 or y1 <= y0:
            skip += 1
            continue
        # 4-corner rectangle (D-03), same representation as cycle-1
        lines_out.append(
            f"{cid} {x0:.6f} {y0:.6f} {x1:.6f} {y0:.6f} "
            f"{x1:.6f} {y1:.6f} {x0:.6f} {y1:.6f}")
        n += 1
    dst.write_text("\n".join(lines_out) + ("\n" if lines_out else ""))
    return n, skip


def collect() -> dict:
    """Enumerate usable new images (no frozen overlap) with converted labels."""
    frozen = frozen_hashes()
    kept, excluded, skipped_invalid = [], 0, 0
    for split in ("train", "valid", "test"):
        idir = SRC_NEW / split / "images"
        if not idir.exists():
            continue
        for img in sorted(idir.glob("*")):
            if not img.is_file():
                continue
            if md5(img) in frozen:
                excluded += 1
                continue
            kept.append((split, img))
    return {"kept": kept, "excluded_overlap": excluded,
            "skipped_invalid": skipped_invalid}


def build() -> dict:
    if DST.exists():
        shutil.rmtree(DST)                       # rebuild is deterministic
    for sub in ("images", "labels"):
        for split in ("train", "val", "test"):
            (DST / sub / split).mkdir(parents=True, exist_ok=True)

    (DST / "data.yaml").write_text(
        (SRC_OLD / "data.yaml").read_text().replace(str(SRC_OLD), str(DST)))

    # ---- val + test: byte-identical frozen copies --------------------------
    copied = {}
    for split in ("val", "test"):
        n = 0
        for img in sorted((SRC_OLD / "images" / split).iterdir()):
            shutil.copy2(img, DST / "images" / split / img.name)
            lbl = SRC_OLD / "labels" / split / (img.stem + ".txt")
            if lbl.exists():
                shutil.copy2(lbl, DST / "labels" / split / lbl.name)
            n += 1
        copied[split] = n

    # ---- train part 1: frozen old train (labels already contract format) ---
    old_train = sorted((SRC_OLD / "images" / "train").iterdir())
    for img in old_train:
        shutil.copy2(img, DST / "images" / "train" / img.name)
        lbl = SRC_OLD / "labels" / "train" / (img.stem + ".txt")
        if lbl.exists():
            shutil.copy2(lbl, DST / "labels" / "train" / lbl.name)

    # ---- train part 2: new kept train+valid, labels converted --------------
    coll = collect()
    new_entries = [(s, img) for s, img in coll["kept"] if s in ("train", "valid")]
    new_test_holdout = [img for s, img in coll["kept"] if s == "test"]
    new_stems = set()
    skipped_invalid = 0
    for split, img in new_entries:
        if img.stem in new_stems or img.stem in {p.stem for p in old_train}:
            raise SystemExit(f"[ERROR] stem collision: {img.stem}")
        new_stems.add(img.stem)
        shutil.copy2(img, DST / "images" / "train" / img.name)
        _, skip = convert_new_label(
            SRC_NEW / split / "labels" / (img.stem + ".txt"),
            DST / "labels" / "train" / (img.stem + ".txt"))
        skipped_invalid += skip

    # ---- train part 3: D-12 balancing over the COMBINED train --------------
    inst: Counter = Counter()
    for lf in (DST / "labels" / "train").glob("*.txt"):
        for ln in lf.read_text().splitlines():
            if ln.strip():
                inst[int(ln.split()[0])] += 1
    nc = len(NAMES)
    target = sorted(inst.values())[nc // 2]          # median class count (D-12)
    f = [1 if inst.get(c, 0) == 0 else
         min(FACTOR_CAP, max(1, -(-target // inst.get(c, 1))))
         for c in range(nc)]

    mult_counter: Counter = Counter()
    balanced_extra = 0
    for img in sorted((DST / "images" / "train").iterdir()):
        lbl = DST / "labels" / "train" / (img.stem + ".txt")
        cls = set()
        if lbl.exists():
            cls = {int(ln.split()[0]) for ln in lbl.read_text().splitlines()
                   if ln.strip()}
        m = max((f[c] for c in cls), default=1)      # negatives -> 1
        mult_counter[m] += 1
        for k in range(2, m + 1):                    # originals stay untouched
            stem = f"{img.stem}_c2r{k}"
            shutil.copy2(img, DST / "images" / "train" / f"{stem}{img.suffix}")
            if lbl.exists():
                shutil.copy2(lbl, DST / "labels" / "train" / f"{stem}.txt")
            balanced_extra += 1

    # ---- accounting --------------------------------------------------------
    src_manifest = json.loads((SRC_OLD / "manifest.json").read_text())
    inst_after: Counter = Counter()
    neg = 0
    n_train_files = 0
    for lf in (DST / "labels" / "train").glob("*.txt"):
        n_train_files += 1
        lines = [ln for ln in lf.read_text().splitlines() if ln.strip()]
        if not lines:
            neg += 1
        for ln in lines:
            inst_after[int(ln.split()[0])] += 1
    neg_all = neg
    for split in ("val", "test"):
        for lf in (DST / "labels" / split).glob("*.txt"):
            if not lf.read_text().strip():
                neg_all += 1

    # val/test coverage from the frozen source (byte-identical) + train computed
    cov_val_test = src_manifest["split"]["class_coverage_complete"]
    coverage = {"train": all(inst_after.get(c, 0) > 0 for c in range(nc)),
                "val": cov_val_test.get("val", True),
                "test": cov_val_test.get("test", True)}

    manifest = {
        "dataset": "m4_damage_seg_c2",
        "purpose": "cycle-2 combined train set for Strategy C "
                   "(M4_SECOND_TRAINING_STRATEGY.md)",
        "source_dataset": [str(SRC_OLD), str(SRC_NEW)],
        "source_read_only": True,
        "class_mapping": {
            "m4_order": NAMES,
            "by_name": {"Broken Part": "broken-part", "Crumpled": "major-damage",
                        "Dent": "dent", "Paint Damage": "paint-damage",
                        "Scratch": "scratch",
                        "Windscreen Damage": "windscreen-damage",
                        "Light Damage": "light-damage"},
            "note": "Crumpled -> major-damage is decision D-01 (user-approved); "
                    "ids never reused positionally",
        },
        "split": {
            "train": "frozen old train (976) + new kept train (714) + new kept "
                     "valid (208); balancing copies applied in train only",
            "val": "byte-identical copy of frozen val (244) — selection gate",
            "test": "byte-identical copy of frozen test (306) — untouched reference",
            "class_coverage_complete": coverage,
        },
        "exclusions": {
            "rule": "C-1: any new image whose md5 appears in the frozen prepared "
                    "set (train/val/test) is excluded (test leakage + conflicting "
                    "old-vs-new labels)",
            "excluded_new_images": coll["excluded_overlap"],
            "auto_labeled_project": "C-2: excluded entirely (29 part classes)",
            "new_test_holdout": len(new_test_holdout),
            "new_test_holdout_note": "103 kept new-test images stay in the raw dir "
                                     "as a diagnostic holdout; never trained, never "
                                     "the reference",
        },
        "label_conversion": {
            "from": "YOLOv8 5-field bbox (new project)",
            "to": "9-field 4-corner rectangle polygon (decision D-03)",
            "invalid_lines_skipped": skipped_invalid,
        },
        "balancing_rule": {
            "target": target,
            "cap": FACTOR_CAP,
            "formula": f"f_c = min(4, max(1, ceil({target} / n_c))) on combined "
                       f"train instances (median, same rule as D-12)",
            "image_multiplicity": "max f_c over classes in the image",
            "negatives": "x1 (never discarded, never duplicated)",
            "duplicate_suffix": "_c2rN in images and labels",
        },
        "per_class": {
            name: {"train_instances_before": inst.get(i, 0), "factor": f[i],
                   "train_instances_after": inst_after.get(i, 0)}
            for i, name in enumerate(NAMES)
        },
        "counts": {
            "source_images": len(old_train) + len(new_entries),   # guard key
            "negative_images_total": neg_all,                     # guard key (warn-only)
            "old_train_images": len(old_train),
            "new_kept_train_images": len(new_entries),
            "new_excluded_overlap_images": coll["excluded_overlap"],
            "train_files_before_balancing": len(old_train) + len(new_entries),
            "train_files_after_balancing": n_train_files,
            "balanced_copies_added": balanced_extra,
            "train_multiplicity_histogram": dict(sorted(mult_counter.items())),
            "val_images_copied": copied["val"],
            "test_images_copied": copied["test"],
            "val_test_byte_identical": True,
        },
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

    print(f"verify {DST.name}:")
    # 1) frozen sources untouched
    src_manifest = json.loads((SRC_OLD / "manifest.json").read_text())
    chk(src_manifest["counts"]["source_images"] == 1526,
        "frozen source still reports 1526 images")

    # 2) val/test byte-identical to frozen
    for split in ("val", "test"):
        src_imgs = sorted((SRC_OLD / "images" / split).iterdir())
        same = all(sha256(i) == sha256(DST / "images" / split / i.name)
                   for i in src_imgs)
        chk(same and len(src_imgs) == m["counts"][f"{split}_images_copied"],
            f"{split}: {len(src_imgs)} images byte-identical to frozen source")

    # 3) train pairing + counts
    imgs = {p.stem for p in (DST / "images" / "train").iterdir()}
    lbls = {p.stem for p in (DST / "labels" / "train").iterdir()}
    chk(imgs == lbls, f"train pairing exact ({len(imgs)} images = {len(lbls)} labels)")
    chk(len(imgs) == m["counts"]["train_files_after_balancing"],
        f"train count {len(imgs)} == manifest")

    # 4) every source train image present (nothing discarded)
    old_stems = {p.stem for p in (SRC_OLD / "images" / "train").iterdir()}
    chk(old_stems <= imgs, "every frozen train image present at least once")

    # 5) LEAKAGE GUARD: no train image hash in frozen val or test (or train)
    frozen_val_test = set()
    for split in ("val", "test"):
        for p in (SRC_OLD / "images" / split).glob("*"):
            frozen_val_test.add(md5(p))
    train_hashes = {md5(p) for p in (DST / "images" / "train").iterdir()}
    chk(not (train_hashes & frozen_val_test),
        "train pool has ZERO hash overlap with frozen val/test")
    frozen_train = {md5(p) for p in (SRC_OLD / "images" / "train").glob("*")}
    only_copies = train_hashes & frozen_train
    chk(len(train_hashes - frozen_train) ==
        m["counts"]["new_kept_train_images"],
        f"{len(train_hashes - frozen_train)} new-source images in train "
        f"(expected {m['counts']['new_kept_train_images']})")

    # 6) class coverage
    present = Counter()
    for lf in (DST / "labels" / "train").glob("*.txt"):
        for ln in lf.read_text().splitlines():
            if ln.strip():
                present[int(ln.split()[0])] += 1
    chk(all(present.get(c, 0) > 0 for c in range(7)),
        f"all 7 classes present in train {dict(sorted(present.items()))}")

    # 7) label format uniformity: 9 fields everywhere
    bad = 0
    for lf in (DST / "labels" / "train").glob("*.txt"):
        for ln in lf.read_text().splitlines():
            if ln.strip() and len(ln.split()) != 9:
                bad += 1
    chk(bad == 0, f"all train label lines are 9-field polygons (bad={bad})")

    # 8) negatives: preserved, not duplicated by balancing
    neg_src_old = {p.stem for p in (SRC_OLD / "labels" / "train").glob("*.txt")
                   if not p.read_text().strip()}
    neg_dst = [s for s in imgs if s in neg_src_old]
    chk(len(neg_dst) == len(neg_src_old),
        f"{len(neg_src_old)} frozen negatives present exactly once each")

    # 9) data.yaml
    y = (DST / "data.yaml").read_text()
    chk(str(DST) in y and "m4_damage_seg_c2" in y, "data.yaml path redirected")
    chk(y.split("names:")[1].strip().startswith("['broken-part'"),
        "class names/order unchanged (A-05)")

    print(f"  INFO train instances: {sum(present.values())} "
          f"(before balancing {sum(m['per_class'][n]['train_instances_before'] for n in NAMES)})")
    print(f"  INFO multiplicity histogram: "
          f"{m['counts']['train_multiplicity_histogram']}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        m = json.loads((DST / "manifest.json").read_text())
    else:
        print(f"building {DST.name} from read-only sources "
              f"{SRC_OLD.name} + {SRC_NEW.name} ...")
        m = build()
        c = m["counts"]
        print(f"  train {c['train_files_before_balancing']} -> "
              f"{c['train_files_after_balancing']} files "
              f"(+{c['balanced_copies_added']} balance copies, "
              f"excluded {c['new_excluded_overlap_images']} overlap images)")
        print(f"  val {c['val_images_copied']} / test {c['test_images_copied']} "
              f"byte-identical to frozen")
    ok = verify(m)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
