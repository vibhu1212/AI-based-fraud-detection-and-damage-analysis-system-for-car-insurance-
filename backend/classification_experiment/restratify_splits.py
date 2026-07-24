"""
Step 1b – Re-split Datasets Using Dominant-Class Stratification
================================================================
The original step1_prepare_datasets.py split images based on their
multi-label signature (which classes appear in each image). This does
NOT guarantee balanced class representation in val/test sets for the
CLASSIFICATION task, because the dominant-class label was not yet computed.

Result: AC Condenser ends up as 50% of surveyor training images,
and many rare classes have 0 samples in val/test entirely.

This script fixes that by:
1. Re-computing dominant class for every image in each processed split
2. Re-splitting ALL images using stratified split by dominant class
   - 80% → train (used for training the model)
   - 10% → val   (used for model selection during training)
   - 10% → test  (held-out final evaluation)
   (If a class has <5 images, all go to train to avoid 0-sample splits)
3. Overwrites processed/surveyor, processed/google, processed/combined splits
   (Images and labels are symlinked/copied, data.yaml is preserved)

Usage:
    cd /home/kartikay/Desktop/car\ detection/backend/classification_experiment
    python3 restratify_splits.py
"""

import os
import sys
import json
import shutil
import random
import yaml
import collections
from pathlib import Path
import numpy as np
import warnings
from PIL import Image as PILImage, ImageFile

# Silence all UserWarnings (especially from PIL / TiffImagePlugin on workers)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*EXIF.*")
warnings.filterwarnings("ignore", message=".*Truncated.*")
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ─────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────
EXP_DIR   = Path(__file__).resolve().parent
PROC_DIR  = EXP_DIR / "processed"
STATS_DIR = EXP_DIR / "stats"

RANDOM_SEED = 42
TRAIN_RATIO = 0.80   # 80% of all data for training
VAL_RATIO   = 0.10   # 10% validation
TEST_RATIO  = 0.10   # 10% test
MIN_CLASS_SAMPLES_FOR_SPLIT = 5  # classes with fewer go entirely to train


def dominant_class_from_label(label_path: Path, num_classes: int) -> int:
    """Dominant class by total polygon area (shoelace formula)."""
    class_areas = [0.0] * num_classes
    try:
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls = int(parts[0])
                if cls >= num_classes:
                    continue
                coords = list(map(float, parts[1:]))
                xs = coords[0::2]
                ys = coords[1::2]
                if len(xs) < 2:
                    class_areas[cls] += 1.0
                    continue
                n = len(xs)
                area = abs(sum(
                    xs[i] * ys[(i+1) % n] - xs[(i+1) % n] * ys[i]
                    for i in range(n)
                )) / 2.0
                class_areas[cls] += area
    except Exception:
        pass
    return int(np.argmax(class_areas))


def collect_all_images(tag: str, num_classes: int) -> list:
    """
    Collect every (img_path, lbl_path, dominant_class) from all current splits.
    Returns a flat list regardless of current train/val/test assignment.
    """
    tag_root = PROC_DIR / tag
    samples = []
    for split in ["train", "valid", "test"]:
        img_dir = tag_root / split / "images"
        lbl_dir = tag_root / split / "labels"
        if not img_dir.exists():
            continue
        for img_file in sorted(img_dir.iterdir()):
            if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            lbl_file = lbl_dir / (img_file.stem + ".txt")
            if not lbl_file.exists():
                continue
            # Validate image is readable
            try:
                with PILImage.open(img_file) as im:
                    im.verify()
            except Exception:
                continue
            dominant = dominant_class_from_label(lbl_file, num_classes)
            samples.append((img_file, lbl_file, dominant))
    return samples


def stratified_split_by_dominant(samples: list, rng: random.Random) -> tuple:
    """
    Group samples by dominant class, then split each group 80/10/10.
    Classes with fewer than MIN_CLASS_SAMPLES_FOR_SPLIT images go entirely to train.
    """
    groups = collections.defaultdict(list)
    for s in samples:
        groups[s[2]].append(s)  # key = dominant class index

    train, val, test = [], [], []
    for cls_idx, items in groups.items():
        rng.shuffle(items)
        n = len(items)

        if n < MIN_CLASS_SAMPLES_FOR_SPLIT:
            # Not enough to split — all go to train
            train.extend(items)
            continue

        n_val  = max(1, round(n * VAL_RATIO))
        n_test = max(1, round(n * TEST_RATIO))
        n_train = n - n_val - n_test
        if n_train < 1:
            # Edge case: very small class, just put all in train
            train.extend(items)
            continue

        train.extend(items[:n_train])
        val.extend(items[n_train:n_train + n_val])
        test.extend(items[n_train + n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def write_split(samples: list, tag_root: Path, split_name: str):
    """Write images and labels to the new split directory."""
    img_out = tag_root / split_name / "images"
    lbl_out = tag_root / split_name / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    for img_path, lbl_path, _ in samples:
        dst_img = img_out / img_path.name
        # Resolve filename collisions
        if dst_img.exists():
            stem, suf = img_path.stem, img_path.suffix
            dst_img = img_out / f"{stem}_{abs(hash(str(img_path))) & 0xFFFF}{suf}"
        shutil.copy2(img_path, dst_img)
        dst_lbl = lbl_out / (dst_img.stem + ".txt")
        shutil.copy2(lbl_path, dst_lbl)


def restratify(tag: str, unified: list):
    num_classes = len(unified)
    tag_root = PROC_DIR / tag
    print(f"\n{'='*60}")
    print(f"  Re-stratifying: {tag.upper()}")
    print(f"{'='*60}")

    # 1. Collect all samples across all current splits
    samples = collect_all_images(tag, num_classes)
    print(f"  Total images collected: {len(samples)}")

    # 2. Show current dominant-class distribution
    cls_counts = collections.Counter(s[2] for s in samples)
    print(f"  Dominant-class distribution (top 10):")
    for cls_idx, cnt in cls_counts.most_common(10):
        print(f"    [{cls_idx:2d}] {unified[cls_idx]:<40s} {cnt:4d} ({cnt/len(samples)*100:.1f}%)")
    zero_cls = [unified[i] for i in range(num_classes) if cls_counts.get(i, 0) == 0]
    if zero_cls:
        print(f"  Classes with 0 dominant-label images: {len(zero_cls)}")

    # 3. Stratified split
    rng = random.Random(RANDOM_SEED)
    train_s, val_s, test_s = stratified_split_by_dominant(samples, rng)
    print(f"  New split → Train:{len(train_s)}  Val:{len(val_s)}  Test:{len(test_s)}")

    # 4. Verify class coverage
    val_classes = set(s[2] for s in val_s)
    test_classes = set(s[2] for s in test_s)
    represented = cls_counts.keys()
    print(f"  Val  covers {len(val_classes)}/{len(represented)} represented classes")
    print(f"  Test covers {len(test_classes)}/{len(represented)} represented classes")

    # 5. Write to temporary splits first to prevent deleting files we need to copy
    temp_dir = tag_root / "temp_restratify"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    write_split(train_s, temp_dir, "train")
    write_split(val_s,   temp_dir, "valid")
    write_split(test_s,  temp_dir, "test")

    # Remove old splits and move new ones into place
    for split_name in ["train", "valid", "test"]:
        split_dir = tag_root / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)
        shutil.move(temp_dir / split_name, split_dir)

    shutil.rmtree(temp_dir)

    # 6. Print per-class breakdown of new splits
    print(f"\n  Per-class dominant-label counts in new splits:")
    print(f"  {'Class':<40s} {'Total':>6} {'Train':>6} {'Val':>5} {'Test':>5}")
    print(f"  {'-'*64}")
    train_cnt = collections.Counter(s[2] for s in train_s)
    val_cnt   = collections.Counter(s[2] for s in val_s)
    test_cnt  = collections.Counter(s[2] for s in test_s)
    for i, cls_name in enumerate(unified):
        t = cls_counts.get(i, 0)
        if t == 0:
            continue
        print(f"  {cls_name:<40s} {t:>6} {train_cnt.get(i,0):>6} "
              f"{val_cnt.get(i,0):>5} {test_cnt.get(i,0):>5}")

    # 7. Save per-split class counts to stats
    split_info = {
        "tag": tag,
        "total": len(samples),
        "train": len(train_s),
        "val":   len(val_s),
        "test":  len(test_s),
        "train_class_counts": {unified[i]: cnt for i, cnt in train_cnt.items()},
        "val_class_counts":   {unified[i]: cnt for i, cnt in val_cnt.items()},
        "test_class_counts":  {unified[i]: cnt for i, cnt in test_cnt.items()},
    }
    out_path = STATS_DIR / f"split_info_{tag}.json"
    with open(out_path, "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"\n  Split info saved → {out_path}")


def main():
    with open(STATS_DIR / "unified_classes.json") as f:
        mapping = json.load(f)
    unified = mapping["classes"]
    num_classes = len(unified)

    print("=" * 60)
    print("  Dominant-Class Stratified Re-split (Step 1b)")
    print(f"  Split ratio: {int(TRAIN_RATIO*100)}/{int(VAL_RATIO*100)}/{int(TEST_RATIO*100)}")
    print(f"  Min samples to split: {MIN_CLASS_SAMPLES_FOR_SPLIT}")
    print("=" * 60)

    for tag in ["surveyor", "google", "combined"]:
        restratify(tag, unified)

    print("\n" + "=" * 60)
    print("✅  Re-stratification complete.")
    print("   Next: run retrain_all_models.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
