"""
Step 1 – Dataset Preparation
=============================
• Extracts both Roboflow YOLOv11 zips
• Filters out all "Damage*" labels (keeping ONLY part classes)
• Produces a unified 40-class mapping (superset of both datasets)
• Re-splits everything 70/15/15 (stratified by class presence)
• Saves dataset stats to JSON for downstream reporting
"""

import os, sys, shutil, zipfile, json, hashlib, random, yaml, collections
from pathlib import Path

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parents[4]          # /home/kartikay/Desktop/car detection
ZIP_S      = BASE_DIR / "My First Project.yolov11.zip"    # Surveyor
ZIP_G      = BASE_DIR / "My First Project 2.yolov11.zip"  # Google/Video
EXP_DIR    = BASE_DIR / "backend" / "classification_experiment"
EXP_DIR.mkdir(parents=True, exist_ok=True)

RAW_DIR    = EXP_DIR / "raw"
PROC_DIR   = EXP_DIR / "processed"
STATS_DIR  = EXP_DIR / "stats"
STATS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# Damage labels to EXCLUDE (case-insensitive prefix)
DAMAGE_PREFIXES = ("damage",)

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def is_damage_class(name: str) -> bool:
    return name.lower().startswith(DAMAGE_PREFIXES)

def extract_zip(zip_path: Path, dest: Path):
    """Extract zip preserving directory structure."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    print(f"  Extracted → {dest}")

# ─────────────────────────────────────────────
# Step A: Extract raw datasets
# ─────────────────────────────────────────────
def extract_raw():
    print("\n[1/5] Extracting raw datasets …")
    for tag, zpath in [("surveyor", ZIP_S), ("google", ZIP_G)]:
        dest = RAW_DIR / tag
        if dest.exists():
            print(f"  Skipping {tag} (already extracted)")
        else:
            extract_zip(zpath, dest)

# ─────────────────────────────────────────────
# Step B: Parse YAML and build unified class list
# ─────────────────────────────────────────────
def parse_yaml(tag: str):
    yaml_path = RAW_DIR / tag / "data.yaml"
    with open(yaml_path) as f:
        data = yaml.safe_load(f)
    raw_names = data["names"]
    # Filter out damage classes; keep index mapping
    kept = {}  # old_idx → name
    for i, n in enumerate(raw_names):
        if not is_damage_class(n):
            kept[i] = n
    return raw_names, kept

def build_unified_class_list():
    print("\n[2/5] Building unified class list …")
    _, kept_s = parse_yaml("surveyor")
    _, kept_g = parse_yaml("google")

    all_names = set(kept_s.values()) | set(kept_g.values())
    # Remove any damage that slipped through
    all_names = {n for n in all_names if not is_damage_class(n)}
    unified = sorted(all_names)
    name2idx = {n: i for i, n in enumerate(unified)}

    print(f"  Unified class count: {len(unified)}")
    for i, n in enumerate(unified):
        print(f"    [{i:2d}] {n}")

    # Save mapping
    mapping = {"classes": unified, "name2idx": name2idx}
    with open(STATS_DIR / "unified_classes.json", "w") as f:
        json.dump(mapping, f, indent=2)

    return unified, name2idx

# ─────────────────────────────────────────────
# Step C: Collect & clean all image-label pairs
# ─────────────────────────────────────────────
def collect_samples(tag: str, orig_names: list, kept_old: dict, unified_name2idx: dict):
    """
    Walk all splits in raw/<tag>/*/images  → build list of
    (img_path, {new_cls_idx: [annotations]}) after:
      - removing corrupt images
      - remapping / dropping damage classes
      - deduplication by MD5
    """
    raw_tag = RAW_DIR / tag
    samples = []       # (img_path, label_txt_content_remapped)
    seen_hashes = set()
    stats = {
        "total_raw": 0,
        "corrupt": 0,
        "damage_only": 0,
        "duplicate": 0,
        "kept": 0,
        "class_dist": collections.Counter(),
    }

    for split in ["train", "valid", "test"]:
        img_dir = raw_tag / split / "images"
        lbl_dir = raw_tag / split / "labels"
        if not img_dir.exists():
            continue

        for img_file in sorted(img_dir.iterdir()):
            if img_file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".avif"}:
                continue
            stats["total_raw"] += 1

            # Check label file
            lbl_file = lbl_dir / (img_file.stem + ".txt")
            if not lbl_file.exists():
                stats["corrupt"] += 1
                continue

            # Validate image
            try:
                from PIL import Image as PILImage
                with PILImage.open(img_file) as im:
                    im.verify()
            except Exception:
                stats["corrupt"] += 1
                continue

            # Parse label, remap classes, drop damage
            new_lines = []
            with open(lbl_file) as f:
                raw_lines = f.readlines()
            for line in raw_lines:
                parts = line.strip().split()
                if not parts:
                    continue
                old_cls = int(parts[0])
                if old_cls not in kept_old:
                    continue  # was damage → skip
                cls_name = kept_old[old_cls]
                new_cls = unified_name2idx[cls_name]
                new_line = f"{new_cls} " + " ".join(parts[1:])
                new_lines.append(new_line)
                stats["class_dist"][cls_name] += 1

            if not new_lines:
                stats["damage_only"] += 1
                continue

            # Deduplication by MD5
            h = md5_file(img_file)
            if h in seen_hashes:
                stats["duplicate"] += 1
                continue
            seen_hashes.add(h)

            samples.append((img_file, "\n".join(new_lines)))
            stats["kept"] += 1

    return samples, stats

# ─────────────────────────────────────────────
# Step D: Stratified split & write
# ─────────────────────────────────────────────
def class_signature(label_content: str) -> str:
    """Return sorted set of class indices in a label as a string key."""
    idxs = set()
    for line in label_content.strip().splitlines():
        p = line.strip().split()
        if p:
            idxs.add(p[0])
    return "_".join(sorted(idxs))

def stratified_split(samples, seed=RANDOM_SEED):
    rng = random.Random(seed)
    # group by class signature
    groups = collections.defaultdict(list)
    for s in samples:
        sig = class_signature(s[1])
        groups[sig].append(s)

    train, val, test = [], [], []
    for sig, items in groups.items():
        rng.shuffle(items)
        n = len(items)
        n_val  = max(1, round(n * VAL_RATIO))  if n >= 3 else 0
        n_test = max(1, round(n * TEST_RATIO)) if n >= 3 else 0
        n_train = n - n_val - n_test
        if n_train < 0:
            n_train, n_val, n_test = n, 0, 0
        train.extend(items[:n_train])
        val.extend(items[n_train:n_train+n_val])
        test.extend(items[n_train+n_val:])

    rng.shuffle(train); rng.shuffle(val); rng.shuffle(test)
    return train, val, test

def write_split(samples, dest_root: Path, split: str):
    img_dir = dest_root / split / "images"
    lbl_dir = dest_root / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for img_path, lbl_content in samples:
        # Ensure unique filename
        dst_img = img_dir / img_path.name
        # Handle name collision
        if dst_img.exists():
            stem, suf = img_path.stem, img_path.suffix
            dst_img = img_dir / f"{stem}_{hash(str(img_path)) & 0xFFFF}{suf}"
        shutil.copy2(img_path, dst_img)
        lbl_out = lbl_dir / (dst_img.stem + ".txt")
        lbl_out.write_text(lbl_content)

def write_yaml(dest_root: Path, unified: list):
    cfg = {
        "path": str(dest_root.resolve()),
        "train": "train/images",
        "val":   "valid/images",
        "test":  "test/images",
        "nc": len(unified),
        "names": unified,
    }
    with open(dest_root / "data.yaml", "w") as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)

def split_class_counts(samples, unified) -> dict:
    counts = {n: 0 for n in unified}
    for _, lbl in samples:
        for line in lbl.strip().splitlines():
            p = line.split()
            if p:
                idx = int(p[0])
                if idx < len(unified):
                    counts[unified[idx]] += 1
    return counts

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  M3 Classification – Dataset Preparation (Step 1)")
    print("=" * 60)

    extract_raw()
    unified, name2idx = build_unified_class_list()

    all_dataset_stats = {}

    # ── Process each source dataset ──────────────────────────────
    for tag in ["surveyor", "google"]:
        print(f"\n[3/5] Processing '{tag}' …")
        orig_names, kept_old = parse_yaml(tag)
        samples, stats = collect_samples(tag, orig_names, kept_old, name2idx)
        print(f"  Raw: {stats['total_raw']}  Corrupt: {stats['corrupt']}  "
              f"Damage-only: {stats['damage_only']}  Dup: {stats['duplicate']}  Kept: {stats['kept']}")

        dest = PROC_DIR / tag
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)

        train, val, test = stratified_split(samples)
        print(f"  Split → Train:{len(train)}  Val:{len(val)}  Test:{len(test)}")

        write_split(train, dest, "train")
        write_split(val,   dest, "valid")
        write_split(test,  dest, "test")
        write_yaml(dest, unified)

        all_dataset_stats[tag] = {
            "total_raw": stats["total_raw"],
            "corrupt": stats["corrupt"],
            "damage_only": stats["damage_only"],
            "duplicate": stats["duplicate"],
            "kept": stats["kept"],
            "train": len(train),
            "valid": len(val),
            "test": len(test),
            "class_dist_raw": dict(stats["class_dist"]),
            "train_class_counts": split_class_counts(train, unified),
            "val_class_counts":   split_class_counts(val,   unified),
            "test_class_counts":  split_class_counts(test,  unified),
        }

    # ── Build combined dataset ───────────────────────────────────
    print("\n[4/5] Building combined dataset …")
    _, kept_s = parse_yaml("surveyor")
    _, kept_g = parse_yaml("google")
    s_samples, s_stats = collect_samples("surveyor", parse_yaml("surveyor")[0], kept_s, name2idx)
    g_samples, g_stats = collect_samples("google",   parse_yaml("google")[0],   kept_g, name2idx)

    # De-duplicate across datasets by MD5
    seen = set()
    combined_samples = []
    for sp in s_samples + g_samples:
        h = md5_file(sp[0])
        if h not in seen:
            seen.add(h)
            combined_samples.append(sp)
    print(f"  Combined pool: {len(combined_samples)} unique images")

    dest_c = PROC_DIR / "combined"
    if dest_c.exists():
        shutil.rmtree(dest_c)
    dest_c.mkdir(parents=True)

    c_train, c_val, c_test = stratified_split(combined_samples)
    print(f"  Split → Train:{len(c_train)}  Val:{len(c_val)}  Test:{len(c_test)}")
    write_split(c_train, dest_c, "train")
    write_split(c_val,   dest_c, "valid")
    write_split(c_test,  dest_c, "test")
    write_yaml(dest_c, unified)

    all_dataset_stats["combined"] = {
        "total_raw": len(combined_samples),
        "train": len(c_train),
        "valid": len(c_val),
        "test":  len(c_test),
        "train_class_counts": split_class_counts(c_train, unified),
        "val_class_counts":   split_class_counts(c_val,   unified),
        "test_class_counts":  split_class_counts(c_test,  unified),
    }

    # ── Save all stats ───────────────────────────────────────────
    print("\n[5/5] Saving stats …")
    stats_path = STATS_DIR / "dataset_stats.json"
    with open(stats_path, "w") as f:
        json.dump(all_dataset_stats, f, indent=2)
    print(f"  Stats → {stats_path}")

    print("\n✅  Step 1 complete — datasets ready in:", PROC_DIR)
    return all_dataset_stats

if __name__ == "__main__":
    main()
