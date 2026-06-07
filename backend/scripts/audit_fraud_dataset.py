#!/usr/bin/env python3
"""
Audit raw fraud datasets for class balance, corrupt files, and duplicate content.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

from PIL import Image, UnidentifiedImageError


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Audit fraud-image datasets")
    parser.add_argument("root", help="Dataset root to audit")
    parser.add_argument(
        "--output",
        default="",
        help="Optional JSON output path",
    )
    return parser.parse_args()


def iter_images(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def infer_label(path: Path) -> str:
    tokens = {part.lower().replace("-", "_") for part in path.parts}
    if {"tampered", "forged", "fake", "tp", "splice", "spliced"} & tokens:
        return "tampered"
    if {"original", "authentic", "real", "au"} & tokens:
        return "authentic"
    return "unknown"


def sha1_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def audit(root: Path) -> Dict:
    label_counts = Counter()
    ext_counts = Counter()
    corrupt_files: List[str] = []
    dimensions = Counter()
    exact_duplicates = defaultdict(list)

    total_files = 0
    for path in iter_images(root):
        total_files += 1
        label_counts[infer_label(path)] += 1
        ext_counts[path.suffix.lower()] += 1
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                dimensions[f"{image.width}x{image.height}"] += 1
        except (OSError, UnidentifiedImageError):
            corrupt_files.append(str(path))
            continue
        exact_duplicates[sha1_file(path)].append(str(path))

    dup_groups = [paths for paths in exact_duplicates.values() if len(paths) > 1]
    report = {
        "root": str(root),
        "total_files": total_files,
        "label_counts": dict(label_counts),
        "extension_counts": dict(ext_counts),
        "corrupt_file_count": len(corrupt_files),
        "corrupt_files": corrupt_files[:50],
        "top_dimensions": dimensions.most_common(20),
        "exact_duplicate_group_count": len(dup_groups),
        "exact_duplicate_examples": dup_groups[:20],
    }
    return report


def main():
    args = parse_args()
    root = Path(args.root)
    report = audit(root)
    payload = json.dumps(report, indent=2)
    print(payload)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
