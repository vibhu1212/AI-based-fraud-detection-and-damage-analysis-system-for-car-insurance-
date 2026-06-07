#!/usr/bin/env python3
"""
Convert COCO polygon segmentation annotations to YOLO segmentation format.

Reads: damage_segmentation_coco_merged/{train,val}_coco.json
Writes: YOLO .txt label files with polygon coordinates

YOLO segmentation label format (per line):
  class_id x1 y1 x2 y2 ... xn yn
  (coordinates normalized to [0,1] by image width/height)
"""
import json
from pathlib import Path


def convert_split(coco_json_path: Path, labels_dir: Path):
    """Convert one COCO split to YOLO segmentation labels."""
    with open(coco_json_path) as f:
        coco = json.load(f)

    img_info = {img["id"]: img for img in coco["images"]}
    img_to_anns = {}
    for ann in coco["annotations"]:
        img_to_anns.setdefault(ann["image_id"], []).append(ann)

    labels_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped = 0
    total_polygons = 0

    for img_id, info in img_info.items():
        anns = img_to_anns.get(img_id, [])
        if not anns:
            skipped += 1
            continue

        w, h = info["width"], info["height"]
        label_name = Path(info["file_name"]).stem + ".txt"
        label_path = labels_dir / label_name

        lines = []
        for ann in anns:
            seg = ann.get("segmentation", [])
            if not seg:
                continue

            class_id = ann["category_id"] - 1  # 0-indexed for YOLO

            for polygon in seg:
                if not isinstance(polygon, list) or len(polygon) < 6:
                    continue

                normalized = []
                for i in range(0, len(polygon), 2):
                    x = max(0.0, min(1.0, polygon[i] / w))
                    y = max(0.0, min(1.0, polygon[i + 1] / h))
                    normalized.extend([f"{x:.6f}", f"{y:.6f}"])

                lines.append(f"{class_id} " + " ".join(normalized))
                total_polygons += 1

        if lines:
            with open(label_path, "w") as f:
                f.write("\n".join(lines) + "\n")
            converted += 1
        else:
            skipped += 1

    return converted, skipped, total_polygons


def main():
    base = Path("backend/datasets/prepared/damage_segmentation_coco_merged")
    det_base = Path("backend/datasets/prepared/damage_detection")

    print("=" * 70)
    print("COCO Polygon Segmentation → YOLO Segmentation Format")
    print("=" * 70)

    total_converted = 0
    total_polygons = 0

    for split in ["train", "val"]:
        coco_json = base / f"{split}_coco.json"
        if not coco_json.exists():
            print(f"  SKIP {split}: {coco_json} not found")
            continue

        # Labels go into the damage_detection dataset tree so images/labels
        # are siblings (YOLO requirement)
        labels_dir = det_base / split / "labels_seg"
        converted, skipped, polygons = convert_split(coco_json, labels_dir)

        print(f"\n  {split}:")
        print(f"    Converted: {converted} images, {polygons} polygons")
        if skipped:
            print(f"    Skipped:   {skipped} (no valid annotations)")

        total_converted += converted
        total_polygons += polygons

    # Create data.yaml pointing to the damage_detection images with seg labels
    data_yaml = base / "data_seg.yaml"
    yaml_content = f"""# Damage Segmentation Dataset (7 classes, polygon masks)
# Source: damage_segmentation_coco_merged COCO annotations
# Images: damage_detection/{'{train,val}'}/images/

path: {det_base.absolute()}
train: train/images
val: val/images

nc: 7
names:
  0: broken-part
  1: dent
  2: light-damage
  3: major-damage
  4: paint-damage
  5: scratch
  6: windscreen-damage
"""
    with open(data_yaml, "w") as f:
        f.write(yaml_content)

    print(f"\n  data_seg.yaml: {data_yaml}")

    # Verify counts match
    print("\n  Verification:")
    for split in ["train", "val"]:
        img_dir = det_base / split / "images"
        lbl_dir = det_base / split / "labels_seg"
        n_img = len(list(img_dir.glob("*.*"))) if img_dir.exists() else 0
        n_lbl = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0
        print(f"    {split}: {n_img} images, {n_lbl} seg labels")

    print(f"\n  Total: {total_converted} images, {total_polygons} polygons")
    print("\n  DONE")


if __name__ == "__main__":
    main()
