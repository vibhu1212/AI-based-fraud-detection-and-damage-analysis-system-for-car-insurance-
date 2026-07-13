import os
import sys
from pathlib import Path

def validate_dataset(labeled_dir: str):
    dir_path = Path(labeled_dir)
    images_dir = dir_path / "images"
    labels_dir = dir_path / "labels"

    if not images_dir.exists() or not labels_dir.exists():
        sys.exit(f"[ERROR] Directory structure not found in {labeled_dir}")

    image_files = sorted(list(images_dir.glob("*")))
    label_files = sorted(list(labels_dir.glob("*.txt")))

    print(f"🔍 Starting validation of labeled dataset at {labeled_dir}")
    print(f"Found {len(image_files)} images and {len(label_files)} label files.")

    issues = {
        "missing_label": [],
        "missing_image": [],
        "out_of_bounds": [],
        "odd_coordinates": [],
        "too_few_points": [],
        "empty_files": 0
    }

    # Create mapping of stems
    image_stems = {f.stem: f for f in image_files}
    label_stems = {f.stem: f for f in label_files}

    # 1. Check matching pairs
    for stem in image_stems:
        if stem not in label_stems:
            issues["missing_label"].append(image_stems[stem].name)

    for stem in label_stems:
        if stem not in image_stems:
            issues["missing_image"].append(label_stems[stem].name)

    # 2. Check label contents
    for lbl_file in label_files:
        try:
            with open(lbl_file, "r") as f:
                lines = f.readlines()
            
            if not lines:
                issues["empty_files"] += 1
                continue

            for line_idx, line in enumerate(lines):
                parts = line.strip().split()
                if not parts:
                    continue
                
                # First part is class ID
                try:
                    cls_id = int(parts[0])
                except ValueError:
                    issues["odd_coordinates"].append(f"{lbl_file.name} (Line {line_idx+1}: invalid class ID '{parts[0]}')")
                    continue

                coords = parts[1:]
                if len(coords) % 2 != 0:
                    issues["odd_coordinates"].append(f"{lbl_file.name} (Line {line_idx+1}: odd count of coordinates {len(coords)})")
                
                if len(coords) < 6:
                    issues["too_few_points"].append(f"{lbl_file.name} (Line {line_idx+1}: polygon has only {len(coords)//2} points)")

                # Check bounds
                out_of_bound_pts = []
                for idx, coord_str in enumerate(coords):
                    try:
                        val = float(coord_str)
                        if val < 0.0 or val > 1.0:
                            out_of_bound_pts.append((idx, val))
                    except ValueError:
                        issues["odd_coordinates"].append(f"{lbl_file.name} (Line {line_idx+1}: non-numeric coord '{coord_str}')")

                if out_of_bound_pts:
                    issues["out_of_bounds"].append(
                        f"{lbl_file.name} (Line {line_idx+1}: {len(out_of_bound_pts)} coordinates out of bounds [0, 1])"
                    )

        except Exception as e:
            print(f"[WARNING] Error reading {lbl_file.name}: {e}")

    # Print summary
    print("\n" + "="*40)
    print("📊 DATASET VALIDATION REPORT")
    print("="*40)
    print(f"Total matched pairs: {len(image_files) - len(issues['missing_label'])}")
    print(f"Empty labels (correctly represent no detections): {issues['empty_files']}")
    
    print(f"\nErrors & Quality Issues:")
    print(f"  - Missing label files: {len(issues['missing_label'])}")
    print(f"  - Missing image files: {len(issues['missing_image'])}")
    print(f"  - Malformed/Odd coordinates: {len(issues['odd_coordinates'])}")
    print(f"  - Polygons with too few points (<3): {len(issues['too_few_points'])}")
    print(f"  - Coordinates out of bounds [0, 1]: {len(issues['out_of_bounds'])}")

    if issues["missing_label"]:
        print("\nFirst 5 missing labels:")
        for x in issues["missing_label"][:5]:
            print(f"  - {x}")
    if issues["out_of_bounds"]:
        print("\nFirst 5 out of bounds warnings:")
        for x in issues["out_of_bounds"][:5]:
            print(f"  - {x}")

    print("="*40)

if __name__ == "__main__":
    validate_dataset("backend/datasets/labeled_garage")
