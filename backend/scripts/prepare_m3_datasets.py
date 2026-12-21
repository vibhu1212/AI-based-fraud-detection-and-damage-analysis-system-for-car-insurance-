"""
Prepare and align M3 datasets: Surveyor and Google/Video extraction.
Extracts zip files, maps local class indices to unified 40 classes,
performs train/val splitting (85% train, 15% val), prepends prefixes to prevent
filename collisions, and outputs m3_surveyor, m3_google_video, and m3_combined.
"""

import os
import shutil
import random
import yaml
import zipfile
from pathlib import Path

# Seed for reproducibility
random.seed(42)

ROOT = Path(__file__).parent.parent.parent
BACKEND = ROOT / "backend"
RAW_DIR = BACKEND / "datasets" / "raw" / "m3"
PREPARED_DIR = BACKEND / "datasets" / "prepared"

# Dataset archives are external research inputs. Prefer repository-root files
# for the historical layout, while allowing maintainers to place them anywhere.
SURVEYOR_ZIP = Path(os.environ.get("M3_SURVEYOR_ZIP", str(ROOT / "surveyor.zip"))).expanduser()
GOOGLE_ZIP = Path(os.environ.get(
    "M3_GOOGLE_ZIP",
    str(ROOT / "google_vid extraction.yolov11.zip"),
)).expanduser()

UNIFIED_CLASSES = [
    'AC Condenser', 'Alloy Wheel', 'B-Pillar - Between doors', 'CV Axle Joint',
    'Catalytic Converter', 'Cooling Fan Assembly', 'Damage Crack', 'Damage Dent',
    'Damage Missing', 'Damage Scratch', 'Damage Shatter', 'Dashboard Airbag',
    'Door Handle', 'Engine Mounts', 'Exhaust Muffler', 'Front Bumper Cover',
    'Front Control Arm', 'Front Door', 'Front Fender', 'Front Grille',
    'Headlight Assembly', 'Hood -Bonnet', 'Oil Pan Sump', 'Plug in Hybrid Electric Vehicle',
    'Quarter Panel - Rear Side', 'Radiator', 'Radiator fan', 'Rear Bumper Cover',
    'Rear Door', 'Rocker Panel Running Board', 'Shock Absorber Strut', 'Side View Mirror',
    'Steering Wheel Airbag', 'Tailgate Boot Lid', 'Taillight Assembly',
    'Ultrasonic Parking Sensors', 'Warning Triangle Holder', 'Weather Stripping',
    'Window Glass- Side', 'Windshield'
]

def extract_zip(zip_path: Path, extract_to: Path):
    if extract_to.exists():
        print(f"Cleaning existing extraction dir: {extract_to}")
        shutil.rmtree(extract_to)
    extract_to.mkdir(parents=True, exist_ok=True)
    
    print(f"Extracting {zip_path.name} to {extract_to}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"Done extracting {zip_path.name}.")

def load_names_from_yaml(yaml_path: Path) -> list:
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    # Roboflow yaml names could be a list or dict
    names = data.get("names", [])
    if isinstance(names, dict):
        # Convert dict to ordered list
        names = [names[k] for k in sorted(names.keys())]
    return names

def create_class_mapping(dataset_names: list, unified_names: list) -> dict:
    mapping = {}
    for idx, name in enumerate(dataset_names):
        # Map each name in dataset_names to its index in unified_names
        if name in unified_names:
            mapping[idx] = unified_names.index(name)
        else:
            # Fallback or strict error
            print(f"⚠️ Warning: class '{name}' not found in unified classes list! Assigning to end.")
            mapping[idx] = len(unified_names) - 1
    return mapping

def process_and_split_dataset(
    extracted_dir: Path,
    mapping: dict,
    dest_dir: Path,
    prefix: str
):
    print(f"Processing and splitting {prefix} dataset...")
    
    # Roboflow structure puts train/images and train/labels
    src_images_dir = extracted_dir / "train" / "images"
    src_labels_dir = extracted_dir / "train" / "labels"
    
    if not src_images_dir.exists() or not src_labels_dir.exists():
        raise FileNotFoundError(f"Missing images/labels under train in {extracted_dir}")
        
    image_paths = sorted(src_images_dir.glob("*"))
    # Filter only files
    image_paths = [p for p in image_paths if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp', '.avif')]
    
    # Shuffle and split
    random.shuffle(image_paths)
    
    # 20% test split from the very beginning
    test_split_idx = int(len(image_paths) * 0.80)
    train_val_paths = image_paths[:test_split_idx]
    test_paths = image_paths[test_split_idx:]
    
    # Split the train_val_paths (80% of total) in 80/20 ratio into train and val
    train_split_idx = int(len(train_val_paths) * 0.80)
    train_paths = train_val_paths[:train_split_idx]
    val_paths = train_val_paths[train_split_idx:]
    
    splits = {
        "train": train_paths,
        "val": val_paths,
        "test": test_paths
    }
    
    # Setup dest dirs
    for split in ("train", "val", "test"):
        (dest_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dest_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        
    copied_count = 0
    for split, paths in splits.items():
        for img_path in paths:
            # Find label file
            lbl_name = img_path.stem + ".txt"
            lbl_path = src_labels_dir / lbl_name
            
            if not lbl_path.exists():
                # Skip or warning
                continue
                
            # Read label, map classes, write to dest
            new_lines = []
            with open(lbl_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts or len(parts) < 5:
                        continue
                    try:
                        local_class = int(parts[0])
                        unified_class = mapping.get(local_class, 0)
                        
                        if len(parts) == 5:
                            # Convert bounding box [class_id, cx, cy, w, h] to 8-coordinate polygon
                            cx, cy, w, h = map(float, parts[1:5])
                            x1, y1 = cx - w/2, cy - h/2
                            x2, y2 = cx + w/2, cy - h/2
                            x3, y3 = cx + w/2, cy + h/2
                            x4, y4 = cx - w/2, cy + h/2
                            new_parts = [
                                str(unified_class),
                                f"{x1:.6f}", f"{y1:.6f}",
                                f"{x2:.6f}", f"{y2:.6f}",
                                f"{x3:.6f}", f"{y3:.6f}",
                                f"{x4:.6f}", f"{y4:.6f}"
                            ]
                            new_lines.append(" ".join(new_parts))
                        else:
                            # Already a polygon [class_id, x1, y1, x2, y2, ...]
                            parts[0] = str(unified_class)
                            new_lines.append(" ".join(parts))
                    except ValueError:
                        new_lines.append(line.strip())
                        
            # Write mapped label
            dest_lbl_path = dest_dir / "labels" / split / f"{prefix}_{lbl_name}"
            with open(dest_lbl_path, 'w') as f:
                f.write("\n".join(new_lines) + "\n")
                
            # Copy image
            dest_img_path = dest_dir / "images" / split / f"{prefix}_{img_path.name}"
            shutil.copy2(img_path, dest_img_path)
            copied_count += 1
            
    print(f"Successfully processed {prefix}: copied and mapped {copied_count} files into {dest_dir.name}.")

def create_yaml_file(dest_dir: Path, name: str):
    data = {
        "path": str(dest_dir.absolute()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(UNIFIED_CLASSES),
        "names": UNIFIED_CLASSES
    }
    yaml_path = dest_dir / "data.yaml"
    with open(yaml_path, 'w') as f:
        yaml.safe_dump(data, f, sort_keys=False)
    print(f"Generated data.yaml at {yaml_path}")

def main():
    # 1. Extract zip files
    surveyor_extracted = RAW_DIR / "surveyor_extracted"
    google_extracted = RAW_DIR / "google_video_extracted"
    
    extract_zip(SURVEYOR_ZIP, surveyor_extracted)
    extract_zip(GOOGLE_ZIP, google_extracted)
    
    # 2. Load and create mappings
    surveyor_names = load_names_from_yaml(surveyor_extracted / "data.yaml")
    google_names = load_names_from_yaml(google_extracted / "data.yaml")
    
    surveyor_map = create_class_mapping(surveyor_names, UNIFIED_CLASSES)
    google_map = create_class_mapping(google_names, UNIFIED_CLASSES)
    
    # 3. Clean dest dirs
    m3_surveyor_dir = PREPARED_DIR / "m3_surveyor"
    m3_google_dir = PREPARED_DIR / "m3_google_video"
    m3_combined_dir = PREPARED_DIR / "m3_combined"
    
    for d in (m3_surveyor_dir, m3_google_dir, m3_combined_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
        
    # 4. Process individual datasets
    process_and_split_dataset(surveyor_extracted, surveyor_map, m3_surveyor_dir, "surveyor")
    process_and_split_dataset(google_extracted, google_map, m3_google_dir, "google")
    
    # 5. Merge into combined dataset
    print("Creating merged combined dataset...")
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            dest_sub = m3_combined_dir / sub / split
            dest_sub.mkdir(parents=True, exist_ok=True)
            
            # Copy from surveyor prepared
            src_s = m3_surveyor_dir / sub / split
            for item in src_s.glob("*"):
                shutil.copy2(item, dest_sub / item.name)
                
            # Copy from google prepared
            src_g = m3_google_dir / sub / split
            for item in src_g.glob("*"):
                shutil.copy2(item, dest_sub / item.name)
                
    # 6. Generate yaml files
    create_yaml_file(m3_surveyor_dir, "m3_surveyor")
    create_yaml_file(m3_google_dir, "m3_google_video")
    create_yaml_file(m3_combined_dir, "m3_combined")
    
    # 7. Clean up extractions
    print("Cleaning up temporary extraction directories...")
    shutil.rmtree(surveyor_extracted)
    shutil.rmtree(google_extracted)
    print("Dataset preparation and alignment completed successfully!")

if __name__ == "__main__":
    main()
