#!/usr/bin/env python3
"""
Validate all prepared datasets before training.
Checks structure, file counts, and data integrity.
"""

from pathlib import Path
import json

def validate_m2_vehicle_classification():
    """Validate M2 vehicle classification dataset."""
    print("\n" + "="*60)
    print("Validating M2: Vehicle Classification Dataset")
    print("="*60)
    
    dataset_dir = Path("backend/datasets/prepared/vehicle_classification_cls")
    
    if not dataset_dir.exists():
        print("❌ Dataset directory not found")
        return False
    
    # Expected classes
    expected_classes = [
        "Auto Rickshaws", "Bikes", "Cars", "Motorcycles", 
        "Planes", "Ships", "Trains"
    ]
    
    # Check splits
    splits = ['train', 'val', 'test']
    total_images = 0
    
    for split in splits:
        split_dir = dataset_dir / split
        if not split_dir.exists():
            print(f"❌ {split} directory not found")
            return False
        
        split_total = 0
        for class_name in expected_classes:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                print(f"❌ Class directory not found: {split}/{class_name}")
                return False
            
            image_count = len(list(class_dir.glob("*.jpg")))
            split_total += image_count
        
        total_images += split_total
        print(f"✓ {split}: {split_total} images across {len(expected_classes)} classes")
    
    print(f"\n✓ Total: {total_images} images")
    print(f"✓ All {len(expected_classes)} classes present in all splits")
    print("✓ M2 dataset is valid and ready for training")
    
    return True

def validate_m4_damage_detection():
    """Validate M4 damage detection dataset."""
    print("\n" + "="*60)
    print("Validating M4: Damage Detection Dataset (CarDD)")
    print("="*60)
    
    dataset_dir = Path("backend/datasets/prepared/damage_detection")
    
    if not dataset_dir.exists():
        print("❌ Dataset directory not found")
        return False
    
    # Check data.yaml
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        print("❌ data.yaml not found")
        return False
    
    print("✓ data.yaml found")
    
    # Check splits
    splits = {
        'train2017': 2816,
        'val2017': 810,
        'test2017': 374
    }
    
    total_images = 0
    for split, expected_count in splits.items():
        split_dir = dataset_dir / split
        if not split_dir.exists():
            print(f"❌ {split} directory not found")
            return False
        
        image_count = len(list(split_dir.glob("*.jpg")))
        total_images += image_count
        
        if image_count == expected_count:
            print(f"✓ {split}: {image_count} images (matches expected)")
        else:
            print(f"⚠️  {split}: {image_count} images (expected {expected_count})")
    
    # Check annotations
    ann_dir = dataset_dir / "annotations"
    if not ann_dir.exists():
        print("❌ annotations directory not found")
        return False
    
    ann_files = ['instances_train2017.json', 'instances_val2017.json', 'instances_test2017.json']
    for ann_file in ann_files:
        ann_path = ann_dir / ann_file
        if not ann_path.exists():
            print(f"❌ {ann_file} not found")
            return False
        
        # Load and check structure
        with open(ann_path, 'r') as f:
            data = json.load(f)
        
        num_images = len(data.get('images', []))
        num_annotations = len(data.get('annotations', []))
        num_categories = len(data.get('categories', []))
        
        print(f"✓ {ann_file}: {num_images} images, {num_annotations} annotations, {num_categories} categories")
    
    print(f"\n✓ Total: {total_images} images")
    print("✓ M4 dataset is valid and ready for training")
    
    return True

def check_m3_part_segmentation():
    """Check M3 part segmentation dataset status."""
    print("\n" + "="*60)
    print("Checking M3: Part Segmentation Dataset")
    print("="*60)
    
    dataset_dir = Path("backend/datasets/prepared/part_segmentation")
    
    if not dataset_dir.exists():
        print("❌ Dataset directory not found")
        print("⚠️  M3 dataset needs to be prepared")
        return False
    
    # Check data.yaml
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        print("❌ data.yaml not found")
        return False
    
    print("✓ data.yaml found")
    
    # Check images and labels directories
    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    
    if not images_dir.exists() or not labels_dir.exists():
        print("❌ Images or labels directory not found")
        return False
    
    # Check splits
    splits = ['train', 'val', 'test']
    total_images = 0
    
    for split in splits:
        img_dir = images_dir / split
        lbl_dir = labels_dir / split
        
        if not img_dir.exists() or not lbl_dir.exists():
            print(f"❌ {split} directory not found")
            return False
        
        img_count = len(list(img_dir.glob("*.jpg")))
        lbl_count = len(list(lbl_dir.glob("*.txt")))
        total_images += img_count
        
        print(f"✓ {split}: {img_count} images, {lbl_count} labels")
    
    print(f"\n✓ Total: {total_images} images")
    print("✓ M3 dataset is valid and ready for training")
    
    return True

def main():
    """Validate all prepared datasets."""
    print("="*60)
    print("Dataset Validation Report")
    print("="*60)
    
    m2_valid = validate_m2_vehicle_classification()
    m4_valid = validate_m4_damage_detection()
    m3_valid = check_m3_part_segmentation()
    
    print("\n" + "="*60)
    print("Validation Summary")
    print("="*60)
    print(f"M2 Vehicle Classification: {'✓ READY' if m2_valid else '✗ NOT READY'}")
    print(f"M3 Part Segmentation: {'✓ READY' if m3_valid else '⚠️  NEEDS PREPARATION'}")
    print(f"M4 Damage Detection: {'✓ READY' if m4_valid else '✗ NOT READY'}")
    
    if m2_valid and m3_valid and m4_valid:
        print("\n🎉 All datasets are ready for training!")
        print("\nYou can now proceed with:")
        print("  1. python backend/scripts/train_yolo_vehicle.py  (M2 training)")
        print("  2. python backend/scripts/train_yolo_parts_seg.py  (M3 training)")
        print("  3. python backend/scripts/train_yolo_damage.py   (M4 YOLO training)")
    elif m2_valid and m4_valid:
        print("\n🎉 M2 and M4 datasets are ready for training!")
        print("\nYou can now proceed with:")
        print("  1. python backend/scripts/train_yolo_vehicle.py  (M2 training)")
        print("  2. python backend/scripts/train_yolo_damage.py   (M4 YOLO training)")
        
        if not m3_valid:
            print("\n⚠️  Note: M3 part segmentation dataset needs preparation")
            print("     Run: python backend/scripts/prepare_m3_part_segmentation.py")
    else:
        print("\n⚠️  Some datasets are not ready. Please fix issues above.")

if __name__ == "__main__":
    main()
