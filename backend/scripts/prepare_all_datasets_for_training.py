#!/usr/bin/env python3
"""
Prepare all M2-M4 datasets for training.
This script prepares:
- M2: Vehicle classification dataset (from Kaggle alternative)
- M3: Part segmentation dataset (from Car-Parts-Segmentation)
- M4: Damage detection dataset (from CarDD)
"""

import os
import shutil
import json
import yaml
from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split
import random

# Set random seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# Paths
RAW_DIR = Path("backend/datasets/raw")
PREPARED_DIR = Path("backend/datasets/prepared")

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
TEST_RATIO = 0.10

def prepare_m2_vehicle_classification():
    """Prepare M2 vehicle classification dataset in YOLO classification format."""
    print("\n" + "="*60)
    print("M2: Preparing Vehicle Classification Dataset")
    print("="*60)
    
    source_dir = RAW_DIR / "vehicle_classification" / "alternative" / "Vehicles"
    output_dir = PREPARED_DIR / "vehicle_classification_cls"
    
    if not source_dir.exists():
        print(f"❌ Source directory not found: {source_dir}")
        return False
    
    # Get all classes
    classes = [d.name for d in source_dir.iterdir() if d.is_dir()]
    print(f"Found {len(classes)} classes: {', '.join(classes)}")
    
    # Collect all images by class
    all_images = {}
    for class_name in classes:
        class_dir = source_dir / class_name
        images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
        all_images[class_name] = images
        print(f"  {class_name}: {len(images)} images")
    
    # Create stratified splits
    print("\nCreating stratified splits (70/20/10)...")
    
    # Prepare data for stratification
    X = []  # image paths
    y = []  # class labels
    for class_name, images in all_images.items():
        X.extend(images)
        y.extend([class_name] * len(images))
    
    # First split: train vs (val+test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, train_size=TRAIN_RATIO, random_state=RANDOM_SEED, stratify=y
    )
    
    # Second split: val vs test
    val_ratio_adjusted = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, train_size=val_ratio_adjusted, random_state=RANDOM_SEED, stratify=y_temp
    )
    
    splits = {
        'train': list(zip(X_train, y_train)),
        'val': list(zip(X_val, y_val)),
        'test': list(zip(X_test, y_test))
    }
    
    # Copy files to output directory
    for split_name, split_data in splits.items():
        print(f"\nCopying {split_name} split ({len(split_data)} images)...")
        
        for img_path, class_name in split_data:
            # Create class directory
            class_dir = output_dir / split_name / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy image
            dest_path = class_dir / img_path.name
            shutil.copy2(img_path, dest_path)
    
    # Print statistics
    print("\n✓ M2 Vehicle Classification Dataset Prepared")
    for split_name in ['train', 'val', 'test']:
        split_dir = output_dir / split_name
        total = sum(len(list((split_dir / c).glob("*"))) for c in classes if (split_dir / c).exists())
        print(f"  {split_name}: {total} images")
    
    return True

def prepare_m3_part_segmentation():
    """Prepare M3 part segmentation dataset in YOLO segmentation format."""
    print("\n" + "="*60)
    print("M3: Preparing Part Segmentation Dataset")
    print("="*60)
    
    source_dir = RAW_DIR / "part_segmentation" / "Car-Parts-Segmentation"
    output_dir = PREPARED_DIR / "part_segmentation"
    
    if not source_dir.exists():
        print(f"❌ Source directory not found: {source_dir}")
        return False
    
    # The dataset already has train/test splits in COCO format
    # We'll use the existing splits and convert to YOLO segmentation format
    
    trainset_dir = source_dir / "trainset"
    testset_dir = source_dir / "testset"
    
    if not trainset_dir.exists() or not testset_dir.exists():
        print(f"❌ Train/test directories not found")
        return False
    
    # Load annotations
    train_ann = trainset_dir / "annotations.json"
    test_ann = testset_dir / "annotations.json"
    
    with open(train_ann, 'r') as f:
        train_data = json.load(f)
    with open(test_ann, 'r') as f:
        test_data = json.load(f)
    
    print(f"Training set: {len(train_data['images'])} images, {len(train_data['annotations'])} annotations")
    print(f"Test set: {len(test_data['images'])} images, {len(test_data['annotations'])} annotations")
    
    # Extract class names
    classes = [cat['name'] for cat in train_data['categories']]
    print(f"Classes: {', '.join(classes)}")
    
    # For now, just copy the COCO format data
    # The actual conversion to YOLO segmentation format will be done during training
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy train data
    train_output = output_dir / "train"
    train_output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(train_ann, train_output / "annotations.json")
    
    # Copy train images
    train_images_src = trainset_dir / "images"
    train_images_dst = train_output / "images"
    if train_images_src.exists():
        shutil.copytree(train_images_src, train_images_dst, dirs_exist_ok=True)
    
    # Copy test data
    test_output = output_dir / "test"
    test_output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(test_ann, test_output / "annotations.json")
    
    # Copy test images
    test_images_src = testset_dir / "images"
    test_images_dst = test_output / "images"
    if test_images_src.exists():
        shutil.copytree(test_images_src, test_images_dst, dirs_exist_ok=True)
    
    # Create data.yaml for YOLO
    data_yaml = {
        'path': str(output_dir.absolute()),
        'train': 'train/images',
        'val': 'test/images',  # Using test as val for now
        'test': 'test/images',
        'names': {i: name for i, name in enumerate(classes)},
        'nc': len(classes)
    }
    
    with open(output_dir / "data.yaml", 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print("\n✓ M3 Part Segmentation Dataset Prepared (COCO format)")
    print(f"  Note: Convert to YOLO segmentation format during training")
    
    return True

def prepare_m4_damage_detection():
    """Prepare M4 damage detection dataset from CarDD."""
    print("\n" + "="*60)
    print("M4: Preparing Damage Detection Dataset (CarDD)")
    print("="*60)
    
    source_dir = RAW_DIR / "cardd" / "CarDD_release" / "CarDD_COCO"
    output_dir = PREPARED_DIR / "damage_detection"
    
    if not source_dir.exists():
        print(f"❌ Source directory not found: {source_dir}")
        return False
    
    # CarDD already has train/val/test splits in COCO format
    # Load annotations to get class information
    train_ann = source_dir / "annotations" / "instances_train2017.json"
    
    with open(train_ann, 'r') as f:
        train_data = json.load(f)
    
    classes = [cat['name'] for cat in train_data['categories']]
    print(f"Classes: {', '.join(classes)}")
    
    # Copy the entire CarDD structure
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for split in ['train2017', 'val2017', 'test2017']:
        split_src = source_dir / split
        split_dst = output_dir / split
        
        if split_src.exists():
            shutil.copytree(split_src, split_dst, dirs_exist_ok=True)
            print(f"  Copied {split}: {len(list(split_dst.glob('*.jpg')))} images")
    
    # Copy annotations
    ann_src = source_dir / "annotations"
    ann_dst = output_dir / "annotations"
    shutil.copytree(ann_src, ann_dst, dirs_exist_ok=True)
    
    # Create data.yaml for YOLO
    data_yaml = {
        'path': str(output_dir.absolute()),
        'train': 'train2017',
        'val': 'val2017',
        'test': 'test2017',
        'names': {i: cat['name'] for i, cat in enumerate(train_data['categories'])},
        'nc': len(classes)
    }
    
    with open(output_dir / "data.yaml", 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print("\n✓ M4 Damage Detection Dataset Prepared (COCO format)")
    print(f"  Note: Convert to YOLO detection format during training")
    
    return True

def main():
    """Prepare all datasets."""
    print("="*60)
    print("M2-M4 Dataset Preparation")
    print("="*60)
    
    # Create output directory
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    
    # Prepare each dataset
    m2_success = prepare_m2_vehicle_classification()
    m3_success = prepare_m3_part_segmentation()
    m4_success = prepare_m4_damage_detection()
    
    # Summary
    print("\n" + "="*60)
    print("Dataset Preparation Summary")
    print("="*60)
    print(f"M2 Vehicle Classification: {'✓ Success' if m2_success else '✗ Failed'}")
    print(f"M3 Part Segmentation: {'✓ Success' if m3_success else '✗ Failed'}")
    print(f"M4 Damage Detection: {'✓ Success' if m4_success else '✗ Failed'}")
    
    if all([m2_success, m3_success, m4_success]):
        print("\n🎉 All datasets prepared successfully!")
        print("\nNext steps:")
        print("  1. python backend/scripts/train_yolo_vehicle.py")
        print("  2. python backend/scripts/train_yolo_parts_seg.py")
        print("  3. python backend/scripts/train_yolo_damage.py")
    else:
        print("\n⚠️  Some datasets failed to prepare. Check errors above.")

if __name__ == "__main__":
    main()
