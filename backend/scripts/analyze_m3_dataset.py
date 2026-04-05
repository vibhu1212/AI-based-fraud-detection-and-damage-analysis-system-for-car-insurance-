#!/usr/bin/env python3
"""
Analyze M3 Part Segmentation Dataset
"""
import json
from pathlib import Path

def analyze_m3():
    train_ann = Path("backend/datasets/raw/part_segmentation/Car-Parts-Segmentation/trainingset/annotations.json")
    test_ann = Path("backend/datasets/raw/part_segmentation/Car-Parts-Segmentation/testset/annotations.json")
    
    print("="*60)
    print("M3 Part Segmentation Dataset Analysis")
    print("="*60)
    
    # Training set
    with open(train_ann) as f:
        train_data = json.load(f)
    
    print(f"\nTraining Set:")
    print(f"  Images: {len(train_data['images'])}")
    print(f"  Annotations: {len(train_data['annotations'])}")
    print(f"  Categories: {len(train_data['categories'])}")
    
    print(f"\nCategories:")
    for cat in train_data['categories']:
        print(f"  {cat['id']}: {cat['name']}")
    
    # Test set
    with open(test_ann) as f:
        test_data = json.load(f)
    
    print(f"\nTest Set:")
    print(f"  Images: {len(test_data['images'])}")
    print(f"  Annotations: {len(test_data['annotations'])}")
    print(f"  Categories: {len(test_data['categories'])}")
    
    # Check image directory
    train_img_dir = Path("backend/datasets/raw/part_segmentation/Car-Parts-Segmentation/trainingset/JPEGImages")
    test_img_dir = Path("backend/datasets/raw/part_segmentation/Car-Parts-Segmentation/testset/JPEGImages")
    
    train_images = list(train_img_dir.glob("*.jpg"))
    test_images = list(test_img_dir.glob("*.jpg"))
    
    print(f"\nImage Files:")
    print(f"  Training images: {len(train_images)}")
    print(f"  Test images: {len(test_images)}")
    print(f"  Total: {len(train_images) + len(test_images)}")

if __name__ == "__main__":
    analyze_m3()
