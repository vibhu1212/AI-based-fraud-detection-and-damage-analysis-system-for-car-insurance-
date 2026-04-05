#!/usr/bin/env python3
"""
Analyze CarDD dataset structure and contents.
"""

import json
from pathlib import Path
from collections import Counter

def analyze_cardd():
    """Analyze CarDD dataset structure."""
    cardd_path = Path("backend/datasets/raw/cardd/CarDD_release/CarDD_COCO")
    
    print("=" * 60)
    print("CarDD Dataset Analysis")
    print("=" * 60)
    
    # Check directory structure
    print("\n1. Directory Structure:")
    for item in sorted(cardd_path.iterdir()):
        if item.is_dir():
            file_count = len(list(item.rglob("*")))
            print(f"   {item.name}/ ({file_count} items)")
        else:
            print(f"   {item.name}")
    
    # Analyze annotations
    annotations_dir = cardd_path / "annotations"
    print("\n2. Annotation Files:")
    for ann_file in sorted(annotations_dir.glob("*.json")):
        with open(ann_file, 'r') as f:
            data = json.load(f)
        
        num_images = len(data.get('images', []))
        num_annotations = len(data.get('annotations', []))
        categories = data.get('categories', [])
        
        print(f"\n   {ann_file.name}:")
        print(f"      Images: {num_images}")
        print(f"      Annotations: {num_annotations}")
        print(f"      Categories: {len(categories)}")
        
        if categories:
            print(f"      Damage types:")
            for cat in categories:
                print(f"         - {cat['name']} (id: {cat['id']})")
    
    # Count images per split
    print("\n3. Image Counts:")
    for split in ['train2017', 'val2017', 'test2017']:
        split_dir = cardd_path / split
        if split_dir.exists():
            image_count = len(list(split_dir.glob("*.jpg")))
            print(f"   {split}: {image_count} images")
    
    # Analyze class distribution in training set
    train_ann_path = annotations_dir / "instances_train2017.json"
    if train_ann_path.exists():
        with open(train_ann_path, 'r') as f:
            train_data = json.load(f)
        
        # Count annotations per category
        category_counts = Counter()
        for ann in train_data['annotations']:
            category_counts[ann['category_id']] += 1
        
        # Map category IDs to names
        cat_id_to_name = {cat['id']: cat['name'] for cat in train_data['categories']}
        
        print("\n4. Training Set Class Distribution:")
        for cat_id, count in category_counts.most_common():
            cat_name = cat_id_to_name.get(cat_id, f"Unknown_{cat_id}")
            print(f"   {cat_name}: {count} annotations")
    
    print("\n" + "=" * 60)
    print("✓ CarDD dataset analysis complete")
    print("=" * 60)

if __name__ == "__main__":
    analyze_cardd()
