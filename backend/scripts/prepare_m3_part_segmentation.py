#!/usr/bin/env python3
"""
Prepare M3 Part Segmentation Dataset for YOLO11 Training
Converts COCO format to YOLO segmentation format with proper splits
"""
import json
import shutil
from pathlib import Path
import random
import yaml

def convert_coco_to_yolo_seg(coco_data, output_dir, split_name):
    """Convert COCO annotations to YOLO segmentation format."""
    images_dir = output_dir / "images" / split_name
    labels_dir = output_dir / "labels" / split_name
    
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Create image_id to annotations mapping
    img_to_anns = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in img_to_anns:
            img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)
    
    # Create image_id to image info mapping
    img_id_to_info = {img['id']: img for img in coco_data['images']}
    
    converted_count = 0
    for img_info in coco_data['images']:
        img_id = img_info['id']
        img_filename = img_info['file_name']
        img_width = img_info['width']
        img_height = img_info['height']
        
        # Get annotations for this image
        anns = img_to_anns.get(img_id, [])
        if not anns:
            continue
        
        # Create YOLO label file
        label_filename = Path(img_filename).stem + '.txt'
        label_path = labels_dir / label_filename
        
        with open(label_path, 'w') as f:
            for ann in anns:
                # Skip background class (id=1)
                if ann['category_id'] == 1:
                    continue
                
                # YOLO class id (0-indexed, skip background)
                class_id = ann['category_id'] - 2  # -1 for 0-index, -1 to skip background
                
                # Get segmentation polygon
                if 'segmentation' not in ann or not ann['segmentation']:
                    continue
                
                segmentation = ann['segmentation'][0]  # Get first polygon
                
                # Normalize coordinates
                normalized_seg = []
                for i in range(0, len(segmentation), 2):
                    x = segmentation[i] / img_width
                    y = segmentation[i + 1] / img_height
                    normalized_seg.extend([x, y])
                
                # Write YOLO format: class_id x1 y1 x2 y2 ... xn yn
                line = f"{class_id} " + " ".join(f"{coord:.6f}" for coord in normalized_seg)
                f.write(line + "\n")
        
        converted_count += 1
    
    return converted_count

def prepare_m3_dataset():
    """Prepare M3 part segmentation dataset."""
    print("="*60)
    print("Preparing M3 Part Segmentation Dataset")
    print("="*60)
    
    # Paths
    raw_dir = Path("backend/datasets/raw/m3/part/segmentation/dsmlr_car_parts_segmentation")
    output_dir = Path("backend/datasets/prepared/part_segmentation")
    
    # Load training and test annotations
    print("\nLoading annotations...")
    with open(raw_dir / "trainingset" / "annotations.json") as f:
        train_data = json.load(f)
    
    with open(raw_dir / "testset" / "annotations.json") as f:
        test_data = json.load(f)
    
    print(f"✓ Training: {len(train_data['images'])} images, {len(train_data['annotations'])} annotations")
    print(f"✓ Test: {len(test_data['images'])} images, {len(test_data['annotations'])} annotations")
    
    # Split training data into train/val (80/20)
    train_images = train_data['images']
    random.seed(42)
    shuffled_imgs = list(train_images)
    random.shuffle(shuffled_imgs)
    split_idx = int(len(shuffled_imgs) * 0.8)
    train_imgs = shuffled_imgs[:split_idx]
    val_imgs = shuffled_imgs[split_idx:]
    
    print(f"\nSplitting dataset:")
    print(f"  Train: {len(train_imgs)} images")
    print(f"  Val: {len(val_imgs)} images")
    print(f"  Test: {len(test_data['images'])} images")
    
    # Create train split data
    train_img_ids = {img['id'] for img in train_imgs}
    train_split_data = {
        'images': train_imgs,
        'annotations': [ann for ann in train_data['annotations'] if ann['image_id'] in train_img_ids],
        'categories': train_data['categories']
    }
    
    # Create val split data
    val_img_ids = {img['id'] for img in val_imgs}
    val_split_data = {
        'images': val_imgs,
        'annotations': [ann for ann in train_data['annotations'] if ann['image_id'] in val_img_ids],
        'categories': train_data['categories']
    }
    
    # Convert to YOLO format
    print("\nConverting to YOLO segmentation format...")
    
    # Train split
    print("  Converting train split...")
    train_count = convert_coco_to_yolo_seg(train_split_data, output_dir, "train")
    
    # Val split
    print("  Converting val split...")
    val_count = convert_coco_to_yolo_seg(val_split_data, output_dir, "val")
    
    # Test split
    print("  Converting test split...")
    test_count = convert_coco_to_yolo_seg(test_data, output_dir, "test")
    
    print(f"\n✓ Converted {train_count} train images")
    print(f"✓ Converted {val_count} val images")
    print(f"✓ Converted {test_count} test images")
    
    # Copy images
    print("\nCopying images...")
    
    # Train images
    train_img_dir = output_dir / "images" / "train"
    for img_info in train_imgs:
        src = raw_dir / "trainingset" / "JPEGImages" / img_info['file_name']
        dst = train_img_dir / img_info['file_name']
        if src.exists():
            shutil.copy2(src, dst)
    
    # Val images
    val_img_dir = output_dir / "images" / "val"
    for img_info in val_imgs:
        src = raw_dir / "trainingset" / "JPEGImages" / img_info['file_name']
        dst = val_img_dir / img_info['file_name']
        if src.exists():
            shutil.copy2(src, dst)
    
    # Test images
    test_img_dir = output_dir / "images" / "test"
    for img_info in test_data['images']:
        src = raw_dir / "testset" / "JPEGImages" / img_info['file_name']
        dst = test_img_dir / img_info['file_name']
        if src.exists():
            shutil.copy2(src, dst)
    
    print("✓ Images copied")
    
    # Create data.yaml
    print("\nCreating data.yaml...")
    
    # Get class names (skip background)
    class_names = [cat['name'] for cat in train_data['categories'] if cat['id'] != 1]
    
    data_yaml = {
        'path': str(output_dir.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': len(class_names),
        'names': class_names
    }
    
    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)
    
    print(f"✓ data.yaml created with {len(class_names)} classes")
    
    print("\n" + "="*60)
    print("✅ M3 Part Segmentation Dataset Prepared!")
    print("="*60)
    print(f"\nDataset location: {output_dir}")
    print(f"Classes: {len(class_names)}")
    print(f"  {', '.join(class_names[:5])}...")
    print(f"\nReady for training with:")
    print(f"  python backend/scripts/train_yolo_parts_seg.py")

if __name__ == "__main__":
    prepare_m3_dataset()
