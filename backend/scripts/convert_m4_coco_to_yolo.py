#!/usr/bin/env python3
"""
Convert M4 CarDD COCO format to YOLO format
Creates .txt label files for YOLO training
"""
import json
from pathlib import Path
from tqdm import tqdm

def convert_coco_to_yolo(coco_json_path, images_dir, labels_dir, img_width=640, img_height=640):
    """Convert COCO annotations to YOLO format"""
    
    # Load COCO annotations
    with open(coco_json_path) as f:
        coco_data = json.load(f)
    
    # Create labels directory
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
    skipped_count = 0
    
    for img_info in tqdm(coco_data['images'], desc=f"Converting {coco_json_path.stem}"):
        img_id = img_info['id']
        img_filename = img_info['file_name']
        img_width = img_info['width']
        img_height = img_info['height']
        
        # Get annotations for this image
        anns = img_to_anns.get(img_id, [])
        
        if not anns:
            skipped_count += 1
            continue
        
        # Create YOLO label file
        label_filename = Path(img_filename).stem + '.txt'
        label_path = labels_dir / label_filename
        
        with open(label_path, 'w') as f:
            for ann in anns:
                # YOLO class id (0-indexed)
                class_id = ann['category_id'] - 1  # COCO is 1-indexed
                
                # Get bounding box [x, y, width, height] in pixels
                bbox = ann['bbox']
                x_min, y_min, box_width, box_height = bbox
                
                # Convert to YOLO format: [x_center, y_center, width, height] normalized
                x_center = (x_min + box_width / 2) / img_width
                y_center = (y_min + box_height / 2) / img_height
                norm_width = box_width / img_width
                norm_height = box_height / img_height
                
                # Ensure values are within [0, 1]
                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                norm_width = max(0, min(1, norm_width))
                norm_height = max(0, min(1, norm_height))
                
                # Write YOLO format: class_id x_center y_center width height
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}\n")
        
        converted_count += 1
    
    return converted_count, skipped_count

def main():
    print("="*60)
    print("Converting M4 CarDD Dataset: COCO → YOLO Format")
    print("="*60)
    
    base_dir = Path("backend/datasets/prepared/damage_detection")
    
    # Convert each split
    splits = {
        'train2017': 'instances_train2017.json',
        'val2017': 'instances_val2017.json',
        'test2017': 'instances_test2017.json'
    }
    
    total_converted = 0
    total_skipped = 0
    
    for split_name, ann_file in splits.items():
        print(f"\n{split_name}:")
        
        coco_json = base_dir / "annotations" / ann_file
        images_dir = base_dir / split_name
        labels_dir = base_dir / "labels" / split_name
        
        if not coco_json.exists():
            print(f"  ❌ Annotation file not found: {coco_json}")
            continue
        
        converted, skipped = convert_coco_to_yolo(coco_json, images_dir, labels_dir)
        
        print(f"  ✅ Converted: {converted} images")
        if skipped > 0:
            print(f"  ⚠️  Skipped: {skipped} images (no annotations)")
        
        total_converted += converted
        total_skipped += skipped
    
    # Update data.yaml to point to labels
    print(f"\nUpdating data.yaml...")
    data_yaml_path = base_dir / "data.yaml"
    
    # Read existing data.yaml
    import yaml
    with open(data_yaml_path) as f:
        data_yaml = yaml.safe_load(f)
    
    # Update to use images/labels structure
    data_yaml['train'] = 'train2017'
    data_yaml['val'] = 'val2017'
    data_yaml['test'] = 'test2017'
    
    # Write updated data.yaml
    with open(data_yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)
    
    print(f"✅ data.yaml updated")
    
    print("\n" + "="*60)
    print("✅ Conversion Complete!")
    print("="*60)
    print(f"\nTotal converted: {total_converted} images")
    if total_skipped > 0:
        print(f"Total skipped: {total_skipped} images (no annotations)")
    print(f"\nLabels saved to: {base_dir}/labels/")
    print(f"\nReady for YOLO11 training!")

if __name__ == "__main__":
    main()
