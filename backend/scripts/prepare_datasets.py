#!/usr/bin/env python3
"""
Dataset Preparation Script for InsurAI AI Pipeline Enhancement
Handles multiple dataset formats and creates unified train/val/test splits
Supports format conversion from COCO, Pascal VOC to YOLO

Features:
---------
1. Format Detection: Automatically detects dataset annotation formats
   - YOLO (labels directory with .txt files)
   - COCO (JSON files with images/annotations/categories)
   - Pascal VOC (XML files with bounding boxes)
   - Classification (class subdirectories with images)

2. Format Conversion: Converts datasets to YOLO format
   - COCO → YOLO Detection: Converts COCO bounding boxes to YOLO format
   - Pascal VOC → YOLO Detection: Converts VOC XML to YOLO format
   - Classification → YOLO Classification: Converts class folders to YOLO format
   - COCO → YOLO Segmentation: Converts COCO instance masks to YOLO polygons

3. Bounding Box Normalization: Normalizes all bbox coordinates to YOLO format
   - YOLO format: [x_center, y_center, width, height] normalized to [0, 1]
   - Handles COCO format: [x, y, width, height] in pixels
   - Handles Pascal VOC format: [xmin, ymin, xmax, ymax] in pixels

4. Dataset Merging and Splitting:
   - Merges multiple datasets of the same type
   - Creates stratified 70/20/10 train/val/test splits with fixed seed (42)
   - Uses sklearn's train_test_split for stratified sampling
   - Maintains class distribution across all splits
   - Assigns unique filenames to prevent collisions
   - Generates data.yaml files for YOLO training
   - Produces detailed split statistics reports

5. Stratified Sampling:
   - Extracts primary class from YOLO label files
   - Maintains class balance across train/val/test splits
   - Handles multi-class images (uses first class for stratification)
   - Handles images without labels (distributes randomly)
   - Falls back to random split if stratification fails (e.g., too few samples per class)

Usage:
------
    python backend/scripts/prepare_datasets.py

The script will:
1. Scan backend/datasets/raw/ for datasets
2. Detect and convert formats as needed
3. Merge datasets by type (vehicle_classification, damage_detection, part_segmentation)
4. Create unified train/val/test splits with stratification
5. Generate split statistics reports
6. Output to backend/datasets/prepared/

Requirements Addressed:
-----------------------
- Requirement 3.1: YOLO classification format converter for vehicle datasets
- Requirement 3.2: YOLO detection format converter for damage datasets
- Requirement 3.3: COCO instance segmentation format converter for part datasets
- Requirement 3.4: Bounding box normalization to YOLO format
- Requirement 3.5: Format preservation and class label handling
- Requirement 4.1: 70/20/10 train/val/test split
- Requirement 4.2: Stratified sampling to maintain class distribution
- Requirement 4.3: Fixed random seed (42) for reproducibility
- Requirement 4.4: No image appears in multiple splits
- Requirement 4.5: Organized directory structure
- Requirement 4.6: Separate directories for each dataset type
- Requirement 4.7: Unique filenames to prevent collisions
- Requirement 4.8: Split statistics reports with class distribution
"""

import os
import shutil
import yaml
import random
from pathlib import Path
from collections import defaultdict
import json
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import train_test_split
import numpy as np

# Configuration
RAW_DATASETS_DIR = Path("backend/datasets/raw")
OUTPUT_DIR = Path("backend/datasets/prepared")
RANDOM_SEED = 42

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
TEST_RATIO = 0.10

# Dataset configurations
DATASETS = {
    "curacel_ai": {
        "type": "damage_detection",
        "priority": "high",
        "description": "Primary damage detection dataset"
    },
    "indian_veichle": {
        "type": "vehicle_classification",
        "priority": "critical",
        "description": "Vehicle type classification"
    },
    "urfu_damage": {
        "type": "damage_detection",
        "priority": "medium",
        "description": "Supplementary damage data"
    },
    "cdd": {
        "type": "damage_detection",
        "priority": "medium",
        "description": "Supplementary damage data"
    },
    "warning_lights": {
        "type": "damage_detection",
        "priority": "low",
        "description": "Recent damage data"
    }
}


def setup_output_directories():
    """Create output directory structure"""
    print("📁 Setting up output directories...")
    
    # Damage detection directories
    for split in ['train', 'val', 'test']:
        (OUTPUT_DIR / 'damage_detection' / split / 'images').mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / 'damage_detection' / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Vehicle classification directories
    for split in ['train', 'val', 'test']:
        (OUTPUT_DIR / 'vehicle_classification' / split / 'images').mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / 'vehicle_classification' / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    print("✅ Output directories created")


def read_yaml_file(yaml_path):
    """Read YAML file safely"""
    try:
        with open(yaml_path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        print(f"⚠️  Could not read {yaml_path}: {e}")
        return None


# ============================================================================
# Format Conversion Functions
# ============================================================================

def normalize_bbox_to_yolo(bbox: List[float], img_width: int, img_height: int, 
                          format_type: str = 'coco') -> List[float]:
    """
    Normalize bounding box coordinates to YOLO format
    
    YOLO format: [x_center, y_center, width, height] all normalized to [0, 1]
    
    Args:
        bbox: Bounding box coordinates
        img_width: Image width in pixels
        img_height: Image height in pixels
        format_type: Input format ('coco', 'pascalvoc', 'yolo')
        
    Returns:
        Normalized YOLO format bbox [x_center, y_center, width, height]
    """
    if format_type == 'coco':
        # COCO format: [x, y, width, height] in pixels
        x, y, w, h = bbox
        x_center = (x + w / 2) / img_width
        y_center = (y + h / 2) / img_height
        width = w / img_width
        height = h / img_height
        
    elif format_type == 'pascalvoc':
        # Pascal VOC format: [xmin, ymin, xmax, ymax] in pixels
        xmin, ymin, xmax, ymax = bbox
        x_center = ((xmin + xmax) / 2) / img_width
        y_center = ((ymin + ymax) / 2) / img_height
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height
        
    elif format_type == 'yolo':
        # Already in YOLO format
        return bbox
    else:
        raise ValueError(f"Unknown format type: {format_type}")
    
    # Clamp values to [0, 1]
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    width = max(0.0, min(1.0, width))
    height = max(0.0, min(1.0, height))
    
    return [x_center, y_center, width, height]


def convert_coco_to_yolo_detection(coco_json_path: Path, output_dir: Path, 
                                   class_mapping: Optional[Dict[int, int]] = None) -> Tuple[List[str], int]:
    """
    Convert COCO format annotations to YOLO detection format
    
    Args:
        coco_json_path: Path to COCO JSON file
        output_dir: Output directory for YOLO format files
        class_mapping: Optional mapping from COCO category IDs to YOLO class IDs
        
    Returns:
        Tuple of (class_names, num_annotations)
    """
    print(f"   Converting COCO to YOLO detection: {coco_json_path.name}")
    
    # Create output directories
    images_dir = output_dir / 'images'
    labels_dir = output_dir / 'labels'
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Load COCO JSON
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)
    
    # Build category mapping
    categories = {cat['id']: cat['name'] for cat in coco_data.get('categories', [])}
    class_names = [categories[i] for i in sorted(categories.keys())]
    
    if class_mapping is None:
        # Create default mapping: COCO ID -> YOLO class index
        class_mapping = {cat_id: idx for idx, cat_id in enumerate(sorted(categories.keys()))}
    
    # Build image ID to filename mapping
    images = {img['id']: img for img in coco_data.get('images', [])}
    
    # Group annotations by image
    annotations_by_image = defaultdict(list)
    for ann in coco_data.get('annotations', []):
        annotations_by_image[ann['image_id']].append(ann)
    
    num_annotations = 0
    
    # Convert each image's annotations
    for img_id, img_info in images.items():
        img_width = img_info['width']
        img_height = img_info['height']
        img_filename = img_info['file_name']
        
        # Create label file
        label_filename = Path(img_filename).stem + '.txt'
        label_path = labels_dir / label_filename
        
        with open(label_path, 'w') as f:
            for ann in annotations_by_image.get(img_id, []):
                category_id = ann['category_id']
                bbox = ann['bbox']  # COCO format: [x, y, width, height]
                
                # Convert to YOLO format
                yolo_class_id = class_mapping.get(category_id, 0)
                yolo_bbox = normalize_bbox_to_yolo(bbox, img_width, img_height, 'coco')
                
                # Write YOLO annotation
                f.write(f"{yolo_class_id} {' '.join(map(str, yolo_bbox))}\n")
                num_annotations += 1
    
    print(f"      Converted {len(images)} images with {num_annotations} annotations")
    return class_names, num_annotations


def convert_pascalvoc_to_yolo_detection(voc_dir: Path, output_dir: Path) -> Tuple[List[str], int]:
    """
    Convert Pascal VOC format annotations to YOLO detection format
    
    Args:
        voc_dir: Directory containing Pascal VOC XML files and images
        output_dir: Output directory for YOLO format files
        
    Returns:
        Tuple of (class_names, num_annotations)
    """
    print(f"   Converting Pascal VOC to YOLO detection: {voc_dir.name}")
    
    # Create output directories
    images_dir = output_dir / 'images'
    labels_dir = output_dir / 'labels'
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all XML annotation files
    xml_files = list(voc_dir.rglob('*.xml'))
    
    # Collect all class names
    all_classes = set()
    for xml_file in xml_files:
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            for obj in root.findall('object'):
                class_name = obj.find('name').text
                all_classes.add(class_name)
        except Exception as e:
            print(f"      Warning: Could not parse {xml_file}: {e}")
    
    class_names = sorted(list(all_classes))
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    
    num_annotations = 0
    
    # Convert each XML file
    for xml_file in xml_files:
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            # Get image dimensions
            size = root.find('size')
            img_width = int(size.find('width').text)
            img_height = int(size.find('height').text)
            
            # Get image filename
            filename = root.find('filename').text
            label_filename = Path(filename).stem + '.txt'
            label_path = labels_dir / label_filename
            
            # Convert objects
            with open(label_path, 'w') as f:
                for obj in root.findall('object'):
                    class_name = obj.find('name').text
                    class_id = class_to_id[class_name]
                    
                    # Get bounding box
                    bndbox = obj.find('bndbox')
                    xmin = float(bndbox.find('xmin').text)
                    ymin = float(bndbox.find('ymin').text)
                    xmax = float(bndbox.find('xmax').text)
                    ymax = float(bndbox.find('ymax').text)
                    
                    # Convert to YOLO format
                    yolo_bbox = normalize_bbox_to_yolo(
                        [xmin, ymin, xmax, ymax], img_width, img_height, 'pascalvoc'
                    )
                    
                    # Write YOLO annotation
                    f.write(f"{class_id} {' '.join(map(str, yolo_bbox))}\n")
                    num_annotations += 1
                    
        except Exception as e:
            print(f"      Warning: Could not convert {xml_file}: {e}")
    
    print(f"      Converted {len(xml_files)} images with {num_annotations} annotations")
    return class_names, num_annotations


def convert_to_yolo_classification(source_dir: Path, output_dir: Path) -> Tuple[List[str], int]:
    """
    Convert image classification dataset to YOLO classification format
    
    Expected input structure:
        source_dir/
            class1/
                img1.jpg
                img2.jpg
            class2/
                img3.jpg
    
    YOLO classification format:
        output_dir/
            images/
                img1.jpg
                img2.jpg
            labels/
                img1.txt  (contains: class_id)
                img2.txt
    
    Args:
        source_dir: Source directory with class subdirectories
        output_dir: Output directory for YOLO classification format
        
    Returns:
        Tuple of (class_names, num_images)
    """
    print(f"   Converting to YOLO classification format: {source_dir.name}")
    
    # Create output directories
    images_dir = output_dir / 'images'
    labels_dir = output_dir / 'labels'
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all class directories (exclude output directory itself)
    class_dirs = [d for d in source_dir.iterdir() 
                  if d.is_dir() and d != output_dir and not d.name.startswith('.')]
    class_names = sorted([d.name for d in class_dirs])
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    
    num_images = 0
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    
    # Process each class directory
    for class_dir in class_dirs:
        class_name = class_dir.name
        class_id = class_to_id[class_name]
        
        # Find all images in this class
        for img_file in class_dir.iterdir():
            if img_file.suffix.lower() in image_extensions:
                # Copy image to output
                output_img = images_dir / img_file.name
                shutil.copy2(img_file, output_img)
                
                # Create label file with class ID
                label_file = labels_dir / f"{img_file.stem}.txt"
                with open(label_file, 'w') as f:
                    f.write(f"{class_id}\n")
                
                num_images += 1
    
    print(f"      Converted {num_images} images across {len(class_names)} classes")
    return class_names, num_images


def convert_coco_to_yolo_segmentation(coco_json_path: Path, output_dir: Path,
                                     class_mapping: Optional[Dict[int, int]] = None) -> Tuple[List[str], int]:
    """
    Convert COCO instance segmentation format to YOLO segmentation format
    
    YOLO segmentation format: class_id x1 y1 x2 y2 ... xn yn (normalized polygon points)
    
    Args:
        coco_json_path: Path to COCO JSON file
        output_dir: Output directory for YOLO format files
        class_mapping: Optional mapping from COCO category IDs to YOLO class IDs
        
    Returns:
        Tuple of (class_names, num_annotations)
    """
    print(f"   Converting COCO to YOLO segmentation: {coco_json_path.name}")
    
    # Create output directories
    images_dir = output_dir / 'images'
    labels_dir = output_dir / 'labels'
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Load COCO JSON
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)
    
    # Build category mapping
    categories = {cat['id']: cat['name'] for cat in coco_data.get('categories', [])}
    class_names = [categories[i] for i in sorted(categories.keys())]
    
    if class_mapping is None:
        # Create default mapping: COCO ID -> YOLO class index
        class_mapping = {cat_id: idx for idx, cat_id in enumerate(sorted(categories.keys()))}
    
    # Build image ID to filename mapping
    images = {img['id']: img for img in coco_data.get('images', [])}
    
    # Group annotations by image
    annotations_by_image = defaultdict(list)
    for ann in coco_data.get('annotations', []):
        annotations_by_image[ann['image_id']].append(ann)
    
    num_annotations = 0
    
    # Convert each image's annotations
    for img_id, img_info in images.items():
        img_width = img_info['width']
        img_height = img_info['height']
        img_filename = img_info['file_name']
        
        # Create label file
        label_filename = Path(img_filename).stem + '.txt'
        label_path = labels_dir / label_filename
        
        with open(label_path, 'w') as f:
            for ann in annotations_by_image.get(img_id, []):
                category_id = ann['category_id']
                segmentation = ann.get('segmentation', [])
                
                # Skip if no segmentation data
                if not segmentation or len(segmentation) == 0:
                    continue
                
                # Get first polygon (COCO can have multiple polygons per annotation)
                polygon = segmentation[0] if isinstance(segmentation, list) else segmentation
                
                # Normalize polygon coordinates to [0, 1]
                normalized_polygon = []
                for i in range(0, len(polygon), 2):
                    x = polygon[i] / img_width
                    y = polygon[i + 1] / img_height
                    # Clamp to [0, 1]
                    x = max(0.0, min(1.0, x))
                    y = max(0.0, min(1.0, y))
                    normalized_polygon.extend([x, y])
                
                # Convert to YOLO format
                yolo_class_id = class_mapping.get(category_id, 0)
                
                # Write YOLO segmentation annotation
                polygon_str = ' '.join(map(str, normalized_polygon))
                f.write(f"{yolo_class_id} {polygon_str}\n")
                num_annotations += 1
    
    print(f"      Converted {len(images)} images with {num_annotations} segmentation annotations")
    return class_names, num_annotations


def get_dataset_structure(dataset_path):
    """Analyze dataset structure and return available splits"""
    structure = {
        'has_train': False,
        'has_val': False,
        'has_valid': False,
        'has_test': False,
        'splits': [],
        'format': 'unknown'
    }
    
    # Check for different folder names
    if (dataset_path / 'train').exists():
        structure['has_train'] = True
        structure['splits'].append('train')
    
    if (dataset_path / 'val').exists():
        structure['has_val'] = True
        structure['splits'].append('val')
    
    if (dataset_path / 'valid').exists():
        structure['has_valid'] = True
        structure['splits'].append('valid')
    
    if (dataset_path / 'test').exists():
        structure['has_test'] = True
        structure['splits'].append('test')
    
    # Detect format
    structure['format'] = detect_dataset_format(dataset_path)
    
    return structure


def detect_dataset_format(dataset_path: Path) -> str:
    """
    Detect the annotation format of a dataset
    
    Returns:
        Format string: 'yolo', 'coco', 'pascalvoc', 'classification', or 'unknown'
    """
    # Check for COCO format (JSON files)
    coco_files = list(dataset_path.rglob('*.json'))
    if coco_files:
        # Verify it's actually COCO format
        for json_file in coco_files[:3]:  # Check first 3 JSON files
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                if isinstance(data, dict) and 'images' in data and 'annotations' in data:
                    return 'coco'
            except:
                pass
    
    # Check for Pascal VOC format (XML files)
    xml_files = list(dataset_path.rglob('*.xml'))
    if xml_files:
        # Verify it's actually Pascal VOC format
        for xml_file in xml_files[:3]:  # Check first 3 XML files
            try:
                tree = ET.parse(xml_file)
                root = tree.getroot()
                if root.find('filename') is not None and root.find('object') is not None:
                    return 'pascalvoc'
            except:
                pass
    
    # Check for YOLO format (labels directory with txt files)
    has_labels_dir = any((dataset_path / split / 'labels').exists() 
                        for split in ['train', 'val', 'test', 'valid'])
    has_images_dir = any((dataset_path / split / 'images').exists() 
                        for split in ['train', 'val', 'test', 'valid'])
    
    if has_labels_dir and has_images_dir:
        return 'yolo'
    
    # Check for data.yaml (YOLO indicator)
    if (dataset_path / 'data.yaml').exists():
        return 'yolo'
    
    # Check for classification format (class subdirectories)
    subdirs = [d for d in dataset_path.iterdir() if d.is_dir()]
    if subdirs:
        # Check if subdirectories contain images
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        for subdir in subdirs[:3]:  # Check first 3 subdirectories
            images = [f for f in subdir.iterdir() if f.suffix.lower() in image_extensions]
            if images:
                return 'classification'
    
    return 'unknown'


def auto_convert_dataset(dataset_path: Path, dataset_type: str, output_dir: Path) -> Optional[Dict]:
    """
    Automatically detect and convert dataset to YOLO format
    
    Args:
        dataset_path: Path to source dataset
        dataset_type: Type of dataset ('vehicle_classification', 'damage_detection', 'part_segmentation')
        output_dir: Output directory for converted dataset
        
    Returns:
        Dictionary with conversion results or None if conversion failed
    """
    format_detected = detect_dataset_format(dataset_path)
    
    print(f"   Detected format: {format_detected}")
    
    if format_detected == 'yolo':
        print(f"   Dataset already in YOLO format, no conversion needed")
        return None
    
    converted_classes = []
    num_annotations = 0
    
    try:
        if dataset_type == 'vehicle_classification':
            # Convert to YOLO classification format
            if format_detected == 'classification':
                converted_classes, num_annotations = convert_to_yolo_classification(
                    dataset_path, output_dir
                )
            else:
                print(f"   ⚠️  Cannot convert {format_detected} to YOLO classification")
                return None
                
        elif dataset_type == 'damage_detection':
            # Convert to YOLO detection format
            if format_detected == 'coco':
                # Find COCO JSON files
                coco_files = list(dataset_path.rglob('*.json'))
                if coco_files:
                    converted_classes, num_annotations = convert_coco_to_yolo_detection(
                        coco_files[0], output_dir
                    )
            elif format_detected == 'pascalvoc':
                converted_classes, num_annotations = convert_pascalvoc_to_yolo_detection(
                    dataset_path, output_dir
                )
            else:
                print(f"   ⚠️  Cannot convert {format_detected} to YOLO detection")
                return None
                
        elif dataset_type == 'part_segmentation':
            # Convert to YOLO segmentation format (or COCO for Mask R-CNN)
            if format_detected == 'coco':
                # Find COCO JSON files
                coco_files = list(dataset_path.rglob('*.json'))
                if coco_files:
                    converted_classes, num_annotations = convert_coco_to_yolo_segmentation(
                        coco_files[0], output_dir
                    )
            else:
                print(f"   ⚠️  Cannot convert {format_detected} to YOLO segmentation")
                return None
        
        print(f"   ✅ Conversion successful: {num_annotations} annotations")
        
        return {
            'classes': converted_classes,
            'num_annotations': num_annotations,
            'source_format': format_detected
        }
        
    except Exception as e:
        print(f"   ❌ Conversion failed: {e}")
        return None


def collect_files_from_split(split_path):
    """Collect all image and label files from a split directory"""
    files = []
    
    images_dir = split_path / 'images'
    labels_dir = split_path / 'labels'
    
    if not images_dir.exists():
        return files
    
    for img_file in images_dir.glob('*'):
        if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            # Find corresponding label
            label_file = labels_dir / f"{img_file.stem}.txt"
            
            files.append({
                'image': img_file,
                'label': label_file if label_file.exists() else None,
                'stem': img_file.stem
            })
    
    return files


def extract_primary_class_from_label(label_path: Path) -> Optional[int]:
    """
    Extract the primary class ID from a YOLO label file.
    
    For images with multiple classes, returns the first class (primary class).
    For images without labels, returns None.
    
    Args:
        label_path: Path to YOLO label file
        
    Returns:
        Primary class ID or None if no label exists
    """
    if not label_path or not label_path.exists():
        return None
    
    try:
        with open(label_path, 'r') as f:
            first_line = f.readline().strip()
            if first_line:
                # YOLO format: class_id x_center y_center width height
                parts = first_line.split()
                if parts:
                    return int(parts[0])
    except Exception as e:
        print(f"      ⚠️  Warning: Could not read label {label_path}: {e}")
    
    return None


def create_unified_split(all_files, train_ratio, val_ratio, test_ratio, seed=42):
    """
    Create unified train/val/test split with stratified sampling.
    
    Uses stratified sampling to maintain class distribution across splits.
    For images with multiple classes, uses the primary (first) class for stratification.
    For images without labels, assigns them randomly.
    
    Args:
        all_files: List of file dictionaries with 'image', 'label', and 'stem' keys
        train_ratio: Proportion for training set (e.g., 0.70)
        val_ratio: Proportion for validation set (e.g., 0.20)
        test_ratio: Proportion for test set (e.g., 0.10)
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary with 'train', 'val', 'test' keys containing file lists
    """
    random.seed(seed)
    np.random.seed(seed)
    
    print(f"\n🎯 Creating stratified splits with seed={seed}...")
    
    # Extract primary class for each file
    files_with_classes = []
    files_without_labels = []
    
    for file_info in all_files:
        primary_class = extract_primary_class_from_label(file_info['label'])
        if primary_class is not None:
            files_with_classes.append((file_info, primary_class))
        else:
            files_without_labels.append(file_info)
    
    print(f"   📊 Files with labels: {len(files_with_classes)}")
    print(f"   📊 Files without labels: {len(files_without_labels)}")
    
    # Perform stratified split on files with labels
    if files_with_classes:
        # Separate files and labels for sklearn
        files_list = [f[0] for f in files_with_classes]
        labels_list = [f[1] for f in files_with_classes]
        
        # Count class distribution
        class_counts = defaultdict(int)
        for label in labels_list:
            class_counts[label] += 1
        
        print(f"   📈 Class distribution: {len(class_counts)} classes")
        for class_id in sorted(class_counts.keys())[:10]:  # Show first 10 classes
            print(f"      - Class {class_id}: {class_counts[class_id]} images")
        if len(class_counts) > 10:
            print(f"      ... and {len(class_counts) - 10} more classes")
        
        # First split: train vs (val + test)
        # Calculate the proportion of val+test relative to the full dataset
        val_test_ratio = val_ratio + test_ratio
        
        try:
            train_files, val_test_files, train_labels, val_test_labels = train_test_split(
                files_list,
                labels_list,
                test_size=val_test_ratio,
                stratify=labels_list,
                random_state=seed
            )
            
            # Second split: val vs test
            # Calculate test proportion relative to val+test
            test_relative_ratio = test_ratio / val_test_ratio
            
            val_files, test_files, val_labels, test_labels = train_test_split(
                val_test_files,
                val_test_labels,
                test_size=test_relative_ratio,
                stratify=val_test_labels,
                random_state=seed
            )
            
            print(f"   ✅ Stratified split successful")
            
        except ValueError as e:
            # Fallback to non-stratified split if stratification fails
            # (e.g., when some classes have too few samples)
            print(f"   ⚠️  Stratification failed: {e}")
            print(f"   ⚠️  Falling back to random split (some classes may have too few samples)")
            
            random.shuffle(files_list)
            total = len(files_list)
            train_end = int(total * train_ratio)
            val_end = train_end + int(total * val_ratio)
            
            train_files = files_list[:train_end]
            val_files = files_list[train_end:val_end]
            test_files = files_list[val_end:]
    else:
        train_files = []
        val_files = []
        test_files = []
    
    # Distribute files without labels randomly across splits
    if files_without_labels:
        random.shuffle(files_without_labels)
        total_unlabeled = len(files_without_labels)
        train_end = int(total_unlabeled * train_ratio)
        val_end = train_end + int(total_unlabeled * val_ratio)
        
        train_files.extend(files_without_labels[:train_end])
        val_files.extend(files_without_labels[train_end:val_end])
        test_files.extend(files_without_labels[val_end:])
        
        print(f"   📌 Distributed {total_unlabeled} unlabeled files randomly")
    
    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }
    
    return splits


def generate_split_statistics(splits: Dict[str, List], unified_classes: List[str], 
                              dataset_type: str, output_dir: Path) -> Dict:
    """
    Generate detailed statistics report showing class distribution per split.
    
    Args:
        splits: Dictionary with 'train', 'val', 'test' keys containing file lists
        unified_classes: List of unified class names
        dataset_type: Type of dataset (for report naming)
        output_dir: Directory to save statistics report
        
    Returns:
        Dictionary containing statistics for each split
    """
    print(f"\n📊 Generating split statistics for {dataset_type}...")
    
    statistics = {}
    
    for split_name, files in splits.items():
        # Count class distribution in this split
        class_counts = defaultdict(int)
        total_annotations = 0
        files_with_labels = 0
        
        for file_info in files:
            if file_info['label'] and file_info['label'].exists():
                files_with_labels += 1
                try:
                    with open(file_info['label'], 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if parts:
                                class_id = int(parts[0])
                                class_counts[class_id] += 1
                                total_annotations += 1
                except Exception as e:
                    pass
        
        # Calculate statistics
        split_stats = {
            'total_files': len(files),
            'files_with_labels': files_with_labels,
            'files_without_labels': len(files) - files_with_labels,
            'total_annotations': total_annotations,
            'class_distribution': dict(class_counts),
            'num_classes': len(class_counts)
        }
        
        statistics[split_name] = split_stats
        
        # Print summary
        print(f"\n   📈 {split_name.upper()} Split:")
        print(f"      Total files: {split_stats['total_files']}")
        print(f"      Files with labels: {split_stats['files_with_labels']}")
        print(f"      Total annotations: {split_stats['total_annotations']}")
        print(f"      Classes present: {split_stats['num_classes']}")
        
        # Show top 10 classes by count
        if class_counts:
            sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
            print(f"      Top classes:")
            for class_id, count in sorted_classes[:10]:
                class_name = unified_classes[class_id] if class_id < len(unified_classes) else f"class_{class_id}"
                percentage = (count / total_annotations * 100) if total_annotations > 0 else 0
                print(f"         - {class_name}: {count} ({percentage:.1f}%)")
            if len(sorted_classes) > 10:
                print(f"         ... and {len(sorted_classes) - 10} more classes")
    
    # Verify no image appears in multiple splits
    print(f"\n   🔍 Verifying split integrity...")
    all_stems = set()
    duplicates_found = False
    
    for split_name, files in splits.items():
        split_stems = set(f['stem'] for f in files)
        overlap = all_stems.intersection(split_stems)
        if overlap:
            print(f"      ⚠️  WARNING: {len(overlap)} images appear in multiple splits!")
            duplicates_found = True
        all_stems.update(split_stems)
    
    if not duplicates_found:
        print(f"      ✅ No duplicates found - each image appears in exactly one split")
    
    # Save statistics to JSON file
    stats_path = output_dir / f'{dataset_type}_split_statistics.json'
    with open(stats_path, 'w') as f:
        # Convert class names for better readability
        readable_stats = {}
        for split_name, split_data in statistics.items():
            readable_stats[split_name] = split_data.copy()
            readable_stats[split_name]['class_distribution_named'] = {
                unified_classes[class_id] if class_id < len(unified_classes) else f"class_{class_id}": count
                for class_id, count in split_data['class_distribution'].items()
            }
        
        json.dump(readable_stats, f, indent=2)
    
    print(f"   💾 Saved statistics to {stats_path}")
    
    return statistics


def copy_files_to_output(files, output_base, dataset_name, split_name):
    """Copy files to output directory with unique naming"""
    copied = 0
    
    for idx, file_info in enumerate(files):
        # Create unique filename
        unique_name = f"{dataset_name}_{split_name}_{idx:05d}"
        
        # Copy image
        img_ext = file_info['image'].suffix
        output_img = output_base / split_name / 'images' / f"{unique_name}{img_ext}"
        shutil.copy2(file_info['image'], output_img)
        
        # Copy label if exists
        if file_info['label'] and file_info['label'].exists():
            output_label = output_base / split_name / 'labels' / f"{unique_name}.txt"
            shutil.copy2(file_info['label'], output_label)
        
        copied += 1
    
    return copied


def process_dataset(dataset_name, dataset_config):
    """Process a single dataset"""
    dataset_path = RAW_DATASETS_DIR / dataset_name
    
    if not dataset_path.exists():
        print(f"⚠️  Dataset not found: {dataset_name}")
        return None
    
    print(f"\n📦 Processing {dataset_name} ({dataset_config['priority']} priority)")
    print(f"   Type: {dataset_config['type']}")
    print(f"   Description: {dataset_config['description']}")
    
    # Analyze structure
    structure = get_dataset_structure(dataset_path)
    print(f"   Available splits: {', '.join(structure['splits'])}")
    print(f"   Format: {structure['format']}")
    
    # Auto-convert if needed
    if structure['format'] != 'yolo' and structure['format'] != 'unknown':
        print(f"   🔄 Auto-converting from {structure['format']} to YOLO format...")
        temp_output = dataset_path / 'converted_yolo'
        conversion_result = auto_convert_dataset(
            dataset_path, 
            dataset_config['type'], 
            temp_output
        )
        
        if conversion_result:
            # Update dataset path to use converted data
            dataset_path = temp_output
            structure = get_dataset_structure(dataset_path)
    
    # Collect all files from all available splits
    all_files = []
    
    for split in structure['splits']:
        split_path = dataset_path / split
        files = collect_files_from_split(split_path)
        all_files.extend(files)
        print(f"   - {split}: {len(files)} images")
    
    if not all_files:
        print(f"   ⚠️  No files found in {dataset_name}")
        return None
    
    print(f"   Total files: {len(all_files)}")
    
    # Read data.yaml to get class information
    yaml_path = dataset_path / 'data.yaml'
    yaml_data = read_yaml_file(yaml_path)
    
    if yaml_data:
        classes = yaml_data.get('names', [])
        print(f"   Classes: {len(classes)} - {', '.join(classes[:5])}{'...' if len(classes) > 5 else ''}")
    
    return {
        'name': dataset_name,
        'type': dataset_config['type'],
        'files': all_files,
        'classes': yaml_data.get('names', []) if yaml_data else [],
        'total_files': len(all_files)
    }


def create_semantic_class_mapping(all_datasets_classes: List[Tuple[str, List[str]]], 
                                 dataset_type: str) -> Dict[str, Dict[str, int]]:
    """
    Create unified class mappings with semantic merging rules for conflicting class names
    
    Semantic merging rules:
    - Exact matches: "dent" == "dent" → merge
    - Case-insensitive matches: "Dent" == "dent" → merge
    - Synonym detection: "scratch" == "scrape" → merge
    - Underscore/hyphen normalization: "paint_damage" == "paint-damage" → merge
    - Plural/singular: "dents" == "dent" → merge
    
    Args:
        all_datasets_classes: List of (dataset_name, class_list) tuples
        dataset_type: Type of dataset for context-specific rules
        
    Returns:
        Dictionary mapping dataset_name -> {original_class: unified_class_id}
    """
    print(f"\n🔗 Creating unified class mappings with semantic merging...")
    
    # Define semantic equivalence rules
    damage_synonyms = {
        'scratch': ['scrape', 'scratches', 'scratch'],
        'dent': ['dents', 'dent', 'dented'],
        'crack': ['cracks', 'crack', 'cracked', 'cracking'],
        'shatter': ['shattered', 'shatter', 'broken_glass'],
        'deformation': ['deformed', 'deformation', 'bent'],
        'paint_damage': ['paint-damage', 'paint_chip', 'paint_chips', 'paintdamage'],
        'glass_damage': ['glass-damage', 'glassdamage', 'broken_windshield'],
        'rust': ['rusted', 'rust', 'corrosion'],
        'missing_part': ['missing-part', 'missingpart', 'missing'],
    }
    
    vehicle_synonyms = {
        'car': ['car', 'sedan', 'automobile'],
        'truck': ['truck', 'pickup', 'lorry'],
        'bus': ['bus', 'coach'],
        'motorcycle': ['motorcycle', 'bike', 'motorbike', 'two-wheeler'],
        'auto-rickshaw': ['auto-rickshaw', 'auto_rickshaw', 'autorickshaw', 'rickshaw', 'tuk-tuk'],
        'van': ['van', 'minivan'],
    }
    
    part_synonyms = {
        'bumper': ['bumper', 'front_bumper', 'rear_bumper'],
        'door': ['door', 'front_door', 'rear_door', 'car_door'],
        'hood': ['hood', 'bonnet'],
        'fender': ['fender', 'wing', 'front_fender'],
        'windshield': ['windshield', 'windscreen', 'front_glass'],
        'headlight': ['headlight', 'head_light', 'headlamp'],
        'taillight': ['taillight', 'tail_light', 'rear_light'],
        'mirror': ['mirror', 'side_mirror', 'wing_mirror'],
        'wheel': ['wheel', 'rim', 'tire'],
        'trunk': ['trunk', 'boot'],
    }
    
    # Select appropriate synonym dictionary
    if dataset_type == 'damage_detection':
        synonyms = damage_synonyms
    elif dataset_type == 'vehicle_classification':
        synonyms = vehicle_synonyms
    elif dataset_type == 'part_segmentation':
        synonyms = part_synonyms
    else:
        synonyms = {}
    
    # Normalize class name for comparison
    def normalize_class_name(name: str) -> str:
        """Normalize class name for semantic comparison"""
        return name.lower().replace('-', '_').replace(' ', '_').strip()
    
    # Find canonical class for a given class name
    def find_canonical_class(class_name: str) -> str:
        """Find the canonical class name using semantic rules"""
        normalized = normalize_class_name(class_name)
        
        # Check if it matches any synonym group
        for canonical, variants in synonyms.items():
            normalized_variants = [normalize_class_name(v) for v in variants]
            if normalized in normalized_variants:
                return canonical
        
        # If no match found, use the normalized name as canonical
        return normalized
    
    # Collect all unique canonical classes
    canonical_classes = set()
    class_mapping_info = {}
    
    for dataset_name, class_list in all_datasets_classes:
        class_mapping_info[dataset_name] = {}
        for original_class in class_list:
            canonical = find_canonical_class(original_class)
            canonical_classes.add(canonical)
            class_mapping_info[dataset_name][original_class] = canonical
    
    # Create unified class list (sorted for consistency)
    unified_classes = sorted(list(canonical_classes))
    class_to_id = {cls: idx for idx, cls in enumerate(unified_classes)}
    
    # Create final mapping: dataset -> {original_class: unified_id}
    final_mapping = {}
    for dataset_name, original_to_canonical in class_mapping_info.items():
        final_mapping[dataset_name] = {}
        for original_class, canonical_class in original_to_canonical.items():
            unified_id = class_to_id[canonical_class]
            final_mapping[dataset_name][original_class] = unified_id
    
    # Print mapping summary
    print(f"   📊 Unified {len(canonical_classes)} classes from {len(all_datasets_classes)} datasets")
    print(f"   📋 Unified classes: {', '.join(unified_classes[:10])}{'...' if len(unified_classes) > 10 else ''}")
    
    # Print detailed mapping for each dataset
    for dataset_name, class_list in all_datasets_classes:
        original_count = len(class_list)
        mapped_classes = set(class_mapping_info[dataset_name].values())
        if original_count != len(mapped_classes):
            print(f"   🔄 {dataset_name}: {original_count} classes → {len(mapped_classes)} unified classes")
            # Show examples of merged classes
            merged_examples = []
            for canonical in mapped_classes:
                originals = [orig for orig, canon in class_mapping_info[dataset_name].items() if canon == canonical]
                if len(originals) > 1:
                    merged_examples.append(f"{canonical} ← {originals}")
            if merged_examples:
                for example in merged_examples[:3]:
                    print(f"      • {example}")
    
    return final_mapping, unified_classes


def remap_label_files(files: List[Dict], dataset_name: str, 
                     class_mapping: Dict[str, Dict[str, int]],
                     original_classes: List[str]) -> List[Dict]:
    """
    Remap class IDs in label files according to unified class mapping
    
    Args:
        files: List of file dictionaries with 'image' and 'label' paths
        dataset_name: Name of the dataset
        class_mapping: Mapping from dataset -> {original_class: unified_id}
        original_classes: Original class list for this dataset
        
    Returns:
        List of files with remapped labels
    """
    if dataset_name not in class_mapping:
        return files
    
    # Create mapping from original class ID to unified class ID
    original_to_unified = {}
    for idx, original_class in enumerate(original_classes):
        if original_class in class_mapping[dataset_name]:
            unified_id = class_mapping[dataset_name][original_class]
            original_to_unified[idx] = unified_id
    
    # Remap labels in-place
    remapped_count = 0
    for file_info in files:
        if file_info['label'] and file_info['label'].exists():
            try:
                # Read label file
                with open(file_info['label'], 'r') as f:
                    lines = f.readlines()
                
                # Remap class IDs
                remapped_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if parts:
                        original_class_id = int(parts[0])
                        if original_class_id in original_to_unified:
                            unified_class_id = original_to_unified[original_class_id]
                            parts[0] = str(unified_class_id)
                            remapped_lines.append(' '.join(parts) + '\n')
                            remapped_count += 1
                        else:
                            # Keep original if no mapping found
                            remapped_lines.append(line)
                
                # Write back remapped labels
                with open(file_info['label'], 'w') as f:
                    f.writelines(remapped_lines)
                    
            except Exception as e:
                print(f"      ⚠️  Warning: Could not remap {file_info['label']}: {e}")
    
    if remapped_count > 0:
        print(f"      ✅ Remapped {remapped_count} annotations in {dataset_name}")
    
    return files


def merge_and_split_datasets(processed_datasets, dataset_type):
    """Merge datasets of same type and create unified splits with intelligent class mapping"""
    print(f"\n🔀 Merging {dataset_type} datasets...")
    
    # Collect all files and classes of this type
    all_files = []
    datasets_with_classes = []
    
    for dataset in processed_datasets:
        if dataset and dataset['type'] == dataset_type:
            all_files.extend(dataset['files'])
            datasets_with_classes.append((dataset['name'], dataset['classes']))
            print(f"   + {dataset['name']}: {dataset['total_files']} files, {len(dataset['classes'])} classes")
    
    if not all_files:
        print(f"   ⚠️  No files found for {dataset_type}")
        return None
    
    print(f"   📦 Total files: {len(all_files)}")
    
    # Create unified class mapping with semantic merging
    class_mapping, unified_classes = create_semantic_class_mapping(
        datasets_with_classes, dataset_type
    )
    
    # Remap label files to use unified class IDs
    print(f"\n🔄 Remapping class IDs to unified mapping...")
    for dataset in processed_datasets:
        if dataset and dataset['type'] == dataset_type:
            dataset['files'] = remap_label_files(
                dataset['files'],
                dataset['name'],
                class_mapping,
                dataset['classes']
            )
    
    # Rebuild all_files list after remapping
    all_files = []
    for dataset in processed_datasets:
        if dataset and dataset['type'] == dataset_type:
            all_files.extend(dataset['files'])
    
    print(f"   ✅ Class mapping complete: {len(unified_classes)} unified classes")
    
    # Create unified splits with stratification
    splits = create_unified_split(all_files, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED)
    
    print(f"\n📊 Split distribution:")
    print(f"   - Train: {len(splits['train'])} ({len(splits['train'])/len(all_files)*100:.1f}%)")
    print(f"   - Val:   {len(splits['val'])} ({len(splits['val'])/len(all_files)*100:.1f}%)")
    print(f"   - Test:  {len(splits['test'])} ({len(splits['test'])/len(all_files)*100:.1f}%)")
    
    # Generate split statistics
    split_stats = generate_split_statistics(
        splits, 
        unified_classes, 
        dataset_type, 
        OUTPUT_DIR
    )
    
    return {
        'splits': splits,
        'classes': unified_classes,
        'total_files': len(all_files),
        'class_mapping': class_mapping,
        'split_statistics': split_stats
    }


def copy_merged_dataset(merged_data, dataset_type):
    """Copy merged dataset to output directory"""
    if not merged_data:
        return
    
    print(f"\n📋 Copying {dataset_type} files to output...")
    
    output_base = OUTPUT_DIR / dataset_type.replace('_', '_')
    
    total_copied = 0
    for split_name, files in merged_data['splits'].items():
        copied = copy_files_to_output(files, output_base, dataset_type, split_name)
        print(f"   ✅ {split_name}: {copied} files copied")
        total_copied += 1
    
    print(f"   Total: {total_copied} files copied")
    
    # Create data.yaml with class mapping info
    create_data_yaml(
        output_base, 
        merged_data['classes'], 
        dataset_type,
        merged_data.get('class_mapping')
    )


def create_data_yaml(output_base, classes, dataset_type, class_mapping=None):
    """
    Create data.yaml file for YOLO training with correct paths and class names
    
    Args:
        output_base: Base output directory
        classes: List of unified class names
        dataset_type: Type of dataset
        class_mapping: Optional class mapping information for documentation
    """
    yaml_content = {
        'path': str(output_base.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': len(classes),
        'names': classes
    }
    
    # Add metadata comments
    yaml_path = output_base / 'data.yaml'
    with open(yaml_path, 'w') as f:
        f.write(f"# Dataset: {dataset_type}\n")
        f.write(f"# Generated by prepare_datasets.py\n")
        f.write(f"# Total classes: {len(classes)}\n")
        if class_mapping:
            f.write(f"# Class mapping applied: semantic merging enabled\n")
        f.write(f"\n")
        yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)
    
    print(f"   ✅ Created {yaml_path}")
    print(f"      - {len(classes)} classes: {', '.join(classes[:5])}{'...' if len(classes) > 5 else ''}")
    
    # Save detailed class mapping information if available
    if class_mapping:
        save_class_mapping_info(output_base, class_mapping, classes, dataset_type)


def save_class_mapping_info(output_base, class_mapping, unified_classes, dataset_type):
    """
    Save detailed class mapping information to a JSON file for reference
    
    Args:
        output_base: Base output directory
        class_mapping: Dictionary mapping dataset -> {original_class: unified_id}
        unified_classes: List of unified class names
        dataset_type: Type of dataset
    """
    mapping_info = {
        'dataset_type': dataset_type,
        'unified_classes': unified_classes,
        'num_unified_classes': len(unified_classes),
        'dataset_mappings': {}
    }
    
    # Convert class mapping to human-readable format
    for dataset_name, original_to_id in class_mapping.items():
        mapping_info['dataset_mappings'][dataset_name] = {
            'original_classes': list(original_to_id.keys()),
            'mapping': {
                original: {
                    'unified_id': unified_id,
                    'unified_name': unified_classes[unified_id]
                }
                for original, unified_id in original_to_id.items()
            }
        }
    
    # Save to JSON file
    mapping_path = output_base / 'class_mapping.json'
    with open(mapping_path, 'w') as f:
        json.dump(mapping_info, f, indent=2)
    
    print(f"   📄 Saved class mapping details to {mapping_path}")


def generate_statistics_report(processed_datasets):
    """Generate statistics report"""
    print("\n" + "="*60)
    print("📊 DATASET PREPARATION SUMMARY")
    print("="*60)
    
    # Overall statistics
    total_damage_files = sum(d['total_files'] for d in processed_datasets if d and d['type'] == 'damage_detection')
    total_vehicle_files = sum(d['total_files'] for d in processed_datasets if d and d['type'] == 'vehicle_classification')
    
    print(f"\n📈 Overall Statistics:")
    print(f"   Damage Detection: {total_damage_files} images")
    print(f"   Vehicle Classification: {total_vehicle_files} images")
    print(f"   Total: {total_damage_files + total_vehicle_files} images")
    
    # Per-dataset breakdown
    print(f"\n📦 Per-Dataset Breakdown:")
    for dataset in processed_datasets:
        if dataset:
            print(f"   {dataset['name']:20s} | {dataset['type']:25s} | {dataset['total_files']:5d} images | {len(dataset['classes']):3d} classes")
    
    # Output structure
    print(f"\n📁 Output Structure:")
    print(f"   {OUTPUT_DIR}/")
    print(f"   ├── damage_detection/")
    print(f"   │   ├── train/ (70%)")
    print(f"   │   ├── val/   (20%)")
    print(f"   │   ├── test/  (10%)")
    print(f"   │   └── data.yaml")
    print(f"   └── vehicle_classification/")
    print(f"       ├── train/ (70%)")
    print(f"       ├── val/   (20%)")
    print(f"       ├── test/  (10%)")
    print(f"       └── data.yaml")
    
    print("\n✅ Dataset preparation complete!")
    print(f"   Ready for training with YOLOv8")
    print(f"   Next step: python scripts/train_yolo_damage.py")


def main():
    """Main execution"""
    print("="*60)
    print("🚀 InsurAI Dataset Preparation Script")
    print("="*60)
    
    # Setup directories
    setup_output_directories()
    
    # Process each dataset
    processed_datasets = []
    for dataset_name, dataset_config in DATASETS.items():
        result = process_dataset(dataset_name, dataset_config)
        processed_datasets.append(result)
    
    # Merge and split damage detection datasets
    damage_merged = merge_and_split_datasets(processed_datasets, 'damage_detection')
    if damage_merged:
        copy_merged_dataset(damage_merged, 'damage_detection')
    
    # Merge and split vehicle classification datasets
    vehicle_merged = merge_and_split_datasets(processed_datasets, 'vehicle_classification')
    if vehicle_merged:
        copy_merged_dataset(vehicle_merged, 'vehicle_classification')
    
    # Generate report
    generate_statistics_report(processed_datasets)


if __name__ == "__main__":
    main()
