#!/usr/bin/env python3
"""
Dataset Structure Analysis Script for M2-M4 Model Training Integration

This script analyzes downloaded datasets to understand their structure, annotation formats,
class distributions, and quality metrics. It provides comprehensive reports to guide
preprocessing and training decisions.

Features:
- Directory structure analysis
- Annotation format detection (YOLO, COCO, Pascal VOC, custom)
- Class distribution calculation
- Dataset statistics (image count, resolution, aspect ratios)
- Duplicate image detection using file hashing
- Validation against training requirements
"""

import os
import sys
import json
import hashlib
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, asdict
from collections import Counter, defaultdict
import xml.etree.ElementTree as ET

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ImageStatistics:
    """Statistics about images in a dataset"""
    total_images: int
    mean_width: float
    mean_height: float
    min_width: int
    max_width: int
    min_height: int
    max_height: int
    aspect_ratios: List[float]
    file_formats: Dict[str, int]


@dataclass
class DatasetAnalysis:
    """Complete analysis of a dataset"""
    dataset_path: str
    dataset_name: str
    annotation_format: str
    num_images: int
    num_annotations: int
    classes: Dict[str, int]
    image_stats: ImageStatistics
    duplicates: List[Tuple[str, str]]
    has_train_split: bool
    has_val_split: bool
    has_test_split: bool
    analysis_date: str
    validation_status: str
    validation_messages: List[str]


class AnnotationFormatDetector:
    """Detects annotation format of a dataset"""
    
    @staticmethod
    def detect_format(dataset_path: Path) -> str:
        """
        Detect annotation format by examining directory structure and files
        
        Args:
            dataset_path: Path to dataset directory
            
        Returns:
            Format string: "YOLO", "COCO", "PascalVOC", "Custom", or "Unknown"
        """
        # Check for COCO format (JSON files)
        coco_indicators = list(dataset_path.rglob('*.json'))
        if coco_indicators:
            # Verify it's actually COCO format
            for json_file in coco_indicators:
                if AnnotationFormatDetector._is_coco_format(json_file):
                    return "COCO"
        
        # Check for Pascal VOC format (XML files)
        voc_indicators = list(dataset_path.rglob('*.xml'))
        if voc_indicators:
            # Verify it's actually Pascal VOC format
            for xml_file in voc_indicators:
                if AnnotationFormatDetector._is_pascalvoc_format(xml_file):
                    return "PascalVOC"
        
        # Check for YOLO format (txt files with specific structure)
        txt_files = list(dataset_path.rglob('*.txt'))
        if txt_files:
            # Check if there's a labels directory
            has_labels_dir = any((dataset_path / split / 'labels').exists() 
                                for split in ['train', 'val', 'test', 'valid'])
            has_images_dir = any((dataset_path / split / 'images').exists() 
                                for split in ['train', 'val', 'test', 'valid'])
            
            if has_labels_dir and has_images_dir:
                # Verify YOLO format by checking file content
                for txt_file in txt_files[:5]:  # Check first 5 files
                    if AnnotationFormatDetector._is_yolo_format(txt_file):
                        return "YOLO"
        
        # Check for data.yaml (YOLO indicator)
        if (dataset_path / 'data.yaml').exists():
            return "YOLO"
        
        # Check for custom formats
        if AnnotationFormatDetector._has_custom_structure(dataset_path):
            return "Custom"
        
        return "Unknown"
    
    @staticmethod
    def _is_coco_format(json_path: Path) -> bool:
        """Check if JSON file is in COCO format"""
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            # COCO format has specific keys
            required_keys = {'images', 'annotations', 'categories'}
            return required_keys.issubset(data.keys())
        except Exception:
            return False
    
    @staticmethod
    def _is_pascalvoc_format(xml_path: Path) -> bool:
        """Check if XML file is in Pascal VOC format"""
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # Pascal VOC has specific structure
            required_tags = {'filename', 'size', 'object'}
            found_tags = {child.tag for child in root}
            
            return required_tags.issubset(found_tags)
        except Exception:
            return False
    
    @staticmethod
    def _is_yolo_format(txt_path: Path) -> bool:
        """Check if txt file is in YOLO format"""
        try:
            with open(txt_path, 'r') as f:
                lines = f.readlines()
            
            if not lines:
                return True  # Empty file is valid YOLO format
            
            # YOLO format: class_id x_center y_center width height
            for line in lines[:5]:  # Check first 5 lines
                parts = line.strip().split()
                if len(parts) < 5:
                    return False
                
                # Check if values are numeric
                try:
                    class_id = int(parts[0])
                    coords = [float(x) for x in parts[1:5]]
                    
                    # YOLO coordinates should be normalized (0-1)
                    if not all(0 <= c <= 1 for c in coords):
                        return False
                except ValueError:
                    return False
            
            return True
        except Exception:
            return False
    
    @staticmethod
    def _has_custom_structure(dataset_path: Path) -> bool:
        """Check if dataset has a custom structure"""
        # Look for common custom indicators
        has_images = any(dataset_path.rglob(f'*.{ext}') 
                        for ext in ['jpg', 'jpeg', 'png', 'bmp'])
        has_annotations = any(dataset_path.rglob(f'*.{ext}') 
                             for ext in ['txt', 'json', 'xml', 'csv'])
        
        return has_images and has_annotations


class DatasetAnalyzer:
    """Analyzes dataset structure and extracts statistics"""
    
    def __init__(self, dataset_path: Path):
        """
        Initialize dataset analyzer
        
        Args:
            dataset_path: Path to dataset directory
        """
        self.dataset_path = Path(dataset_path)
        self.dataset_name = self.dataset_path.name
        
    def analyze(self) -> DatasetAnalysis:
        """
        Perform complete dataset analysis
        
        Returns:
            DatasetAnalysis object with all analysis results
        """
        logger.info(f"Analyzing dataset: {self.dataset_name}")
        
        # Detect annotation format
        annotation_format = AnnotationFormatDetector.detect_format(self.dataset_path)
        logger.info(f"Detected annotation format: {annotation_format}")
        
        # Analyze directory structure
        has_train, has_val, has_test = self._analyze_directory_structure()
        
        # Extract class distribution
        classes, num_annotations = self._extract_class_distribution(annotation_format)
        
        # Calculate image statistics
        image_stats = self._calculate_image_statistics()
        
        # Detect duplicates
        duplicates = self._detect_duplicates()
        
        # Validate dataset
        validation_status, validation_messages = self._validate_dataset(
            annotation_format, classes, image_stats
        )
        
        analysis = DatasetAnalysis(
            dataset_path=str(self.dataset_path),
            dataset_name=self.dataset_name,
            annotation_format=annotation_format,
            num_images=image_stats.total_images,
            num_annotations=num_annotations,
            classes=classes,
            image_stats=image_stats,
            duplicates=duplicates,
            has_train_split=has_train,
            has_val_split=has_val,
            has_test_split=has_test,
            analysis_date=datetime.now().isoformat(),
            validation_status=validation_status,
            validation_messages=validation_messages
        )
        
        return analysis
    
    def _analyze_directory_structure(self) -> Tuple[bool, bool, bool]:
        """
        Analyze directory structure to identify splits
        
        Returns:
            Tuple of (has_train, has_val, has_test)
        """
        has_train = (self.dataset_path / 'train').exists()
        has_val = (self.dataset_path / 'val').exists() or (self.dataset_path / 'valid').exists()
        has_test = (self.dataset_path / 'test').exists()
        
        logger.info(f"Directory structure: train={has_train}, val={has_val}, test={has_test}")
        
        return has_train, has_val, has_test
    
    def _extract_class_distribution(self, annotation_format: str) -> Tuple[Dict[str, int], int]:
        """
        Extract class distribution from annotations
        
        Args:
            annotation_format: Detected annotation format
            
        Returns:
            Tuple of (class_distribution_dict, total_annotations)
        """
        if annotation_format == "YOLO":
            return self._extract_yolo_classes()
        elif annotation_format == "COCO":
            return self._extract_coco_classes()
        elif annotation_format == "PascalVOC":
            return self._extract_pascalvoc_classes()
        else:
            return {}, 0
    
    def _extract_yolo_classes(self) -> Tuple[Dict[str, int], int]:
        """Extract class distribution from YOLO format"""
        class_counts = Counter()
        total_annotations = 0
        
        # Find all label files
        label_files = list(self.dataset_path.rglob('*.txt'))
        
        # Exclude data.yaml and other non-label files
        label_files = [f for f in label_files if 'labels' in str(f.parent) or f.parent == self.dataset_path]
        
        for label_file in label_files:
            try:
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                
                for line in lines:
                    parts = line.strip().split()
                    if parts:
                        class_id = int(parts[0])
                        class_counts[class_id] += 1
                        total_annotations += 1
            except Exception as e:
                logger.warning(f"Could not read label file {label_file}: {e}")
        
        # Try to get class names from data.yaml
        class_names = self._get_yolo_class_names()
        
        # Convert class IDs to names
        class_distribution = {}
        for class_id, count in class_counts.items():
            if class_names and class_id < len(class_names):
                class_name = class_names[class_id]
            else:
                class_name = f"class_{class_id}"
            class_distribution[class_name] = count
        
        return class_distribution, total_annotations
    
    def _get_yolo_class_names(self) -> Optional[List[str]]:
        """Get class names from data.yaml"""
        yaml_path = self.dataset_path / 'data.yaml'
        if not yaml_path.exists():
            return None
        
        try:
            import yaml
            with open(yaml_path, 'r') as f:
                data = yaml.safe_load(f)
            return data.get('names', [])
        except Exception as e:
            logger.warning(f"Could not read data.yaml: {e}")
            return None
    
    def _extract_coco_classes(self) -> Tuple[Dict[str, int], int]:
        """Extract class distribution from COCO format"""
        class_counts = Counter()
        total_annotations = 0
        
        # Find COCO JSON files
        json_files = list(self.dataset_path.rglob('*.json'))
        
        for json_file in json_files:
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                if not isinstance(data, dict) or 'annotations' not in data:
                    continue
                
                # Get category mapping
                categories = {cat['id']: cat['name'] for cat in data.get('categories', [])}
                
                # Count annotations per category
                for ann in data['annotations']:
                    cat_id = ann.get('category_id')
                    if cat_id in categories:
                        class_counts[categories[cat_id]] += 1
                        total_annotations += 1
            except Exception as e:
                logger.warning(f"Could not read JSON file {json_file}: {e}")
        
        return dict(class_counts), total_annotations
    
    def _extract_pascalvoc_classes(self) -> Tuple[Dict[str, int], int]:
        """Extract class distribution from Pascal VOC format"""
        class_counts = Counter()
        total_annotations = 0
        
        # Find all XML files
        xml_files = list(self.dataset_path.rglob('*.xml'))
        
        for xml_file in xml_files:
            try:
                tree = ET.parse(xml_file)
                root = tree.getroot()
                
                for obj in root.findall('object'):
                    class_name = obj.find('name').text
                    class_counts[class_name] += 1
                    total_annotations += 1
            except Exception as e:
                logger.warning(f"Could not read XML file {xml_file}: {e}")
        
        return dict(class_counts), total_annotations
    
    def _calculate_image_statistics(self) -> ImageStatistics:
        """Calculate statistics about images in the dataset"""
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(self.dataset_path.rglob(f'*{ext}'))
            image_files.extend(self.dataset_path.rglob(f'*{ext.upper()}'))
        
        if not image_files:
            return ImageStatistics(
                total_images=0,
                mean_width=0,
                mean_height=0,
                min_width=0,
                max_width=0,
                min_height=0,
                max_height=0,
                aspect_ratios=[],
                file_formats={}
            )
        
        widths = []
        heights = []
        aspect_ratios = []
        file_formats = Counter()
        
        # Sample images for statistics (to avoid processing too many)
        sample_size = min(len(image_files), 1000)
        import random
        sampled_files = random.sample(image_files, sample_size)
        
        try:
            from PIL import Image
            
            for img_file in sampled_files:
                try:
                    with Image.open(img_file) as img:
                        width, height = img.size
                        widths.append(width)
                        heights.append(height)
                        aspect_ratios.append(width / height if height > 0 else 0)
                        file_formats[img_file.suffix.lower()] += 1
                except Exception as e:
                    logger.warning(f"Could not read image {img_file}: {e}")
        except ImportError:
            logger.warning("PIL not available, skipping detailed image statistics")
        
        return ImageStatistics(
            total_images=len(image_files),
            mean_width=sum(widths) / len(widths) if widths else 0,
            mean_height=sum(heights) / len(heights) if heights else 0,
            min_width=min(widths) if widths else 0,
            max_width=max(widths) if widths else 0,
            min_height=min(heights) if heights else 0,
            max_height=max(heights) if heights else 0,
            aspect_ratios=aspect_ratios,
            file_formats=dict(file_formats)
        )
    
    def _detect_duplicates(self) -> List[Tuple[str, str]]:
        """
        Detect duplicate images using file hashing
        
        Returns:
            List of tuples containing paths to duplicate image pairs
        """
        logger.info("Detecting duplicate images...")
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(self.dataset_path.rglob(f'*{ext}'))
            image_files.extend(self.dataset_path.rglob(f'*{ext.upper()}'))
        
        # Calculate hashes
        hash_to_files = defaultdict(list)
        
        for img_file in image_files:
            try:
                file_hash = self._calculate_file_hash(img_file)
                hash_to_files[file_hash].append(str(img_file))
            except Exception as e:
                logger.warning(f"Could not hash file {img_file}: {e}")
        
        # Find duplicates
        duplicates = []
        for file_hash, files in hash_to_files.items():
            if len(files) > 1:
                # Add all pairs of duplicates
                for i in range(len(files)):
                    for j in range(i + 1, len(files)):
                        duplicates.append((files[i], files[j]))
        
        logger.info(f"Found {len(duplicates)} duplicate pairs")
        
        return duplicates
    
    @staticmethod
    def _calculate_file_hash(file_path: Path, chunk_size: int = 8192) -> str:
        """
        Calculate MD5 hash of a file
        
        Args:
            file_path: Path to file
            chunk_size: Size of chunks to read
            
        Returns:
            MD5 hash string
        """
        md5_hash = hashlib.md5()
        
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(chunk_size), b''):
                md5_hash.update(chunk)
        
        return md5_hash.hexdigest()
    
    def _validate_dataset(
        self,
        annotation_format: str,
        classes: Dict[str, int],
        image_stats: ImageStatistics
    ) -> Tuple[str, List[str]]:
        """
        Validate dataset against training requirements
        
        Args:
            annotation_format: Detected annotation format
            classes: Class distribution
            image_stats: Image statistics
            
        Returns:
            Tuple of (validation_status, validation_messages)
        """
        messages = []
        status = "PASS"
        
        # Check if format is recognized
        if annotation_format == "Unknown":
            messages.append("⚠️  Unknown annotation format")
            status = "FAIL"
        
        # Check if dataset has images
        if image_stats.total_images == 0:
            messages.append("❌ No images found in dataset")
            status = "FAIL"
        
        # Detect dataset type based on path and classes
        dataset_type = self._detect_dataset_type()
        
        # Apply dataset-specific validation rules
        if dataset_type == "vehicle_classification":
            status, messages = self._validate_vehicle_classification(
                classes, image_stats, status, messages
            )
        elif dataset_type == "damage_detection":
            status, messages = self._validate_damage_detection(
                classes, annotation_format, status, messages
            )
        elif dataset_type == "part_segmentation":
            status, messages = self._validate_part_segmentation(
                annotation_format, classes, status, messages
            )
        else:
            # Generic validation for unknown dataset types
            status, messages = self._validate_generic(
                classes, image_stats, status, messages
            )
        
        # Check image resolution (applies to all datasets)
        if image_stats.mean_width > 0 and image_stats.mean_height > 0:
            if image_stats.mean_width < 224 or image_stats.mean_height < 224:
                messages.append(f"⚠️  Low average resolution: {image_stats.mean_width:.0f}x{image_stats.mean_height:.0f}")
                if status == "PASS":
                    status = "WARNING"
        
        if not messages:
            messages.append("✅ All validation checks passed")
        
        return status, messages
    
    def _detect_dataset_type(self) -> str:
        """
        Detect the type of dataset based on path and structure
        
        Returns:
            Dataset type: "vehicle_classification", "damage_detection", "part_segmentation", or "unknown"
        """
        path_str = str(self.dataset_path).lower()
        
        # Check path for indicators
        if 'vehicle' in path_str and ('class' in path_str or 'type' in path_str):
            return "vehicle_classification"
        elif 'damage' in path_str or 'cardd' in path_str:
            return "damage_detection"
        elif 'part' in path_str or 'segment' in path_str:
            return "part_segmentation"
        
        return "unknown"
    
    def _validate_vehicle_classification(
        self,
        classes: Dict[str, int],
        image_stats: ImageStatistics,
        status: str,
        messages: List[str]
    ) -> Tuple[str, List[str]]:
        """
        Validate vehicle classification dataset
        
        Requirement 2.6: Validate that vehicle classification datasets contain 
        at least 500 images per class
        
        Args:
            classes: Class distribution
            image_stats: Image statistics
            status: Current validation status
            messages: Current validation messages
            
        Returns:
            Tuple of (updated_status, updated_messages)
        """
        logger.info("Applying vehicle classification validation rules")
        
        if not classes:
            messages.append("❌ No classes found in vehicle classification dataset")
            return "FAIL", messages
        
        # Check minimum images per class (Requirement 2.6)
        failed_classes = []
        for class_name, count in classes.items():
            if count < 500:
                failed_classes.append((class_name, count))
        
        if failed_classes:
            messages.append(f"❌ Vehicle classification validation FAILED:")
            messages.append(f"   Requirement: Minimum 500 images per class")
            messages.append(f"   Classes below threshold:")
            for class_name, count in failed_classes:
                messages.append(f"      - {class_name}: {count} images (need {500 - count} more)")
            status = "FAIL"
        else:
            messages.append(f"✅ Vehicle classification validation PASSED:")
            messages.append(f"   All {len(classes)} classes have ≥500 images")
        
        # Check for expected vehicle types (informational)
        expected_types = {'car', 'bus', 'truck', 'motorcycle', 'auto-rickshaw', 'van', 'auto_rickshaw', 'rickshaw'}
        found_types = set(c.lower().replace('-', '_').replace(' ', '_') for c in classes.keys())
        matching_types = expected_types.intersection(found_types)
        
        if matching_types:
            messages.append(f"ℹ️  Found {len(matching_types)} expected Indian vehicle types: {', '.join(sorted(matching_types))}")
        
        return status, messages
    
    def _validate_damage_detection(
        self,
        classes: Dict[str, int],
        annotation_format: str,
        status: str,
        messages: List[str]
    ) -> Tuple[str, List[str]]:
        """
        Validate damage detection dataset
        
        Requirement 2.7: Validate that damage detection datasets contain 
        at least 7 damage types
        
        Args:
            classes: Class distribution
            annotation_format: Detected annotation format
            status: Current validation status
            messages: Current validation messages
            
        Returns:
            Tuple of (updated_status, updated_messages)
        """
        logger.info("Applying damage detection validation rules")
        
        if not classes:
            messages.append("❌ No classes found in damage detection dataset")
            return "FAIL", messages
        
        # Check minimum number of damage types (Requirement 2.7)
        num_damage_types = len(classes)
        if num_damage_types < 7:
            messages.append(f"❌ Damage detection validation FAILED:")
            messages.append(f"   Requirement: Minimum 7 damage types")
            messages.append(f"   Found: {num_damage_types} damage types")
            messages.append(f"   Need: {7 - num_damage_types} more damage types")
            status = "FAIL"
        else:
            messages.append(f"✅ Damage detection validation PASSED:")
            messages.append(f"   Found {num_damage_types} damage types (≥7 required)")
        
        # Check for expected damage types (informational)
        expected_damages = {
            'dent', 'scratch', 'crack', 'shatter', 'deformation', 
            'paint_damage', 'glass_damage', 'paint', 'glass'
        }
        found_damages = set(c.lower().replace('-', '_').replace(' ', '_') for c in classes.keys())
        matching_damages = expected_damages.intersection(found_damages)
        
        if matching_damages:
            messages.append(f"ℹ️  Found {len(matching_damages)} expected damage types: {', '.join(sorted(matching_damages))}")
        
        # Check annotation format is suitable for detection
        if annotation_format not in ["YOLO", "COCO", "PascalVOC"]:
            messages.append(f"⚠️  Annotation format '{annotation_format}' may not be suitable for detection")
            if status == "PASS":
                status = "WARNING"
        
        return status, messages
    
    def _validate_part_segmentation(
        self,
        annotation_format: str,
        classes: Dict[str, int],
        status: str,
        messages: List[str]
    ) -> Tuple[str, List[str]]:
        """
        Validate part segmentation dataset
        
        Requirement 2.8: Validate that part segmentation datasets contain instance masks
        
        Args:
            annotation_format: Detected annotation format
            classes: Class distribution
            status: Current validation status
            messages: Current validation messages
            
        Returns:
            Tuple of (updated_status, updated_messages)
        """
        logger.info("Applying part segmentation validation rules")
        
        # Check for instance masks (Requirement 2.8)
        has_instance_masks = self._check_for_instance_masks(annotation_format)
        
        if not has_instance_masks:
            messages.append(f"❌ Part segmentation validation FAILED:")
            messages.append(f"   Requirement: Instance masks must be present")
            messages.append(f"   Current format: {annotation_format}")
            messages.append(f"   Instance masks: Not detected")
            messages.append(f"   Expected: COCO format with segmentation polygons or YOLO-seg format")
            status = "FAIL"
        else:
            messages.append(f"✅ Part segmentation validation PASSED:")
            messages.append(f"   Instance masks detected in {annotation_format} format")
        
        # Check for expected part types (informational)
        if classes:
            expected_parts = {
                'bumper', 'door', 'hood', 'fender', 'windshield', 'window',
                'trunk', 'roof', 'mirror', 'headlight', 'taillight', 'wheel',
                'front_bumper', 'rear_bumper', 'front_door', 'rear_door'
            }
            found_parts = set(c.lower().replace('-', '_').replace(' ', '_') for c in classes.keys())
            matching_parts = expected_parts.intersection(found_parts)
            
            if matching_parts:
                messages.append(f"ℹ️  Found {len(matching_parts)} expected vehicle parts: {', '.join(sorted(matching_parts))}")
            
            messages.append(f"ℹ️  Total part classes: {len(classes)}")
        
        return status, messages
    
    def _check_for_instance_masks(self, annotation_format: str) -> bool:
        """
        Check if dataset contains instance segmentation masks
        
        Args:
            annotation_format: Detected annotation format
            
        Returns:
            True if instance masks are present, False otherwise
        """
        # COCO format with segmentation
        if annotation_format == "COCO":
            coco_files = list(self.dataset_path.rglob('*.json'))
            for coco_file in coco_files:
                try:
                    with open(coco_file, 'r') as f:
                        data = json.load(f)
                    
                    if 'annotations' in data:
                        # Check if any annotation has segmentation data
                        for ann in data['annotations'][:10]:  # Check first 10
                            if 'segmentation' in ann and ann['segmentation']:
                                # Verify it's not empty
                                if isinstance(ann['segmentation'], list) and len(ann['segmentation']) > 0:
                                    return True
                except Exception as e:
                    logger.warning(f"Could not check COCO file for masks: {e}")
        
        # YOLO segmentation format (txt files with polygon coordinates)
        elif annotation_format == "YOLO":
            # Check for YOLO-seg format (more than 5 values per line)
            txt_files = list(self.dataset_path.rglob('*.txt'))
            # Filter to only label files
            txt_files = [f for f in txt_files if 'labels' in str(f.parent) or 'label' in str(f.parent)]
            
            for txt_file in txt_files[:20]:  # Check first 20 files
                try:
                    with open(txt_file, 'r') as f:
                        lines = f.readlines()
                    
                    for line in lines[:5]:  # Check first 5 lines per file
                        parts = line.strip().split()
                        # YOLO-seg format has class_id followed by polygon points (x1 y1 x2 y2 ...)
                        # Should have at least 7 values (class + 3 points minimum)
                        if len(parts) > 6:
                            return True
                except Exception as e:
                    logger.warning(f"Could not check YOLO file for masks: {e}")
        
        return False
    
    def _validate_generic(
        self,
        classes: Dict[str, int],
        image_stats: ImageStatistics,
        status: str,
        messages: List[str]
    ) -> Tuple[str, List[str]]:
        """
        Generic validation for unknown dataset types
        
        Args:
            classes: Class distribution
            image_stats: Image statistics
            status: Current validation status
            messages: Current validation messages
            
        Returns:
            Tuple of (updated_status, updated_messages)
        """
        logger.info("Applying generic validation rules")
        
        # Check minimum images per class
        if classes:
            min_samples = min(classes.values())
            if min_samples < 100:
                messages.append(f"⚠️  Minimum class has only {min_samples} samples (recommended: ≥100)")
                if status == "PASS":
                    status = "WARNING"
        
        # Check number of classes
        if classes:
            num_classes = len(classes)
            if num_classes < 2:
                messages.append(f"⚠️  Only {num_classes} class found (need at least 2)")
                status = "FAIL"
        
        return status, messages


def print_analysis_report(analysis: DatasetAnalysis):
    """Print formatted analysis report"""
    print("\n" + "=" * 80)
    print(f"📊 DATASET ANALYSIS REPORT: {analysis.dataset_name}")
    print("=" * 80)
    
    print(f"\n📁 Dataset Information:")
    print(f"   Path: {analysis.dataset_path}")
    print(f"   Analysis Date: {analysis.analysis_date}")
    print(f"   Annotation Format: {analysis.annotation_format}")
    
    print(f"\n📂 Directory Structure:")
    print(f"   Train Split: {'✅ Yes' if analysis.has_train_split else '❌ No'}")
    print(f"   Val Split: {'✅ Yes' if analysis.has_val_split else '❌ No'}")
    print(f"   Test Split: {'✅ Yes' if analysis.has_test_split else '❌ No'}")
    
    print(f"\n📸 Image Statistics:")
    print(f"   Total Images: {analysis.image_stats.total_images}")
    print(f"   Average Resolution: {analysis.image_stats.mean_width:.0f}x{analysis.image_stats.mean_height:.0f}")
    print(f"   Resolution Range: {analysis.image_stats.min_width}x{analysis.image_stats.min_height} to {analysis.image_stats.max_width}x{analysis.image_stats.max_height}")
    
    if analysis.image_stats.file_formats:
        print(f"   File Formats:")
        for fmt, count in analysis.image_stats.file_formats.items():
            print(f"      {fmt}: {count} images")
    
    print(f"\n🏷️  Class Distribution:")
    print(f"   Total Classes: {len(analysis.classes)}")
    print(f"   Total Annotations: {analysis.num_annotations}")
    
    if analysis.classes:
        # Sort by count
        sorted_classes = sorted(analysis.classes.items(), key=lambda x: x[1], reverse=True)
        print(f"\n   {'Class Name':<30} {'Count':>10} {'Percentage':>12}")
        print(f"   {'-' * 54}")
        
        for class_name, count in sorted_classes:
            percentage = (count / analysis.num_annotations * 100) if analysis.num_annotations > 0 else 0
            print(f"   {class_name:<30} {count:>10} {percentage:>11.2f}%")
    
    if analysis.duplicates:
        print(f"\n🔍 Duplicate Detection:")
        print(f"   Found {len(analysis.duplicates)} duplicate image pairs")
        if len(analysis.duplicates) <= 10:
            for dup1, dup2 in analysis.duplicates:
                print(f"      - {Path(dup1).name} ↔ {Path(dup2).name}")
        else:
            print(f"   (Showing first 10 of {len(analysis.duplicates)} pairs)")
            for dup1, dup2 in analysis.duplicates[:10]:
                print(f"      - {Path(dup1).name} ↔ {Path(dup2).name}")
    
    print(f"\n✅ Validation Status: {analysis.validation_status}")
    for message in analysis.validation_messages:
        print(f"   {message}")
    
    print("\n" + "=" * 80)


def save_analysis_report(analysis: DatasetAnalysis, output_path: Path):
    """Save analysis report to JSON file"""
    # Convert to dict
    report_dict = asdict(analysis)
    
    # Save to JSON
    with open(output_path, 'w') as f:
        json.dump(report_dict, f, indent=2)
    
    logger.info(f"Analysis report saved to: {output_path}")


def generate_detailed_validation_report(analysis: DatasetAnalysis, output_path: Path):
    """
    Generate detailed validation report for failed datasets
    
    Requirement 2.9: Generate detailed validation reports for failed datasets
    
    Args:
        analysis: Dataset analysis results
        output_path: Path to save the detailed report
    """
    if analysis.validation_status == "PASS":
        logger.info("Dataset passed validation, skipping detailed report")
        return
    
    logger.info(f"Generating detailed validation report for failed dataset: {analysis.dataset_name}")
    
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append(f"DETAILED VALIDATION REPORT: {analysis.dataset_name}")
    report_lines.append("=" * 80)
    report_lines.append("")
    report_lines.append(f"Validation Status: {analysis.validation_status}")
    report_lines.append(f"Analysis Date: {analysis.analysis_date}")
    report_lines.append(f"Dataset Path: {analysis.dataset_path}")
    report_lines.append("")
    
    # Summary section
    report_lines.append("VALIDATION SUMMARY")
    report_lines.append("-" * 80)
    for message in analysis.validation_messages:
        report_lines.append(message)
    report_lines.append("")
    
    # Dataset details section
    report_lines.append("DATASET DETAILS")
    report_lines.append("-" * 80)
    report_lines.append(f"Annotation Format: {analysis.annotation_format}")
    report_lines.append(f"Total Images: {analysis.num_images}")
    report_lines.append(f"Total Annotations: {analysis.num_annotations}")
    report_lines.append(f"Number of Classes: {len(analysis.classes)}")
    report_lines.append("")
    
    # Directory structure
    report_lines.append("DIRECTORY STRUCTURE")
    report_lines.append("-" * 80)
    report_lines.append(f"Train Split: {'Present' if analysis.has_train_split else 'Missing'}")
    report_lines.append(f"Validation Split: {'Present' if analysis.has_val_split else 'Missing'}")
    report_lines.append(f"Test Split: {'Present' if analysis.has_test_split else 'Missing'}")
    report_lines.append("")
    
    # Class distribution section
    if analysis.classes:
        report_lines.append("CLASS DISTRIBUTION")
        report_lines.append("-" * 80)
        report_lines.append(f"{'Class Name':<40} {'Count':>15} {'Percentage':>15}")
        report_lines.append("-" * 80)
        
        sorted_classes = sorted(analysis.classes.items(), key=lambda x: x[1], reverse=True)
        for class_name, count in sorted_classes:
            percentage = (count / analysis.num_annotations * 100) if analysis.num_annotations > 0 else 0
            report_lines.append(f"{class_name:<40} {count:>15} {percentage:>14.2f}%")
        report_lines.append("")
    
    # Image statistics section
    report_lines.append("IMAGE STATISTICS")
    report_lines.append("-" * 80)
    report_lines.append(f"Total Images: {analysis.image_stats.total_images}")
    report_lines.append(f"Average Resolution: {analysis.image_stats.mean_width:.0f}x{analysis.image_stats.mean_height:.0f}")
    report_lines.append(f"Min Resolution: {analysis.image_stats.min_width}x{analysis.image_stats.min_height}")
    report_lines.append(f"Max Resolution: {analysis.image_stats.max_width}x{analysis.image_stats.max_height}")
    
    if analysis.image_stats.file_formats:
        report_lines.append("")
        report_lines.append("File Formats:")
        for fmt, count in analysis.image_stats.file_formats.items():
            report_lines.append(f"  {fmt}: {count} images")
    report_lines.append("")
    
    # Duplicates section
    if analysis.duplicates:
        report_lines.append("DUPLICATE IMAGES")
        report_lines.append("-" * 80)
        report_lines.append(f"Found {len(analysis.duplicates)} duplicate image pairs:")
        report_lines.append("")
        
        for i, (dup1, dup2) in enumerate(analysis.duplicates[:50], 1):  # Limit to first 50
            report_lines.append(f"{i}. {Path(dup1).name} ↔ {Path(dup2).name}")
        
        if len(analysis.duplicates) > 50:
            report_lines.append(f"... and {len(analysis.duplicates) - 50} more duplicate pairs")
        report_lines.append("")
    
    # Recommendations section
    report_lines.append("RECOMMENDATIONS")
    report_lines.append("-" * 80)
    
    if analysis.validation_status == "FAIL":
        report_lines.append("⚠️  This dataset FAILED validation and cannot be used for training without fixes.")
        report_lines.append("")
        report_lines.append("Required Actions:")
        
        # Specific recommendations based on validation messages
        for message in analysis.validation_messages:
            if "500 images per class" in message:
                report_lines.append("  1. Acquire more images for classes below the 500 image threshold")
                report_lines.append("     - Consider data augmentation to increase sample count")
                report_lines.append("     - Search for additional datasets to merge")
            elif "7 damage types" in message:
                report_lines.append("  1. Acquire datasets with more damage types")
                report_lines.append("     - Current requirement: minimum 7 damage types")
                report_lines.append("     - Consider merging multiple damage detection datasets")
            elif "Instance masks" in message:
                report_lines.append("  1. Convert dataset to include instance segmentation masks")
                report_lines.append("     - Use COCO format with segmentation polygons")
                report_lines.append("     - Or use YOLO-seg format with polygon coordinates")
            elif "Unknown annotation format" in message:
                report_lines.append("  1. Convert dataset to a supported format (YOLO, COCO, or Pascal VOC)")
                report_lines.append("     - Review dataset documentation for annotation structure")
    
    elif analysis.validation_status == "WARNING":
        report_lines.append("⚠️  This dataset passed validation with warnings.")
        report_lines.append("     Consider addressing the warnings before training.")
    
    report_lines.append("")
    report_lines.append("=" * 80)
    
    # Write report to file
    with open(output_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Detailed validation report saved to: {output_path}")


def main():
    """Main function for dataset analysis"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze dataset structure and statistics")
    parser.add_argument(
        'dataset_path',
        type=str,
        help='Path to dataset directory'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for JSON report (optional)'
    )
    parser.add_argument(
        '--detailed-report',
        action='store_true',
        help='Generate detailed validation report for failed datasets'
    )
    
    args = parser.parse_args()
    
    dataset_path = Path(args.dataset_path)
    
    if not dataset_path.exists():
        logger.error(f"Dataset path does not exist: {dataset_path}")
        sys.exit(1)
    
    # Analyze dataset
    analyzer = DatasetAnalyzer(dataset_path)
    analysis = analyzer.analyze()
    
    # Print report
    print_analysis_report(analysis)
    
    # Save JSON report
    if args.output:
        output_path = Path(args.output)
        save_analysis_report(analysis, output_path)
    else:
        # Save to default location
        output_path = dataset_path / 'analysis_report.json'
        save_analysis_report(analysis, output_path)
    
    # Generate detailed validation report for failed datasets
    if args.detailed_report or analysis.validation_status in ["FAIL", "WARNING"]:
        detailed_report_path = dataset_path / 'validation_report.txt'
        generate_detailed_validation_report(analysis, detailed_report_path)
        print(f"\n📄 Detailed validation report saved to: {detailed_report_path}")
    
    # Exit with appropriate code
    if analysis.validation_status == "FAIL":
        sys.exit(1)
    elif analysis.validation_status == "WARNING":
        sys.exit(2)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()
