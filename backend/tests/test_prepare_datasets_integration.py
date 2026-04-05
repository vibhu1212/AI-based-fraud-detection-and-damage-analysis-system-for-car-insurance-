#!/usr/bin/env python3
"""
Integration test for prepare_datasets.py script.

Tests the complete workflow:
1. Create mock dataset with YOLO format
2. Run dataset preparation
3. Verify stratified splits are created
4. Verify statistics reports are generated
5. Verify data.yaml files are created
"""

import unittest
import tempfile
import shutil
from pathlib import Path
import yaml
import json
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'scripts'))

from prepare_datasets import (
    setup_output_directories,
    collect_files_from_split,
    create_unified_split,
    generate_split_statistics,
    copy_files_to_output,
    create_data_yaml
)


class TestPrepareDatasetIntegration(unittest.TestCase):
    """Integration test for dataset preparation workflow"""
    
    def setUp(self):
        """Create temporary directories and mock dataset"""
        self.test_dir = tempfile.mkdtemp()
        self.test_path = Path(self.test_dir)
        
        # Create mock raw dataset structure
        self.raw_dir = self.test_path / 'raw' / 'test_dataset' / 'train'
        self.raw_images = self.raw_dir / 'images'
        self.raw_labels = self.raw_dir / 'labels'
        self.raw_images.mkdir(parents=True)
        self.raw_labels.mkdir(parents=True)
        
        # Create output directory
        self.output_dir = self.test_path / 'prepared'
        self.output_dir.mkdir()
        
        # Create mock dataset with 3 classes, 30 images each
        self.create_mock_dataset(num_classes=3, samples_per_class=30)
    
    def tearDown(self):
        """Clean up temporary directory"""
        shutil.rmtree(self.test_dir)
    
    def create_mock_dataset(self, num_classes, samples_per_class):
        """Create a mock YOLO dataset"""
        file_idx = 0
        for class_id in range(num_classes):
            for i in range(samples_per_class):
                # Create image file
                img_path = self.raw_images / f'img_{file_idx:04d}.jpg'
                img_path.touch()
                
                # Create label file
                label_path = self.raw_labels / f'img_{file_idx:04d}.txt'
                with open(label_path, 'w') as f:
                    # YOLO format: class_id x_center y_center width height
                    f.write(f'{class_id} 0.5 0.5 0.3 0.3\n')
                
                file_idx += 1
    
    def test_complete_workflow(self):
        """Test complete dataset preparation workflow"""
        # Step 1: Collect files from raw dataset
        files = collect_files_from_split(self.raw_dir)
        self.assertEqual(len(files), 90, "Should collect 90 files (3 classes × 30 samples)")
        
        # Step 2: Create stratified splits
        splits = create_unified_split(files, 0.70, 0.20, 0.10, seed=42)
        
        # Verify split sizes
        total = len(files)
        self.assertAlmostEqual(len(splits['train']) / total, 0.70, delta=0.05)
        self.assertAlmostEqual(len(splits['val']) / total, 0.20, delta=0.05)
        self.assertAlmostEqual(len(splits['test']) / total, 0.10, delta=0.05)
        
        # Step 3: Generate statistics
        unified_classes = ['class_0', 'class_1', 'class_2']
        stats = generate_split_statistics(
            splits, 
            unified_classes, 
            'test_dataset', 
            self.output_dir
        )
        
        # Verify statistics structure
        self.assertIn('train', stats)
        self.assertIn('val', stats)
        self.assertIn('test', stats)
        
        # Verify all classes are present in each split
        for split_name in ['train', 'val', 'test']:
            self.assertEqual(stats[split_name]['num_classes'], 3,
                           f"All 3 classes should be in {split_name} split")
        
        # Step 4: Copy files to output
        output_base = self.output_dir / 'test_dataset'
        for split_name in ['train', 'val', 'test']:
            (output_base / split_name / 'images').mkdir(parents=True, exist_ok=True)
            (output_base / split_name / 'labels').mkdir(parents=True, exist_ok=True)
        
        for split_name, split_files in splits.items():
            copied = copy_files_to_output(
                split_files, 
                output_base, 
                'test_dataset', 
                split_name
            )
            self.assertGreater(copied, 0, f"Should copy files to {split_name}")
        
        # Step 5: Create data.yaml
        create_data_yaml(output_base, unified_classes, 'test_dataset')
        
        # Verify data.yaml exists and is valid
        yaml_path = output_base / 'data.yaml'
        self.assertTrue(yaml_path.exists(), "data.yaml should be created")
        
        with open(yaml_path, 'r') as f:
            yaml_content = yaml.safe_load(f)
        
        self.assertEqual(yaml_content['nc'], 3, "Should have 3 classes")
        self.assertEqual(yaml_content['names'], unified_classes)
        self.assertIn('train', yaml_content)
        self.assertIn('val', yaml_content)
        self.assertIn('test', yaml_content)
        
        # Verify statistics JSON exists
        stats_path = self.output_dir / 'test_dataset_split_statistics.json'
        self.assertTrue(stats_path.exists(), "Statistics JSON should be created")
        
        with open(stats_path, 'r') as f:
            stats_json = json.load(f)
        
        self.assertIn('train', stats_json)
        self.assertIn('val', stats_json)
        self.assertIn('test', stats_json)
    
    def test_class_distribution_balance(self):
        """Test that class distribution is balanced across splits"""
        files = collect_files_from_split(self.raw_dir)
        splits = create_unified_split(files, 0.70, 0.20, 0.10, seed=42)
        
        # Count class distribution in each split
        for split_name, split_files in splits.items():
            class_counts = {0: 0, 1: 0, 2: 0}
            
            for file_info in split_files:
                if file_info['label'] and file_info['label'].exists():
                    with open(file_info['label'], 'r') as f:
                        first_line = f.readline().strip()
                        if first_line:
                            class_id = int(first_line.split()[0])
                            class_counts[class_id] += 1
            
            # Verify all classes are present
            for class_id in [0, 1, 2]:
                self.assertGreater(class_counts[class_id], 0,
                                 f"Class {class_id} should be present in {split_name}")
            
            # Verify distribution is roughly balanced (within 20% tolerance)
            total_in_split = sum(class_counts.values())
            for class_id in [0, 1, 2]:
                proportion = class_counts[class_id] / total_in_split
                expected = 1.0 / 3
                self.assertAlmostEqual(proportion, expected, delta=0.20,
                                     msg=f"Class {class_id} proportion in {split_name} should be ~{expected}")


if __name__ == '__main__':
    unittest.main(verbosity=2)
