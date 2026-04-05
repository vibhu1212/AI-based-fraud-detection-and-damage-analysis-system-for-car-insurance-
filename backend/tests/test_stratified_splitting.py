#!/usr/bin/env python3
"""
Unit tests for stratified dataset splitting functionality.

Tests verify:
1. Stratification maintains class distribution across splits
2. No image appears in multiple splits
3. Split ratios are correct (70/20/10)
4. Edge cases are handled (imbalanced datasets, missing labels)
"""

import unittest
import tempfile
import shutil
from pathlib import Path
from collections import defaultdict
import sys

# Add parent directory to path to import prepare_datasets
sys.path.insert(0, str(Path(__file__).parent.parent / 'scripts'))

from prepare_datasets import (
    create_unified_split,
    extract_primary_class_from_label,
    generate_split_statistics
)


class TestStratifiedSplitting(unittest.TestCase):
    """Test suite for stratified dataset splitting"""
    
    def setUp(self):
        """Create temporary directory and test data"""
        self.test_dir = tempfile.mkdtemp()
        self.test_path = Path(self.test_dir)
        
        # Create test images and labels directory
        self.images_dir = self.test_path / 'images'
        self.labels_dir = self.test_path / 'labels'
        self.images_dir.mkdir()
        self.labels_dir.mkdir()
    
    def tearDown(self):
        """Clean up temporary directory"""
        shutil.rmtree(self.test_dir)
    
    def create_test_files(self, class_distribution):
        """
        Create test image and label files with specified class distribution.
        
        Args:
            class_distribution: Dict mapping class_id to number of samples
            
        Returns:
            List of file dictionaries
        """
        files = []
        file_idx = 0
        
        for class_id, count in class_distribution.items():
            for i in range(count):
                # Create dummy image file
                img_path = self.images_dir / f'img_{file_idx:04d}.jpg'
                img_path.touch()
                
                # Create label file with class ID
                label_path = self.labels_dir / f'img_{file_idx:04d}.txt'
                with open(label_path, 'w') as f:
                    # YOLO format: class_id x_center y_center width height
                    f.write(f'{class_id} 0.5 0.5 0.3 0.3\n')
                
                files.append({
                    'image': img_path,
                    'label': label_path,
                    'stem': f'img_{file_idx:04d}'
                })
                
                file_idx += 1
        
        return files
    
    def test_stratified_split_maintains_distribution(self):
        """Test that stratified split maintains class distribution across splits"""
        # Create balanced dataset: 100 samples per class, 3 classes
        class_distribution = {0: 100, 1: 100, 2: 100}
        files = self.create_test_files(class_distribution)
        
        # Perform stratified split
        splits = create_unified_split(files, 0.70, 0.20, 0.10, seed=42)
        
        # Verify split sizes
        total = len(files)
        self.assertEqual(len(splits['train']) + len(splits['val']) + len(splits['test']), total)
        
        # Check approximate ratios (allow 5% tolerance)
        self.assertAlmostEqual(len(splits['train']) / total, 0.70, delta=0.05)
        self.assertAlmostEqual(len(splits['val']) / total, 0.20, delta=0.05)
        self.assertAlmostEqual(len(splits['test']) / total, 0.10, delta=0.05)
        
        # Verify class distribution is maintained in each split
        for split_name, split_files in splits.items():
            split_class_counts = defaultdict(int)
            for file_info in split_files:
                class_id = extract_primary_class_from_label(file_info['label'])
                if class_id is not None:
                    split_class_counts[class_id] += 1
            
            # Each class should be present in each split
            self.assertEqual(len(split_class_counts), 3, 
                           f"All classes should be present in {split_name} split")
            
            # Class proportions should be similar (within 10% tolerance)
            total_in_split = sum(split_class_counts.values())
            for class_id in [0, 1, 2]:
                proportion = split_class_counts[class_id] / total_in_split
                expected_proportion = 1.0 / 3  # Equal distribution
                self.assertAlmostEqual(proportion, expected_proportion, delta=0.10,
                                     msg=f"Class {class_id} proportion in {split_name} should be ~{expected_proportion}")
    
    def test_no_duplicate_images_across_splits(self):
        """Test that no image appears in multiple splits"""
        class_distribution = {0: 50, 1: 50, 2: 50}
        files = self.create_test_files(class_distribution)
        
        splits = create_unified_split(files, 0.70, 0.20, 0.10, seed=42)
        
        # Collect all stems from all splits
        train_stems = set(f['stem'] for f in splits['train'])
        val_stems = set(f['stem'] for f in splits['val'])
        test_stems = set(f['stem'] for f in splits['test'])
        
        # Check for overlaps
        train_val_overlap = train_stems.intersection(val_stems)
        train_test_overlap = train_stems.intersection(test_stems)
        val_test_overlap = val_stems.intersection(test_stems)
        
        self.assertEqual(len(train_val_overlap), 0, "Train and val should not overlap")
        self.assertEqual(len(train_test_overlap), 0, "Train and test should not overlap")
        self.assertEqual(len(val_test_overlap), 0, "Val and test should not overlap")
        
        # Verify all files are accounted for
        all_stems = train_stems.union(val_stems).union(test_stems)
        self.assertEqual(len(all_stems), len(files), "All files should be in exactly one split")
    
    def test_imbalanced_dataset_handling(self):
        """Test stratified split with imbalanced dataset"""
        # Create imbalanced dataset: minority class has only 10 samples
        class_distribution = {0: 200, 1: 100, 2: 10}
        files = self.create_test_files(class_distribution)
        
        # Should handle gracefully (may fall back to random split for minority class)
        splits = create_unified_split(files, 0.70, 0.20, 0.10, seed=42)
        
        # Verify all files are distributed
        total = len(files)
        self.assertEqual(len(splits['train']) + len(splits['val']) + len(splits['test']), total)
        
        # Minority class should still appear in splits (at least in train)
        train_class_counts = defaultdict(int)
        for file_info in splits['train']:
            class_id = extract_primary_class_from_label(file_info['label'])
            if class_id is not None:
                train_class_counts[class_id] += 1
        
        # All classes should be in training set
        self.assertIn(0, train_class_counts)
        self.assertIn(1, train_class_counts)
        self.assertIn(2, train_class_counts)
    
    def test_files_without_labels(self):
        """Test handling of files without label files"""
        # Create files with labels
        class_distribution = {0: 50, 1: 50}
        files_with_labels = self.create_test_files(class_distribution)
        
        # Create files without labels
        files_without_labels = []
        for i in range(20):
            img_path = self.images_dir / f'unlabeled_{i:04d}.jpg'
            img_path.touch()
            files_without_labels.append({
                'image': img_path,
                'label': None,
                'stem': f'unlabeled_{i:04d}'
            })
        
        all_files = files_with_labels + files_without_labels
        
        # Perform split
        splits = create_unified_split(all_files, 0.70, 0.20, 0.10, seed=42)
        
        # Verify all files are distributed
        total = len(all_files)
        self.assertEqual(len(splits['train']) + len(splits['val']) + len(splits['test']), total)
        
        # Unlabeled files should be distributed across splits
        unlabeled_in_train = sum(1 for f in splits['train'] if f['label'] is None)
        unlabeled_in_val = sum(1 for f in splits['val'] if f['label'] is None)
        unlabeled_in_test = sum(1 for f in splits['test'] if f['label'] is None)
        
        self.assertEqual(unlabeled_in_train + unlabeled_in_val + unlabeled_in_test, 20,
                        "All unlabeled files should be distributed")
    
    def test_reproducibility_with_seed(self):
        """Test that same seed produces same splits"""
        class_distribution = {0: 50, 1: 50, 2: 50}
        files = self.create_test_files(class_distribution)
        
        # Create two splits with same seed
        splits1 = create_unified_split(files, 0.70, 0.20, 0.10, seed=42)
        splits2 = create_unified_split(files, 0.70, 0.20, 0.10, seed=42)
        
        # Verify splits are identical
        for split_name in ['train', 'val', 'test']:
            stems1 = set(f['stem'] for f in splits1[split_name])
            stems2 = set(f['stem'] for f in splits2[split_name])
            self.assertEqual(stems1, stems2, 
                           f"{split_name} split should be identical with same seed")
    
    def test_extract_primary_class_from_label(self):
        """Test extraction of primary class from label file"""
        # Create label with single class
        label_path = self.labels_dir / 'test_single.txt'
        with open(label_path, 'w') as f:
            f.write('2 0.5 0.5 0.3 0.3\n')
        
        class_id = extract_primary_class_from_label(label_path)
        self.assertEqual(class_id, 2)
        
        # Create label with multiple classes (should return first)
        label_path_multi = self.labels_dir / 'test_multi.txt'
        with open(label_path_multi, 'w') as f:
            f.write('1 0.3 0.3 0.2 0.2\n')
            f.write('3 0.7 0.7 0.2 0.2\n')
        
        class_id_multi = extract_primary_class_from_label(label_path_multi)
        self.assertEqual(class_id_multi, 1, "Should return first class for multi-class labels")
        
        # Test non-existent label
        class_id_none = extract_primary_class_from_label(Path('nonexistent.txt'))
        self.assertIsNone(class_id_none)
    
    def test_split_statistics_generation(self):
        """Test generation of split statistics"""
        class_distribution = {0: 100, 1: 80, 2: 60}
        files = self.create_test_files(class_distribution)
        
        splits = create_unified_split(files, 0.70, 0.20, 0.10, seed=42)
        
        # Generate statistics
        unified_classes = ['class_0', 'class_1', 'class_2']
        stats = generate_split_statistics(splits, unified_classes, 'test_dataset', self.test_path)
        
        # Verify statistics structure
        self.assertIn('train', stats)
        self.assertIn('val', stats)
        self.assertIn('test', stats)
        
        # Verify each split has required fields
        for split_name in ['train', 'val', 'test']:
            split_stats = stats[split_name]
            self.assertIn('total_files', split_stats)
            self.assertIn('files_with_labels', split_stats)
            self.assertIn('total_annotations', split_stats)
            self.assertIn('class_distribution', split_stats)
            self.assertIn('num_classes', split_stats)
            
            # Verify counts
            self.assertGreater(split_stats['total_files'], 0)
            self.assertEqual(split_stats['num_classes'], 3)
        
        # Verify statistics file was created
        stats_file = self.test_path / 'test_dataset_split_statistics.json'
        self.assertTrue(stats_file.exists(), "Statistics JSON file should be created")


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling"""
    
    def setUp(self):
        """Create temporary directory"""
        self.test_dir = tempfile.mkdtemp()
        self.test_path = Path(self.test_dir)
    
    def tearDown(self):
        """Clean up temporary directory"""
        shutil.rmtree(self.test_dir)
    
    def test_empty_dataset(self):
        """Test handling of empty dataset"""
        files = []
        splits = create_unified_split(files, 0.70, 0.20, 0.10, seed=42)
        
        self.assertEqual(len(splits['train']), 0)
        self.assertEqual(len(splits['val']), 0)
        self.assertEqual(len(splits['test']), 0)
    
    def test_very_small_dataset(self):
        """Test handling of very small dataset (< 10 samples)"""
        # Create minimal test data
        images_dir = self.test_path / 'images'
        labels_dir = self.test_path / 'labels'
        images_dir.mkdir()
        labels_dir.mkdir()
        
        files = []
        for i in range(5):
            img_path = images_dir / f'img_{i}.jpg'
            img_path.touch()
            label_path = labels_dir / f'img_{i}.txt'
            with open(label_path, 'w') as f:
                f.write(f'{i % 2} 0.5 0.5 0.3 0.3\n')
            
            files.append({
                'image': img_path,
                'label': label_path,
                'stem': f'img_{i}'
            })
        
        # Should handle gracefully
        splits = create_unified_split(files, 0.70, 0.20, 0.10, seed=42)
        
        # All files should be distributed
        total = len(splits['train']) + len(splits['val']) + len(splits['test'])
        self.assertEqual(total, 5)


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)
