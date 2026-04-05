#!/usr/bin/env python3
"""
Organize TAU Vehicle Dataset from D:\vehicle to project directory
Filters to relevant vehicle classes and creates train/val split
"""

import os
import shutil
from pathlib import Path
from collections import defaultdict

def organize_dataset():
    print("="*60)
    print("📋 Organizing TAU Vehicle Dataset")
    print("="*60)
    
    # Paths
    source_dir = Path("D:/vehicle")
    prepared_dir = Path("backend/datasets/prepared/tau_vehicle_classification")
    
    # Check if source exists
    if not source_dir.exists():
        print(f"❌ Source directory not found: {source_dir}")
        print("   Please ensure the dataset is downloaded to D:/vehicle")
        return
    
    print(f"\n📂 Source: {source_dir}")
    print(f"📂 Destination: {prepared_dir}")
    
    # Create destination directories
    prepared_dir.mkdir(parents=True, exist_ok=True)
    
    # Relevant vehicle classes for car insurance
    relevant_classes = ["Car", "Bus", "Truck", "Van", "Taxi", "Motorcycle", "Bicycle"]
    
    print(f"\n🎯 Filtering to relevant classes:")
    print(f"   {', '.join(relevant_classes)}")
    
    # Find train directory - it's nested as train/train/
    train_source = source_dir / "train" / "train"
    
    if not train_source.exists():
        # Try just train/
        train_source = source_dir / "train"
    
    if not train_source.exists():
        # Maybe the classes are directly in D:/vehicle
        train_source = source_dir
    
    print(f"\n📂 Looking for class folders in: {train_source}")
    
    # List what's actually in the train directory
    if train_source.exists():
        items = list(train_source.iterdir())
        print(f"   Found {len(items)} items in train directory")
        for item in sorted(items)[:10]:
            if item.is_dir():
                img_count = len(list(item.glob("*.jpg"))) + len(list(item.glob("*.jpeg"))) + len(list(item.glob("*.png")))
                print(f"      📁 {item.name}/ ({img_count} images)")
        if len(items) > 10:
            print(f"      ... and {len(items) - 10} more folders")
    
    # Count images per class
    class_counts = {}
    class_folders = {}
    
    for class_name in relevant_classes:
        class_folder = train_source / class_name
        if class_folder.exists() and class_folder.is_dir():
            image_files = list(class_folder.glob("*.jpg")) + list(class_folder.glob("*.jpeg")) + list(class_folder.glob("*.png"))
            class_counts[class_name] = len(image_files)
            class_folders[class_name] = class_folder
            print(f"   ✅ Found {class_name}: {len(image_files)} images")
        else:
            print(f"   ⚠️  {class_name} folder not found")
    
    if not class_counts:
        print(f"\n❌ No class folders found!")
        print(f"   Please check the dataset structure in {train_source}")
        print(f"\n   Expected structure:")
        print(f"   D:/vehicle/train/Car/")
        print(f"   D:/vehicle/train/Bus/")
        print(f"   ... etc")
        return
    
    print(f"\n📊 Total images found: {sum(class_counts.values())}")
    
    # Create train/val split (80/20)
    train_dir = prepared_dir / "train"
    val_dir = prepared_dir / "val"
    
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    total_copied = 0
    train_count = 0
    val_count = 0
    
    print(f"\n📋 Organizing images with 80/20 train/val split...")
    
    for class_name, class_folder in class_folders.items():
        # Create class folders in train and val
        train_class_dir = train_dir / class_name
        val_class_dir = val_dir / class_name
        train_class_dir.mkdir(exist_ok=True)
        val_class_dir.mkdir(exist_ok=True)
        
        # Get all images
        images = list(class_folder.glob("*.jpg")) + list(class_folder.glob("*.jpeg")) + list(class_folder.glob("*.png"))
        
        # Sort for reproducibility
        images.sort()
        
        # Split 80/20
        split_idx = int(len(images) * 0.8)
        train_images = images[:split_idx]
        val_images = images[split_idx:]
        
        # Copy images
        for img in train_images:
            dest = train_class_dir / img.name
            if not dest.exists():
                shutil.copy2(img, dest)
            train_count += 1
        
        for img in val_images:
            dest = val_class_dir / img.name
            if not dest.exists():
                shutil.copy2(img, dest)
            val_count += 1
        
        total_copied += len(images)
        print(f"   ✅ {class_name}: {len(train_images)} train, {len(val_images)} val")
    
    print(f"\n✅ Dataset organized successfully!")
    print(f"   Train: {train_count} images")
    print(f"   Val: {val_count} images")
    print(f"   Total: {total_copied} images")
    
    # Verify the organization
    print(f"\n🔍 Verifying organization...")
    train_total = sum(len(list((train_dir / cls).glob("*.*"))) for cls in relevant_classes if (train_dir / cls).exists())
    val_total = sum(len(list((val_dir / cls).glob("*.*"))) for cls in relevant_classes if (val_dir / cls).exists())
    
    print(f"   Train directory: {train_total} images")
    print(f"   Val directory: {val_total} images")
    
    print("\n" + "="*60)
    print("✅ Dataset ready for training!")
    print("="*60)
    print(f"\nLocation: {prepared_dir}")
    print(f"Format: Classification (folder structure)")
    print(f"Classes: {len(relevant_classes)} ({', '.join(relevant_classes)})")
    print(f"\nNext step: python backend/scripts/train_yolo_vehicle.py")

if __name__ == "__main__":
    organize_dataset()
