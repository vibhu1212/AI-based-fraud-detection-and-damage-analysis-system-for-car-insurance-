#!/usr/bin/env python3
"""
Download TAU Vehicle Type Recognition Competition Dataset from Kaggle
Dataset: https://www.kaggle.com/c/vehicle/data
28,045 training images across 17 vehicle classes
Classification dataset with folder structure (train/Car/, train/Bus/, etc.)
"""

import os
import subprocess
import zipfile
from pathlib import Path
import shutil

def download_dataset():
    print("="*60)
    print("📥 Downloading TAU Vehicle Classification Dataset")
    print("="*60)
    
    # Check if kaggle is installed
    try:
        import kaggle
    except ImportError:
        print("❌ Kaggle API not installed")
        print("   Install with: pip install kaggle")
        print("   Then configure: https://www.kaggle.com/docs/api")
        return
    
    competition_name = "vehicle"
    download_dir = Path("backend/datasets/raw/tau_vehicle")
    prepared_dir = Path("backend/datasets/prepared/tau_vehicle_classification")
    
    # Create directories
    download_dir.mkdir(parents=True, exist_ok=True)
    prepared_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📦 Competition: {competition_name}")
    print(f"   28,045 training images")
    print(f"   17 classes: Ambulance, Boat, Cart, Limousine, Snowmobile, Truck,")
    print(f"               Barge, Bus, Caterpillar, Motorcycle, Tank, Van,")
    print(f"               Bicycle, Car, Helicopter, Segway, Taxi")
    print(f"\n📂 Downloading to: {download_dir}")
    
    try:
        # Download competition data
        print("\n⏳ Downloading... (this may take several minutes, ~7.5 GB)")
        subprocess.run(["kaggle", "competitions", "download", "-c", competition_name, "-p", str(download_dir)], check=True)
        
        # Unzip train.zip
        train_zip = download_dir / "train.zip"
        if train_zip.exists():
            print(f"\n📦 Extracting train.zip...")
            with zipfile.ZipFile(train_zip, 'r') as zip_ref:
                zip_ref.extractall(download_dir / "train")
            print(f"   ✅ Extracted training data")
        
        print("\n✅ Dataset downloaded successfully!")
        
        # Organize dataset for YOLO classification
        print(f"\n📋 Organizing dataset to: {prepared_dir}")
        
        train_source = download_dir / "train"
        
        if train_source.exists():
            # Count images per class
            class_counts = {}
            for class_folder in train_source.iterdir():
                if class_folder.is_dir():
                    image_count = len(list(class_folder.glob("*.jpg"))) + len(list(class_folder.glob("*.jpeg"))) + len(list(class_folder.glob("*.png")))
                    class_counts[class_folder.name] = image_count
            
            print(f"\n📊 Dataset statistics:")
            print(f"   Total classes: {len(class_counts)}")
            print(f"   Total images: {sum(class_counts.values())}")
            print(f"\n   Class distribution:")
            for class_name, count in sorted(class_counts.items()):
                print(f"      {class_name}: {count} images")
            
            # Filter relevant vehicle classes for car insurance
            # Keep: Car, Bus, Truck, Van, Taxi, Motorcycle, Bicycle
            # Remove: Ambulance, Boat, Barge, Cart, Limousine, Snowmobile, Caterpillar, Tank, Helicopter, Segway
            relevant_classes = ["Car", "Bus", "Truck", "Van", "Taxi", "Motorcycle", "Bicycle"]
            
            print(f"\n🎯 Filtering to relevant classes for car insurance:")
            print(f"   {', '.join(relevant_classes)}")
            
            # Create train/val split (80/20)
            train_dir = prepared_dir / "train"
            val_dir = prepared_dir / "val"
            
            train_dir.mkdir(parents=True, exist_ok=True)
            val_dir.mkdir(parents=True, exist_ok=True)
            
            total_copied = 0
            train_count = 0
            val_count = 0
            
            for class_name in relevant_classes:
                class_folder = train_source / class_name
                if not class_folder.exists():
                    print(f"   ⚠️  Class folder not found: {class_name}")
                    continue
                
                # Create class folders in train and val
                train_class_dir = train_dir / class_name
                val_class_dir = val_dir / class_name
                train_class_dir.mkdir(exist_ok=True)
                val_class_dir.mkdir(exist_ok=True)
                
                # Get all images
                images = list(class_folder.glob("*.jpg")) + list(class_folder.glob("*.jpeg")) + list(class_folder.glob("*.png"))
                
                # Split 80/20
                split_idx = int(len(images) * 0.8)
                train_images = images[:split_idx]
                val_images = images[split_idx:]
                
                # Copy images
                for img in train_images:
                    shutil.copy2(img, train_class_dir / img.name)
                    train_count += 1
                
                for img in val_images:
                    shutil.copy2(img, val_class_dir / img.name)
                    val_count += 1
                
                total_copied += len(images)
                print(f"   ✅ {class_name}: {len(train_images)} train, {len(val_images)} val")
            
            print(f"\n✅ Dataset organized successfully!")
            print(f"   Train: {train_count} images")
            print(f"   Val: {val_count} images")
            print(f"   Total: {total_copied} images")
        
        print("\n" + "="*60)
        print("✅ Dataset ready for training!")
        print("="*60)
        print(f"\nLocation: {prepared_dir}")
        print(f"Format: Classification (folder structure)")
        print(f"Classes: {len(relevant_classes)} ({', '.join(relevant_classes)})")
        print(f"\n📝 This is a CLASSIFICATION dataset - perfect for YOLO11n-cls!")
        print(f"\nNext step: python backend/scripts/train_yolo_vehicle.py")
        
    except Exception as e:
        print(f"\n❌ Error downloading dataset: {e}")
        print("\nManual download instructions:")
        print(f"1. Go to: https://www.kaggle.com/c/{competition_name}/data")
        print(f"2. Accept competition rules")
        print(f"3. Download train.zip")
        print(f"4. Extract to: {download_dir}/train")

if __name__ == "__main__":
    download_dataset()
