#!/usr/bin/env python3
"""
Damage Detection Model Training Script
Trains YOLO11m on merged damage detection dataset with 42 damage classes
"""

import os
from pathlib import Path
from ultralytics import YOLO
import torch

# Configuration
DATA_YAML = "backend/datasets/prepared/damage_detection/data.yaml"
MODEL_SIZE = "yolo11m.pt"  # Medium model
EPOCHS = 100
BATCH_SIZE = 1  # Minimum batch size for 4GB GPU
IMG_SIZE = 640
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
PROJECT = "backend/runs/damage_detection"
NAME = "yolo11m_damage_v1"

# Resume from checkpoint if available
RESUME_CHECKPOINT = "backend/runs/damage_detection/yolo11m_damage_v16/weights/last.pt"

# Training hyperparameters
OPTIMIZER = "AdamW"
LR0 = 0.001
PATIENCE = 20
SAVE_PERIOD = 5  # Save every 5 epochs for safety
WORKERS = 0  # Set to 0 to avoid multiprocessing paging file issues

def main():
    print("="*60)
    print("🔧 Damage Detection Model Training")
    print("="*60)
    
    # Check GPU
    if torch.cuda.is_available():
        print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("⚠️  No GPU available, using CPU (will be VERY slow)")
    
    # Load model
    print(f"\n📦 Loading {MODEL_SIZE}...")
    model = YOLO(MODEL_SIZE)
    
    # Check data.yaml
    data_path = Path(DATA_YAML)
    if not data_path.exists():
        print(f"❌ Data file not found: {DATA_YAML}")
        return
    
    print(f"✅ Data file found: {DATA_YAML}")
    print(f"   Training on 6 damage classes")
    print(f"   2,816 train images, 810 val images, 374 test images")
    
    # Check for resume checkpoint
    resume_path = Path(RESUME_CHECKPOINT)
    if resume_path.exists():
        print(f"\n🔄 RESUMING from checkpoint: {resume_path}")
        print(f"   Device: {DEVICE}")
        model = YOLO(str(resume_path))
        results = model.train(resume=True)
    else:
        print(f"\n🚀 Starting fresh training...")
        results = model.train(
            data=str(data_path),
            epochs=EPOCHS,
            batch=BATCH_SIZE,
            imgsz=IMG_SIZE,
            device=DEVICE,
            project=PROJECT,
            name=NAME,
            optimizer=OPTIMIZER,
            lr0=LR0,
            patience=PATIENCE,
            save_period=SAVE_PERIOD,
            workers=WORKERS,
            verbose=True,
            plots=True,
            cache="disk",  # Disk cache instead of RAM to prevent OOM
            # Data augmentation
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=0.0,
            translate=0.1,
            scale=0.5,
            shear=0.0,
            perspective=0.0,
            flipud=0.0,
            fliplr=0.5,
            mosaic=0.5,  # Reduced from 1.0 to lower RAM usage
            mixup=0.0
        )
    
    print("\n✅ Training complete!")
    print(f"   Best model: {PROJECT}/{NAME}/weights/best.pt")
    
    # Validate
    print("\n📊 Running validation...")
    metrics = model.val()
    
    print(f"\n📈 Final Metrics:")
    print(f"   mAP50: {metrics.box.map50:.4f}")
    print(f"   mAP50-95: {metrics.box.map:.4f}")
    print(f"   Precision: {metrics.box.mp:.4f}")
    print(f"   Recall: {metrics.box.mr:.4f}")
    
    # Check if target met
    if metrics.box.map50 >= 0.75:
        print(f"\n🎯 Target achieved! mAP50 = {metrics.box.map50:.4f} (target: 0.75)")
    else:
        print(f"\n⚠️  Target not met. mAP50 = {metrics.box.map50:.4f} (target: 0.75)")
        print(f"   Consider fine-tuning or adjusting hyperparameters")
    
    # Save to models directory
    best_model_path = Path(PROJECT) / NAME / "weights" / "best.pt"
    output_path = Path("backend/models/yolo11m_damage_detection.pt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if best_model_path.exists():
        import shutil
        shutil.copy2(best_model_path, output_path)
        print(f"\n✅ Model saved to: {output_path}")
    
    print("\n🎉 Damage detection training complete!")
    print(f"   Next step: Integrate model into backend/app/tasks/damage_detection.py")

if __name__ == "__main__":
    main()
