#!/usr/bin/env python3
"""
Vehicle Classification Model Training Script
Trains YOLO11n on Indian Vehicle Dataset for 6 vehicle types
"""

import os
from pathlib import Path
from ultralytics import YOLO
import torch

# Configuration
DATA_DIR = "backend/datasets/prepared/vehicle_classification_cls"  # Correct classification dataset
MODEL_SIZE = "yolo11n-cls.pt"  # Nano model for classification
EPOCHS = 10
BATCH_SIZE = 32
IMG_SIZE = 224  # Standard for classification
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
PROJECT = "backend/runs/vehicle_classification"
NAME = "yolo11n_vehicle_classifier"

# Training hyperparameters
OPTIMIZER = "AdamW"
LR0 = 0.001
PATIENCE = 15
SAVE_PERIOD = 10

def main():
    print("="*60)
    print("🚗 Vehicle Classification Model Training")
    print("="*60)
    
    # Check GPU
    if torch.cuda.is_available():
        print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("⚠️  No GPU available, using CPU (will be slow)")
    
    # Load model
    print(f"\n📦 Loading {MODEL_SIZE}...")
    model = YOLO(MODEL_SIZE)
    
    # Check data directory
    data_path = Path(DATA_DIR)
    if not data_path.exists():
        print(f"❌ Data directory not found: {DATA_DIR}")
        return
    
    print(f"✅ Data directory found: {DATA_DIR}")
    
    # ── Check for existing checkpoint to resume from ──
    # Auto-detect the latest last.pt across all runs
    runs_dir = Path(PROJECT)
    resume_path = None
    if runs_dir.exists():
        candidates = sorted(runs_dir.glob("*/weights/last.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            resume_path = candidates[0]

    if resume_path:
        print(f"\n🔄 RESUMING from checkpoint: {resume_path}")
        print(f"   Device: {DEVICE}")
        model = YOLO(str(resume_path))
        results = model.train(resume=True)
    else:
        print(f"\n🚀 Starting fresh training...")
        print(f"   Epochs: {EPOCHS}")
        print(f"   Batch size: {BATCH_SIZE}")
        print(f"   Image size: {IMG_SIZE}")
        print(f"   Device: {DEVICE}")
        print(f"   Optimizer: {OPTIMIZER}")
        print(f"   Learning rate: {LR0}")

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
            verbose=True,
            plots=True,
            workers=0  # Disable multiprocessing to avoid paging file issues
        )
    
    print("\n✅ Training complete!")
    print(f"   Best model: {PROJECT}/{NAME}/weights/best.pt")
    
    # Validate
    print("\n📊 Running validation...")
    metrics = model.val()
    
    print(f"\n📈 Final Metrics:")
    print(f"   Top-1 Accuracy: {metrics.top1:.4f}")
    print(f"   Top-5 Accuracy: {metrics.top5:.4f}")
    
    # Save to models directory
    best_model_path = Path(PROJECT) / NAME / "weights" / "best.pt"
    if not best_model_path.exists():
        # Fallback to runs/classify/ if default project path was nested
        fallback_path = Path("runs/classify") / PROJECT / NAME / "weights" / "best.pt"
        if fallback_path.exists():
            best_model_path = fallback_path
            
    output_path = Path("backend/models/yolo11n_vehicle_classifier.pt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if best_model_path.exists():
        import shutil
        shutil.copy2(best_model_path, output_path)
        print(f"\n✅ Model saved to: {output_path}")
    else:
        print(f"\n⚠️ Could not find trained model at {best_model_path} to copy.")
    
    print("\n🎉 Vehicle classification training complete!")
    print(f"   Next step: python scripts/train_yolo_damage.py")

if __name__ == "__main__":
    main()
