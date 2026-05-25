#!/usr/bin/env python3
"""
Fine-tune YOLO26n on damaged car images
Uses 99 QuickShare images to teach model: damaged car close-up = CAR
"""

from ultralytics import YOLO
import shutil
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def prepare_dataset():
    """Add damaged car images to training set"""
    SOURCE = Path("../datasets/QuickShare_2603162320")
    TARGET_TRAIN = Path("datasets/prepared/vehicle_classification_cls_v2/train/car")
    TARGET_VAL = Path("datasets/prepared/vehicle_classification_cls_v2/val/car")
    
    # Copy original TAU dataset
    logger.info("Copying original TAU dataset...")
    shutil.copytree("datasets/prepared/vehicle_classification_cls", 
                    "datasets/prepared/vehicle_classification_cls_v2", 
                    dirs_exist_ok=True)
    
    # Add damaged car images to training set
    TARGET_TRAIN.mkdir(parents=True, exist_ok=True)
    TARGET_VAL.mkdir(parents=True, exist_ok=True)
    
    damaged_images = list(SOURCE.glob("*.jpg"))
    split = int(len(damaged_images) * 0.8)
    
    logger.info(f"Adding {len(damaged_images)} damaged car images...")
    for i, img in enumerate(damaged_images):
        if i < split:
            shutil.copy(img, TARGET_TRAIN / f"damaged_{img.name}")
        else:
            shutil.copy(img, TARGET_VAL / f"damaged_{img.name}")
    
    logger.info(f"✅ Dataset prepared:")
    logger.info(f"  Train cars: {len(list(TARGET_TRAIN.glob('*.jpg')))}")
    logger.info(f"  Val cars: {len(list(TARGET_VAL.glob('*.jpg')))}")

def main():
    # Prepare dataset
    prepare_dataset()
    
    # Load pretrained YOLO26n
    logger.info("\nFine-tuning YOLO26n on damaged + full vehicle images...")
    model = YOLO('models/yolo26n_vehicle_classifier.pt')
    
    # Fine-tune with lower learning rate
    results = model.train(
        data='datasets/prepared/vehicle_classification_cls_v2',
        epochs=30,
        imgsz=224,
        batch=32,
        lr0=0.0001,  # Lower learning rate for fine-tuning
        device=0,
        project='runs/classify',
        name='yolo26n_finetuned',
        patience=10,
        save=True
    )
    
    model.save('models/yolo26n_finetuned.pt')
    logger.info("✅ Fine-tuning complete!")

if __name__ == "__main__":
    main()
