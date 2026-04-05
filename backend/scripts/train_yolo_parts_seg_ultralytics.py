"""
M3 - Part Segmentation Training Script (Ultralytics Carparts-seg Dataset)
Trains YOLO11 for car part segmentation using the official Ultralytics dataset
Dataset auto-downloads on first run (133 MB)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ultralytics import YOLO
import torch

def train_parts_segmentation(
    epochs: int = 50,
    batch_size: int = 4,
    img_size: int = 640,
    model_size: str = "m",
    resume: bool = False
):
    """
    Train YOLO11 for car part segmentation using Ultralytics Carparts-seg dataset.
    
    Dataset: 3,833 images with 23 car part classes
    Auto-downloads from: https://github.com/ultralytics/assets/releases/download/v0.0.0/carparts-seg.zip
    
    Args:
        epochs: Number of training epochs (default: 50)
        batch_size: Batch size for training (default: 4 for memory efficiency)
        img_size: Input image size (default: 640)
        model_size: Model size - n, s, m, l, x (default: m)
        resume: Resume from last checkpoint
    """
    
    print("=" * 80)
    print(f"M3: CAR PART SEGMENTATION TRAINING - YOLO11{model_size}-seg")
    print("=" * 80)
    print()
    print("Dataset: Ultralytics Carparts-seg")
    print("  - 3,833 images (3,156 train / 401 val / 276 test)")
    print("  - 23 car part classes")
    print("  - Auto-downloads on first run (133 MB)")
    print()
    
    # Check CUDA availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print()
    
    # Initialize model
    model_name = f"yolo11{model_size}-seg.pt"
    print(f"Initializing model: {model_name}")
    
    try:
        model = YOLO(model_name)
        print(f"✓ Model loaded: {model_name}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return
    
    print()
    
    # Training configuration
    output_dir = Path("backend/runs/part_segmentation")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find next version number
    existing_runs = list(output_dir.glob(f"yolo11{model_size}_parts_v*"))
    if existing_runs:
        versions = [int(r.name.split('_v')[-1]) for r in existing_runs if r.name.split('_v')[-1].isdigit()]
        next_version = max(versions) + 1 if versions else 1
    else:
        next_version = 1
    
    project_name = str(output_dir)
    run_name = f"yolo11{model_size}_parts_v{next_version}"
    
    print("Training Configuration:")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {img_size}")
    print(f"  Device: {device}")
    print(f"  Workers: 0 (to avoid memory issues)")
    print(f"  Output: {project_name}/{run_name}")
    print()
    
    # Training parameters optimized for RTX 3050 (4GB VRAM)
    train_params = {
        'data': 'carparts-seg.yaml',  # Ultralytics will auto-download
        'epochs': epochs,
        'batch': batch_size,
        'imgsz': img_size,
        'device': device,
        'project': project_name,
        'name': run_name,
        'exist_ok': True,
        'pretrained': True,
        'optimizer': 'AdamW',
        'lr0': 0.001,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3.0,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        'label_smoothing': 0.0,
        'nbs': 64,
        # Data augmentation
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.0,
        'copy_paste': 0.0,
        # Training settings
        'patience': 20,  # Early stopping patience
        'save': True,
        'save_period': 10,  # Save checkpoint every 10 epochs
        'cache': False,  # Don't cache to save memory
        'workers': 0,  # No multiprocessing to avoid memory issues
        'resume': resume,
        'amp': True,  # Automatic Mixed Precision
        'fraction': 1.0,
        'profile': False,
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,
        'val': True,
        'plots': True,
    }
    
    print("Starting training...")
    print("Note: Dataset will auto-download on first run (133 MB)")
    print("─" * 80)
    
    try:
        # Train the model
        results = model.train(**train_params)
        
        print()
        print("─" * 80)
        print("✓ Training complete!")
        print()
        
        # Print results
        print("Training Results:")
        if hasattr(results, 'results_dict'):
            for key, value in results.results_dict.items():
                print(f"  {key}: {value}")
        
        # Save best model to models directory
        best_model_path = output_dir / run_name / "weights" / "best.pt"
        if best_model_path.exists():
            target_path = Path("backend/models/yolo11m_parts_seg.pt")
            target_path.parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy(best_model_path, target_path)
            print()
            print(f"✓ Best model copied to: {target_path}")
            print(f"  Model size: {target_path.stat().st_size / 1024**2:.2f} MB")
        
        print()
        print("=" * 80)
        print("M3 TRAINING COMPLETE")
        print("=" * 80)
        print()
        print(f"Model weights: {output_dir / run_name / 'weights'}")
        print(f"  - best.pt: Best model (highest mAP)")
        print(f"  - last.pt: Last epoch checkpoint")
        print()
        print("Next steps:")
        print("  1. Test model: python backend/scripts/test_m3_parts_seg.py")
        print("  2. Integrate into pipeline: Update part_segmenter.py service")
        print("  3. Run full MVP test: python backend/scripts/test_mvp_pipeline.py")
        
    except KeyboardInterrupt:
        print()
        print("⚠ Training interrupted by user")
        print(f"Resume with: python {__file__} --resume")
    except Exception as e:
        print()
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train YOLO11 for car part segmentation")
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs (default: 50)')
    parser.add_argument('--batch', type=int, default=4, help='Batch size (default: 4 for RTX 3050)')
    parser.add_argument('--img-size', type=int, default=640, help='Image size (default: 640)')
    parser.add_argument('--model', type=str, default='m', choices=['n', 's', 'm', 'l', 'x'], 
                        help='Model size (default: m)')
    parser.add_argument('--resume', action='store_true', help='Resume from last checkpoint')
    
    args = parser.parse_args()
    
    print()
    print("Starting M3 Part Segmentation Training")
    print(f"Configuration: YOLO11{args.model}-seg, {args.epochs} epochs, batch={args.batch}")
    print()
    
    train_parts_segmentation(
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.img_size,
        model_size=args.model,
        resume=args.resume
    )
