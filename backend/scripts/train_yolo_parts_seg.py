"""
M3 - Part Segmentation Training Script
Trains YOLO11 for car part segmentation using Ultralytics Carparts-seg dataset
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ultralytics import YOLO
import yaml
import torch

def train_parts_segmentation(
    epochs: int = 50,
    batch_size: int = 4,  # Reduced from 16 for memory constraints
    img_size: int = 640,
    model_size: str = "m",  # n, s, m, l, x
    resume: bool = False
):
    """
    Train YOLO11 for car part segmentation.
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size for training
        img_size: Input image size
        model_size: Model size (n=nano, s=small, m=medium, l=large, x=xlarge)
        resume: Resume from last checkpoint
    """
    
    print("=" * 80)
    print(f"M3: CAR PART SEGMENTATION TRAINING - YOLO11{model_size}")
    print("=" * 80)
    print()
    
    # Check CUDA availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    print()
    
    # Dataset configuration
    dataset_dir = Path("backend/datasets/prepared/part_segmentation")
    data_yaml = dataset_dir / "data.yaml"
    
    if not data_yaml.exists():
        print(f"❌ Dataset not found: {data_yaml}")
        print()
        print("Please prepare the part segmentation dataset first:")
        print("  1. Download the dataset")
        print("  2. Extract to: backend/datasets/prepared/part_segmentation/")
        print("  3. Ensure data.yaml exists with proper configuration")
        return
    
    # Load and verify dataset config
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
    
    print("Dataset Configuration:")
    print(f"  Path: {data_yaml}")
    print(f"  Classes: {data_config.get('nc', 'unknown')}")
    print(f"  Names: {data_config.get('names', [])}")
    print()
    
    # Initialize model
    model_name = f"yolo11{model_size}-seg.pt"  # Segmentation model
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
    print(f"  Output: {project_name}/{run_name}")
    print()
    
    # Training parameters
    train_params = {
        'data': str(data_yaml),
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
        'pose': 12.0,
        'kobj': 1.0,
        'label_smoothing': 0.0,
        'nbs': 64,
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
        'patience': 50,
        'save': True,
        'save_period': -1,
        'cache': False,
        'workers': 0,  # Reduced from 8 to avoid multiprocessing memory issues
        'resume': resume,
        'amp': True,
        'fraction': 1.0,
        'profile': False,
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,
        'val': True,
        'plots': True,
    }
    
    print("Starting training...")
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
        if not best_model_path.exists():
            # Check Ultralytics standard runs/segment folder fallback
            fallback_path = Path("runs/segment") / output_dir / run_name / "weights" / "best.pt"
            if fallback_path.exists():
                best_model_path = fallback_path
                
        if best_model_path.exists():
            target_path = Path("backend/models/yolo11m_parts_seg.pt")
            import shutil
            shutil.copy2(best_model_path, target_path)
            print()
            print(f"✓ Best model copied to: {target_path}")
        else:
            print()
            print(f"⚠️ Could not find trained model at {best_model_path} to copy.")
        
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
        print("  1. Validate model: python scripts/validate_parts_seg.py")
        print("  2. Test on images: python scripts/test_parts_seg.py <image_path>")
        print("  3. Integrate into pipeline: Update part_segmenter.py")
        
    except KeyboardInterrupt:
        print()
        print("Training interrupted by user")
        print(f"Resume with: python {__file__} --resume")
    except Exception as e:
        print()
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train YOLO11 for car part segmentation")
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--img-size', type=int, default=640, help='Image size')
    parser.add_argument('--model', type=str, default='m', choices=['n', 's', 'm', 'l', 'x'], help='Model size')
    parser.add_argument('--resume', action='store_true', help='Resume from last checkpoint')
    
    args = parser.parse_args()
    
    train_parts_segmentation(
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.img_size,
        model_size=args.model,
        resume=args.resume
    )
