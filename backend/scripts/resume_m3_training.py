"""
Resume M3 Part Segmentation Training with Memory Optimization
Resumes from epoch 12 with reduced memory usage
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ultralytics import YOLO
import torch
import gc

def resume_training():
    """Resume M3 training from last checkpoint with memory optimization"""
    
    print("=" * 80)
    print("RESUMING M3: CAR PART SEGMENTATION TRAINING")
    print("=" * 80)
    print()
    
    # Find the latest checkpoint
    script_dir = Path(__file__).parent
    backend_dir = script_dir.parent
    runs_dir = backend_dir / "runs" / "part_segmentation"
    latest_run = None
    latest_time = 0
    
    for run_dir in runs_dir.glob("yolo11m_parts_v*"):
        weights_dir = run_dir / "weights"
        last_pt = weights_dir / "last.pt"
        if last_pt.exists():
            mtime = last_pt.stat().st_mtime
            if mtime > latest_time:
                latest_time = mtime
                latest_run = last_pt
    
    if not latest_run:
        print("❌ No checkpoint found to resume from")
        print("Available runs:")
        for run_dir in runs_dir.glob("yolo11m_parts_v*"):
            print(f"  - {run_dir.name}")
        return
    
    print(f"✓ Found checkpoint: {latest_run}")
    print(f"  Run: {latest_run.parent.parent.name}")
    print()
    
    # Check CUDA availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        
        # Clear GPU cache
        torch.cuda.empty_cache()
        gc.collect()
        print("✓ GPU cache cleared")
    print()
    
    # Load model from checkpoint
    print("Loading model from checkpoint...")
    try:
        model = YOLO(str(latest_run))
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return
    
    print()
    print("Memory Optimization Settings:")
    print("  ✓ Reduced batch size: 2 (was 4)")
    print("  ✓ Disabled mosaic augmentation (prevents 1280x1280 images)")
    print("  ✓ Disabled mixup augmentation")
    print("  ✓ Disabled copy_paste augmentation")
    print("  ✓ Cache disabled")
    print("  ✓ Workers: 0 (no multiprocessing)")
    print("  ✓ Close mosaic at epoch 40 (was default)")
    print()
    
    # Training parameters with MEMORY OPTIMIZATION
    train_params = {
        'data': str(backend_dir / 'carparts-seg.yaml'),
        'epochs': 50,  # Continue to 50
        'batch': 2,  # REDUCED from 4 to avoid memory issues
        'imgsz': 640,
        'device': device,
        'exist_ok': True,
        'resume': True,  # RESUME from checkpoint
        'optimizer': 'AdamW',
        'lr0': 0.001,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 0,  # No warmup on resume
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        
        # MEMORY OPTIMIZATION: Disable heavy augmentations
        'mosaic': 0.0,  # DISABLED - was causing 1280x1280 images
        'mixup': 0.0,   # DISABLED
        'copy_paste': 0.0,  # DISABLED
        'close_mosaic': 40,  # Close mosaic early
        
        # Keep light augmentations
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
        
        # Training settings
        'patience': 20,
        'save': True,
        'save_period': 5,  # Save more frequently
        'cache': False,  # DISABLED for memory
        'workers': 0,  # DISABLED for memory
        'amp': True,
        'fraction': 1.0,
        'profile': False,
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,
        'val': True,
        'plots': True,
    }
    
    print("Resuming training from epoch 12...")
    print("Target: 50 epochs (38 more to go)")
    print("─" * 80)
    
    try:
        # Resume training
        results = model.train(**train_params)
        
        print()
        print("─" * 80)
        print("✓ Training complete!")
        print()
        
        # Save final model
        final_model_path = backend_dir / "models" / "yolo11m_parts_seg.pt"
        best_weights = latest_run.parent / "best.pt"
        
        if best_weights.exists():
            import shutil
            shutil.copy(best_weights, final_model_path)
            print(f"✓ Best model saved to: {final_model_path}")
        
        print()
        print("Training Summary:")
        print(f"  Checkpoint: {latest_run}")
        print(f"  Final model: {final_model_path}")
        print(f"  Total epochs: 50")
        
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user")
        print("Progress has been saved. Run this script again to resume.")
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        print()
        print("Troubleshooting:")
        print("  1. Check if you have enough RAM (need ~8GB free)")
        print("  2. Close other applications to free memory")
        print("  3. Reduce batch size further (edit this script, set batch=1)")
        print("  4. Disable more augmentations if needed")

if __name__ == "__main__":
    resume_training()
