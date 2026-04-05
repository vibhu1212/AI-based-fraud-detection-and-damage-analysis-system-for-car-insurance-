"""
Monitor M3 Part Segmentation Training Progress
"""
from pathlib import Path
import pandas as pd
import time

def monitor_training():
    """Monitor M3 training progress"""
    
    # Find latest training run
    runs_dir = Path("backend/runs/part_segmentation")
    
    if not runs_dir.exists():
        print("❌ No training runs found yet")
        print("Training may still be initializing...")
        return
    
    # Get latest run
    run_dirs = sorted(runs_dir.glob("yolo11m_parts_v*"), key=lambda p: p.stat().st_mtime, reverse=True)
    
    if not run_dirs:
        print("❌ No training runs found yet")
        print("Training may still be initializing...")
        return
    
    latest_run = run_dirs[0]
    results_csv = latest_run / "results.csv"
    
    print("=" * 80)
    print(f"M3 TRAINING MONITOR - {latest_run.name}")
    print("=" * 80)
    print()
    
    if not results_csv.exists():
        print("⏳ Training initializing...")
        print(f"Run directory: {latest_run}")
        print()
        print("Waiting for training to start...")
        print("(This may take a few minutes for model download and dataset loading)")
        return
    
    # Read results
    try:
        df = pd.read_csv(results_csv)
        df.columns = df.columns.str.strip()  # Remove whitespace from column names
        
        if len(df) == 0:
            print("⏳ Training starting...")
            return
        
        latest = df.iloc[-1]
        epoch = int(latest['epoch']) + 1  # 0-indexed
        total_epochs = 50  # From training config
        
        print(f"Current Epoch: {epoch}/{total_epochs} ({epoch/total_epochs*100:.1f}%)")
        print()
        
        # Training metrics
        print("Training Metrics:")
        print(f"  Box Loss: {latest['train/box_loss']:.4f}")
        print(f"  Seg Loss: {latest['train/seg_loss']:.4f}")
        print(f"  Cls Loss: {latest['train/cls_loss']:.4f}")
        print(f"  DFL Loss: {latest['train/dfl_loss']:.4f}")
        print()
        
        # Validation metrics
        print("Validation Metrics:")
        if 'metrics/mAP50(B)' in df.columns:
            print(f"  mAP50 (Box): {latest['metrics/mAP50(B)']:.4f}")
        if 'metrics/mAP50-95(B)' in df.columns:
            print(f"  mAP50-95 (Box): {latest['metrics/mAP50-95(B)']:.4f}")
        if 'metrics/mAP50(M)' in df.columns:
            print(f"  mAP50 (Mask): {latest['metrics/mAP50(M)']:.4f}")
        if 'metrics/mAP50-95(M)' in df.columns:
            print(f"  mAP50-95 (Mask): {latest['metrics/mAP50-95(M)']:.4f}")
        print()
        
        # Best metrics so far
        if 'metrics/mAP50(M)' in df.columns:
            best_map50 = df['metrics/mAP50(M)'].max()
            best_epoch = df['metrics/mAP50(M)'].idxmax() + 1
            print(f"Best mAP50 (Mask): {best_map50:.4f} (Epoch {best_epoch})")
        
        # Estimated time remaining
        if len(df) > 1:
            # Calculate average time per epoch
            # This is approximate since we don't have exact timestamps
            epochs_completed = len(df)
            epochs_remaining = total_epochs - epochs_completed
            print()
            print(f"Epochs completed: {epochs_completed}/{total_epochs}")
            print(f"Epochs remaining: {epochs_remaining}")
            print()
            print("Estimated time remaining: ~2-3 hours (depends on GPU)")
        
        print()
        print("─" * 80)
        print(f"Training directory: {latest_run}")
        print(f"Results: {results_csv}")
        print(f"Weights: {latest_run / 'weights'}")
        print()
        print("To check detailed output:")
        print(f"  cat {results_csv}")
        print()
        print("To view training curves:")
        print(f"  Open: {latest_run / 'results.png'}")
        
    except Exception as e:
        print(f"❌ Error reading results: {e}")
        print()
        print("Training may still be initializing...")


if __name__ == "__main__":
    monitor_training()
