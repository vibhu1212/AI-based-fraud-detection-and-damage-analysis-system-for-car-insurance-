"""
Download YOLO11 license plate detection model from Hugging Face.

Model: morsetechlab/yolov11-license-plate-detection
- Trained on 10,125 images
- mAP@50: 0.9813
- Precision: 0.9893
- Recall: 0.9508
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from huggingface_hub import hf_hub_download

def download_plate_model(variant: str = "m"):
    """
    Download YOLO11 license plate detection model.
    
    Args:
        variant: Model size (n, s, m, l, x). Default: m (medium)
    """
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(exist_ok=True)
    
    repo_id = "morsetechlab/yolov11-license-plate-detection"
    filename = f"license-plate-finetune-v1{variant}.pt"
    
    print("=" * 80)
    print(f"Downloading YOLO11{variant.upper()} License Plate Detection Model")
    print("=" * 80)
    print(f"Repository: {repo_id}")
    print(f"File: {filename}")
    print(f"Destination: {models_dir}")
    print()
    
    try:
        print("Downloading from Hugging Face...")
        model_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=models_dir,
            local_dir_use_symlinks=False
        )
        
        # Rename to standard name
        target_path = models_dir / "yolo11m_plates.pt"
        downloaded_path = Path(model_path)
        
        if downloaded_path.exists():
            if target_path.exists():
                target_path.unlink()
            downloaded_path.rename(target_path)
            print(f"✓ Model downloaded: {target_path}")
            print(f"✓ Size: {target_path.stat().st_size / 1024 / 1024:.2f} MB")
            print()
            print("Model specs:")
            print("  - Trained on 10,125 images")
            print("  - Precision: 0.9893")
            print("  - Recall: 0.9508")
            print("  - mAP@50: 0.9813")
            print()
            print("✓ Ready to use in M0 PII masking module")
        else:
            print(f"❌ Download failed: file not found at {downloaded_path}")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Download failed: {e}")
        print()
        print("Alternative: Download manually from:")
        print(f"  https://huggingface.co/{repo_id}/tree/main")
        print(f"  Save as: {models_dir / 'yolo11m_plates.pt'}")
        return False

if __name__ == "__main__":
    variant = sys.argv[1] if len(sys.argv) > 1 else "m"
    
    if variant not in ["n", "s", "m", "l", "x"]:
        print("Usage: python download_plate_model.py [n|s|m|l|x]")
        print("  n = nano (smallest, fastest)")
        print("  s = small")
        print("  m = medium (default, balanced)")
        print("  l = large")
        print("  x = extra large (best accuracy)")
        sys.exit(1)
    
    success = download_plate_model(variant)
    sys.exit(0 if success else 1)
