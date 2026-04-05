"""
Download YOLOv11n face detection model from HuggingFace.
Model: AdamCodd/YOLOv11n-face-detection
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from huggingface_hub import hf_hub_download
import shutil

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

def download_face_model():
    """Download face detection model from HuggingFace."""
    print("=" * 60)
    print("Downloading YOLOv11n Face Detection Model")
    print("=" * 60)
    print(f"Source: AdamCodd/YOLOv11n-face-detection")
    print(f"Target: {MODELS_DIR / 'yolo11n_face.pt'}")
    print()
    
    try:
        # Download from HuggingFace
        print("Downloading from HuggingFace Hub...")
        downloaded_path = hf_hub_download(
            repo_id="AdamCodd/YOLOv11n-face-detection",
            filename="model.pt",
            cache_dir=str(MODELS_DIR / "cache")
        )
        print(f"✓ Downloaded to cache: {downloaded_path}")
        
        # Copy to models directory
        target_path = MODELS_DIR / "yolo11n_face.pt"
        shutil.copy(downloaded_path, target_path)
        print(f"✓ Copied to: {target_path}")
        
        # Verify file size
        size_mb = target_path.stat().st_size / (1024 * 1024)
        print(f"✓ Model size: {size_mb:.2f} MB")
        
        print()
        print("=" * 60)
        print("✓ Face detection model downloaded successfully!")
        print("=" * 60)
        print()
        print("Model Details:")
        print("  - Architecture: YOLOv11 nano")
        print("  - Training: 225 epochs on WIDERFACE dataset")
        print("  - Performance: 94% AP (Easy), 92% AP (Medium), 81% AP (Hard)")
        print("  - Best for: Frontal and slightly angled faces >20 pixels")
        print()
        
    except Exception as e:
        print(f"✗ Error downloading model: {e}")
        print()
        print("Manual download instructions:")
        print("1. Visit: https://huggingface.co/AdamCodd/YOLOv11n-face-detection")
        print("2. Download 'model.pt'")
        print(f"3. Save as: {MODELS_DIR / 'yolo11n_face.pt'}")
        sys.exit(1)

if __name__ == "__main__":
    download_face_model()
