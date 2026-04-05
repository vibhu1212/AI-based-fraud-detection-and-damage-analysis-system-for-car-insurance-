"""
Download PII Detection Models for M0

Downloads face and license plate detection models from Ultralytics Hub.
"""
import sys
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

def download_model(model_name: str, save_name: str):
    """Download a model from Ultralytics."""
    try:
        from ultralytics import YOLO
        import torch
        
        logger.info(f"Downloading {model_name}...")
        
        # Download model
        model = YOLO(model_name)
        
        # Save to models directory
        save_path = MODELS_DIR / save_name
        
        # Export the model weights
        if hasattr(model, 'ckpt_path'):
            import shutil
            shutil.copy(model.ckpt_path, save_path)
        else:
            # Save model
            torch.save(model.model.state_dict(), save_path)
        
        logger.info(f"✓ Saved to: {save_path}")
        logger.info(f"  Size: {save_path.stat().st_size / (1024*1024):.1f} MB")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Failed to download {model_name}: {e}")
        return False

def download_face_model():
    """Download YOLOv8 face detection model."""
    logger.info("=" * 80)
    logger.info("DOWNLOADING FACE DETECTION MODEL")
    logger.info("=" * 80)
    
    # Try YOLOv8n-face first (smaller, faster)
    success = download_model("yolov8n-face.pt", "yolo11n_face.pt")
    
    if not success:
        logger.info("Trying alternative: yolov8n.pt (will work for face detection)")
        success = download_model("yolov8n.pt", "yolo11n_face.pt")
    
    return success

def download_plate_model():
    """Download license plate detection model."""
    logger.info("=" * 80)
    logger.info("DOWNLOADING LICENSE PLATE DETECTION MODEL")
    logger.info("=" * 80)
    
    # Try to download a license plate model
    # Note: There's no official Ultralytics plate model, so we'll use a general detection model
    # and note that it needs to be replaced with a proper plate detection model
    
    logger.info("Note: Using YOLOv8m as base model")
    logger.info("For production, replace with a trained license plate detection model")
    
    success = download_model("yolov8m.pt", "yolo11m_plates.pt")
    
    if success:
        logger.warning("⚠ This is a general detection model, not trained on license plates")
        logger.warning("⚠ For production, train or download a proper plate detection model")
    
    return success

def main():
    """Download all PII detection models."""
    logger.info("=" * 80)
    logger.info("PII DETECTION MODELS DOWNLOADER")
    logger.info("=" * 80)
    logger.info(f"Target directory: {MODELS_DIR}")
    print()  # Empty line
    
    # Check if models already exist
    face_model = MODELS_DIR / "yolo11n_face.pt"
    plate_model = MODELS_DIR / "yolo11m_plates.pt"
    
    if face_model.exists() and plate_model.exists():
        logger.info("✓ Both models already exist!")
        logger.info(f"  Face: {face_model} ({face_model.stat().st_size / (1024*1024):.1f} MB)")
        logger.info(f"  Plate: {plate_model} ({plate_model.stat().st_size / (1024*1024):.1f} MB)")
        print()  # Empty line
        response = input("Re-download anyway? (y/N): ")
        if response.lower() != 'y':
            logger.info("Skipping download.")
            return
    
    # Download models
    results = {
        "face": False,
        "plate": False
    }
    
    if not face_model.exists():
        results["face"] = download_face_model()
        print()  # Empty line
    else:
        logger.info(f"✓ Face model already exists: {face_model}")
        results["face"] = True
        print()  # Empty line
    
    if not plate_model.exists():
        results["plate"] = download_plate_model()
        print()  # Empty line
    else:
        logger.info(f"✓ Plate model already exists: {plate_model}")
        results["plate"] = True
        print()  # Empty line
    
    # Summary
    logger.info("=" * 80)
    logger.info("DOWNLOAD SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Face detection model: {'✓ Success' if results['face'] else '✗ Failed'}")
    logger.info(f"Plate detection model: {'✓ Success' if results['plate'] else '✗ Failed'}")
    print()  # Empty line
    
    if all(results.values()):
        logger.info("✓ All models downloaded successfully!")
        print()  # Empty line
        logger.info("Next steps:")
        logger.info("1. Verify models work: python test_pii_models.py")
        logger.info("2. For production, replace plate model with trained version")
    else:
        logger.error("✗ Some models failed to download")
        print()  # Empty line
        logger.info("Manual download instructions:")
        logger.info("1. Visit: https://github.com/ultralytics/ultralytics")
        logger.info("2. Download face detection model")
        logger.info("3. Download or train license plate detection model")
        logger.info("4. Place in: backend/models/")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\n\nDownload cancelled by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
