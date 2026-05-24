"""
Download all base AI models required by the InsurAI pipeline.
Uses Ultralytics for base YOLO models and HuggingFace Hub for fine-tuned models.

PaddleOCR models are initialized separately via scripts/init_paddleocr_models.py
called from start.sh / start.bat on first run.
"""
import os
import shutil
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def download_ultralytics_models():
    """Download base YOLO models from Ultralytics."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Ultralytics not installed. Skipping base model downloads.")
        return

    models = {
        "yolo11m.pt": "yolo11m.pt",                         # Person detection (COCO)
        "yolov8m_damage_detection_v1.pt": "yolov8m.pt",     # Damage detection fallback
        "yolov8n_vehicle_classifier.pt": "yolov8n-cls.pt",  # Vehicle classification
        "yolov8m_parts_seg.pt": "yolov8m-seg.pt",           # Part segmentation
    }

    for target_name, source_name in models.items():
        target_path = MODELS_DIR / target_name
        if target_path.exists():
            print(f"  [OK] {target_name} already exists")
            continue
        print(f"  Downloading {source_name} -> {target_name}...")
        try:
            YOLO(source_name)
            if os.path.exists(source_name):
                shutil.move(source_name, target_path)
                print(f"  [OK] {target_name}")
        except Exception as e:
            print(f"  [WARN] Failed to download {source_name}: {e}")


def download_huggingface_models():
    """Download fine-tuned models from HuggingFace Hub."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("  huggingface_hub not installed. Installing...")
        import subprocess
        subprocess.check_call(["pip", "install", "huggingface_hub", "--quiet"])
        from huggingface_hub import hf_hub_download

    hf_models = {
        "yolov11_plate_detection.pt": {
            "repo_id": "morsetechlab/yolov11-license-plate-detection",
            "filename": "license-plate-finetune-v1m.pt",
            "description": "License plate detection (YOLOv11)",
        },
        "yolov8_face_detection.pt": {
            "repo_id": "arnabdhar/YOLOv8-Face-Detection",
            "filename": "model.pt",
            "description": "Face detection (YOLOv8)",
        },
    }

    for target_name, info in hf_models.items():
        target_path = MODELS_DIR / target_name
        if target_path.exists():
            print(f"  [OK] {target_name} already exists")
            continue
        print(f"  Downloading {info['description']}...")
        try:
            downloaded_path = hf_hub_download(
                repo_id=info["repo_id"],
                filename=info["filename"],
            )
            shutil.copy(downloaded_path, target_path)
            print(f"  [OK] {target_name} ({target_path.stat().st_size // 1024}KB)")
        except Exception as e:
            print(f"  [WARN] Failed to download {target_name}: {e}")


def setup_models():
    print("=" * 50)
    print("InsurAI — Downloading AI Models")
    print("=" * 50)

    print("\n[1/2] Base YOLO models (Ultralytics)...")
    download_ultralytics_models()

    print("\n[2/2] Fine-tuned models (HuggingFace Hub)...")
    download_huggingface_models()

    # Write setup marker
    (MODELS_DIR / ".setup_done").touch()
    print(f"\n✅ All models set up in {MODELS_DIR}")
    print("=" * 50)


if __name__ == "__main__":
    setup_models()
