"""
M3 - Part Segmentation Test Script
Tests the trained YOLO11 part segmentation model on sample images
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ultralytics import YOLO
import cv2
import numpy as np
from datetime import datetime

def test_part_segmentation(image_path: str, model_path: str = "backend/models/yolo11m_parts_seg.pt"):
    """
    Test the trained part segmentation model on an image.
    
    Args:
        image_path: Path to test image
        model_path: Path to trained model weights
    """
    
    print("=" * 80)
    print("M3: CAR PART SEGMENTATION TEST")
    print("=" * 80)
    print()
    
    # Check if model exists
    model_file = Path(model_path)
    if not model_file.exists():
        print(f"❌ Model not found: {model_path}")
        print()
        print("Please train the model first:")
        print("  python backend/scripts/train_yolo_parts_seg_ultralytics.py")
        return
    
    # Check if image exists
    image_file = Path(image_path)
    if not image_file.exists():
        print(f"❌ Image not found: {image_path}")
        return
    
    print(f"Model: {model_path}")
    print(f"Image: {image_path}")
    print()
    
    # Load model
    print("Loading model...")
    model = YOLO(model_path)
    print("✓ Model loaded")
    print()
    
    # Run inference
    print("Running inference...")
    start_time = datetime.now()
    results = model.predict(
        source=image_path,
        conf=0.25,
        iou=0.7,
        imgsz=640,
        device='cuda' if model.device.type == 'cuda' else 'cpu',
        verbose=False
    )
    inference_time = (datetime.now() - start_time).total_seconds()
    
    print(f"✓ Inference complete ({inference_time:.3f}s)")
    print()
    
    # Process results
    result = results[0]
    
    if result.masks is None or len(result.masks) == 0:
        print("⚠ No parts detected")
        return
    
    # Get class names
    class_names = model.names
    
    # Count detections per class
    detected_parts = {}
    for box, mask in zip(result.boxes, result.masks):
        class_id = int(box.cls[0])
        class_name = class_names[class_id]
        confidence = float(box.conf[0])
        
        if class_name not in detected_parts:
            detected_parts[class_name] = []
        detected_parts[class_name].append(confidence)
    
    print(f"Detected Parts: {len(result.masks)}")
    print()
    for part_name, confidences in sorted(detected_parts.items()):
        avg_conf = np.mean(confidences)
        count = len(confidences)
        print(f"  {part_name}: {count}x (avg confidence: {avg_conf:.2%})")
    
    # Save annotated image
    output_dir = Path("backend/output/m3_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"parts_seg_{timestamp}.jpg"
    
    # Plot results
    annotated = result.plot(
        conf=True,
        labels=True,
        boxes=True,
        masks=True,
        probs=False
    )
    
    cv2.imwrite(str(output_path), annotated)
    
    print()
    print(f"✓ Annotated image saved: {output_path}")
    print()
    print("=" * 80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test YOLO11 part segmentation model")
    parser.add_argument('image', type=str, help='Path to test image')
    parser.add_argument('--model', type=str, default='backend/models/yolo11m_parts_seg.pt',
                        help='Path to model weights')
    
    args = parser.parse_args()
    
    test_part_segmentation(args.image, args.model)
