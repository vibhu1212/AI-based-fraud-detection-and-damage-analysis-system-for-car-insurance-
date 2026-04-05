"""
Deep analysis of why front plate is not detected
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from ultralytics import YOLO

def analyze_image(image_path):
    """Analyze why front plate is not detected"""
    
    print("=" * 80)
    print("DEEP ANALYSIS: FRONT PLATE DETECTION ISSUE")
    print("=" * 80)
    print()
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Failed to load: {image_path}")
        return
    
    print(f"Image: {Path(image_path).name}")
    print(f"Size: {img.shape[1]}x{img.shape[0]}")
    print()
    
    # Load model
    models_dir = Path(__file__).parent.parent / "models"
    model = YOLO(str(models_dir / "yolo11m_plates.pt"))
    
    # Test at different confidence thresholds and image sizes
    configs = [
        (640, 0.01),
        (640, 0.05),
        (640, 0.10),
        (1280, 0.01),
        (1280, 0.05),
        (1280, 0.10),
        (1920, 0.01),
        (1920, 0.05),
        (1920, 0.10),
    ]
    
    print("Testing different configurations:")
    print("-" * 80)
    
    all_detections = []
    
    for imgsz, conf in configs:
        results = model(img, imgsz=imgsz, conf=conf, verbose=False)
        detections = len(results[0].boxes)
        
        print(f"imgsz={imgsz:4d}, conf={conf:.2f}: {detections} detection(s)", end="")
        
        if detections > 0:
            for i, box in enumerate(results[0].boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                w, h = x2 - x1, y2 - y1
                
                # Determine if front or rear based on position
                # Front plate is typically in lower part of image
                is_front = y1 > img.shape[0] * 0.5
                location = "FRONT" if is_front else "REAR"
                
                print(f" | {location}: bbox=({x1},{y1},{w}x{h}), conf={confidence:.3f}", end="")
                
                all_detections.append({
                    'imgsz': imgsz,
                    'conf_threshold': conf,
                    'confidence': confidence,
                    'bbox': (x1, y1, x2, y2),
                    'size': (w, h),
                    'location': location
                })
        
        print()
    
    print()
    print("=" * 80)
    print("ANALYSIS RESULTS")
    print("=" * 80)
    
    # Group by location
    front_detections = [d for d in all_detections if d['location'] == 'FRONT']
    rear_detections = [d for d in all_detections if d['location'] == 'REAR']
    
    print(f"Front plate detections: {len(front_detections)}")
    print(f"Rear plate detections: {len(rear_detections)}")
    print()
    
    if front_detections:
        print("✓ Front plate CAN be detected!")
        print("Best front plate detection:")
        best_front = max(front_detections, key=lambda x: x['confidence'])
        print(f"  imgsz={best_front['imgsz']}, conf_threshold={best_front['conf_threshold']:.2f}")
        print(f"  confidence={best_front['confidence']:.3f}")
        print(f"  bbox={best_front['bbox']}")
        print(f"  size={best_front['size']}")
        print()
        print("RECOMMENDATION:")
        print(f"  - Use imgsz={best_front['imgsz']}")
        print(f"  - Use conf_threshold={best_front['conf_threshold']:.2f} or lower")
    else:
        print("❌ Front plate NOT detected at any configuration")
        print()
        print("POSSIBLE CAUSES:")
        print("  1. Plate is too small/blurry")
        print("  2. Plate is at an angle")
        print("  3. Model not trained on front plates")
        print("  4. Lighting/contrast issues")
    
    if rear_detections:
        print()
        print("Rear plate detection:")
        best_rear = max(rear_detections, key=lambda x: x['confidence'])
        print(f"  imgsz={best_rear['imgsz']}, conf_threshold={best_rear['conf_threshold']:.2f}")
        print(f"  confidence={best_rear['confidence']:.3f}")
        print(f"  bbox={best_rear['bbox']}")
        print(f"  size={best_rear['size']}")
    
    # Save annotated images
    output_dir = Path("output/plate_detection_analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Best configuration
    if all_detections:
        best_config = max(all_detections, key=lambda x: len([d for d in all_detections if d['imgsz'] == x['imgsz'] and d['conf_threshold'] == x['conf_threshold']]))
        results = model(img, imgsz=best_config['imgsz'], conf=best_config['conf_threshold'], verbose=False)
        annotated = results[0].plot()
        cv2.imwrite(str(output_dir / "best_detection.jpg"), annotated)
        print()
        print(f"✓ Saved annotated image: {output_dir / 'best_detection.jpg'}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyze_front_plate_issue.py <image_path>")
        sys.exit(1)
    
    analyze_image(sys.argv[1])
