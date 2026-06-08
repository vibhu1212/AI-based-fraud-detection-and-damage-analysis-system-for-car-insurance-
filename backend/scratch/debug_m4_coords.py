import sys
import cv2
import numpy as np
from pathlib import Path

# Setup paths
BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from ultralytics import YOLO

# Load model
ckpt_path = BACKEND / "runs" / "damage_seg" / "yolo11l_damage_seg_local" / "weights" / "best.pt"
print(f"Loading model from: {ckpt_path}")
model = YOLO(str(ckpt_path))

# Let's inspect some images
val_dir = BACKEND / "datasets" / "prepared" / "damage_detection" / "val" / "images"
image_paths = sorted(val_dir.glob("*.jpg"))[:5]

for img_path in image_paths:
    print(f"\n--- Image: {img_path.name} ---")
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    print(f"Original shape: {h}x{w}")
    
    results = model.predict(img, conf=0.15, verbose=False)
    for result in results:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            print("No boxes detected.")
            continue
            
        classes = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        
        print(f"Detected {len(boxes)} boxes:")
        for i in range(len(boxes)):
            cls_id = classes[i]
            conf = confidences[i]
            box = xyxy[i]
            print(f"  Box {i}: class={cls_id}, conf={conf:.3f}, xyxy={box.tolist()}")
            
            # Check mask if present
            if result.masks is not None:
                mask_data = result.masks.data[i].cpu().numpy()
                print(f"    Mask data shape: {mask_data.shape}")
                xy = result.masks.xy[i]
                print(f"    Mask xy shape: {xy.shape}, range: x[{xy[:,0].min():.1f}, {xy[:,0].max():.1f}], y[{xy[:,1].min():.1f}, {xy[:,1].max():.1f}]")
