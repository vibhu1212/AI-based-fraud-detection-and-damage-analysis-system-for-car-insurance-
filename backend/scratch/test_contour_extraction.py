import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

def test_contours():
    img_path = Path("datasets/prepared/part_segmentation/images/val/train274.jpg")
    if not img_path.exists():
        print("Test image not found!")
        return
        
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    
    # Load model
    model = YOLO("models/yolo11m_parts_seg.pt")
    results = model(img, conf=0.25)
    
    if not results or len(results) == 0:
        print("No predictions found!")
        return
        
    result = results[0]
    if result.masks is None:
        print("No masks found in result!")
        return
        
    print(f"Image shape: {w}x{h}")
    print(f"Number of masks: {len(result.masks)}")
    
    # Process each mask using our new binary mask method
    masks_data = result.masks.data.cpu().numpy()
    for i, mask in enumerate(masks_data):
        # Resize to original image dimensions
        resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        _, binary = cv2.threshold(resized, 0.5, 255, cv2.THRESH_BINARY)
        binary = binary.astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Clean polygons
        polygons = [c.squeeze(1).tolist() for c in contours if len(c) >= 3]
        
        print(f"Mask {i}: Class {result.boxes[i].cls[0].item()} ({model.names[int(result.boxes[i].cls[0].item())]})")
        print(f"  - Original xy length: {len(result.masks.xy[i])}")
        print(f"  - Extracted contours count: {len(polygons)}")
        for j, poly in enumerate(polygons):
            print(f"    - Contour {j}: {len(poly)} points")
            
if __name__ == "__main__":
    test_contours()
