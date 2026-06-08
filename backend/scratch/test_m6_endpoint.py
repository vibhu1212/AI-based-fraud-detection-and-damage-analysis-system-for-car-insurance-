#!/usr/bin/env python3
import sys
from pathlib import Path
import cv2

BACKEND = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND))

from app.api.modules import _run_m6

def main():
    val_images_dir = BACKEND / "datasets" / "prepared" / "damage_detection" / "val" / "images"
    image_paths = sorted(val_images_dir.glob("*.jpg"))
    test_img_path = next((p for p in image_paths if "val_00008" in p.name), image_paths[0])
    print(f"Testing M6 endpoint on image: {test_img_path}")
    
    with open(test_img_path, "rb") as f:
        data = f.read()
        
    try:
        res = _run_m6(data)
        print("M6 Response Status:", res.get("status"))
        print("Damages Detected:", res.get("damages_detected"))
        print("Overall Severity:", res.get("overall_severity"))
        print("Line Items count:", len(res.get("line_items", [])))
        print("Summary:", res.get("summary"))
    except Exception as e:
        print("❌ M6 failed with exception:", e)
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
