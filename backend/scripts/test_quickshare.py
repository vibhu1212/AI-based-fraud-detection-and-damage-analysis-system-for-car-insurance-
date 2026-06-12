#!/usr/bin/env python3
import sys
import time
from pathlib import Path
import cv2
import numpy as np

# Initialize path to backend root
BACKEND = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND))

from app.services.part_segmenter import PartSegmenter
from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced

def run_quickshare_test():
    print("=" * 80)
    print("RUNNING M4 MODEL ON QUICKSHARE DATASET")
    print("=" * 80)

    # Define paths
    quickshare_dir = Path("/home/kartikay/Desktop/car detection/datasets/QuickShare_2603162320")
    output_dir = BACKEND / "output" / "quickshare_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not quickshare_dir.exists():
        print(f"Error: QuickShare directory not found at: {quickshare_dir}")
        return

    image_paths = sorted(quickshare_dir.glob("*.jpg"))
    print(f"Found {len(image_paths)} images.")

    # Instantiate services
    segmenter = PartSegmenter()
    analyzer = DamageAnalyzerEnhanced()

    print(f"M3 Part Segmenter Loaded: {segmenter.model_type}")
    print(f"M4 Damage Analyzer Loaded: {analyzer.active_model} ({analyzer._model_type})")
    print(f"Loaded weights path: {analyzer._loaded_model_path}")
    print()

    total_images = len(image_paths)
    no_damage_count = 0
    total_damages = 0
    detections_by_class = {}

    for idx, img_path in enumerate(image_paths, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[{idx:02d}/{total_images}] Failed to load {img_path.name}")
            continue

        # Run M3 (parts) and M4 (damage)
        parts_result = segmenter.segment(img)
        parts = parts_result.get("parts", [])
        
        result = analyzer.analyze(img, parts=parts)
        damages = result.get("damages", [])
        total_damages += len(damages)

        if len(damages) == 0:
            no_damage_count += 1
            # print(f"[{idx:02d}/{total_images}] {img_path.name} -> NO DAMAGE DETECTED")
        else:
            print(f"[{idx:02d}/{total_images}] {img_path.name} -> {len(damages)} damages detected")
            for d in damages:
                cls = d.get("damage_class", "unknown")
                conf = d.get("confidence", 0.0)
                part = d.get("part_name", "unknown")
                detections_by_class[cls] = detections_by_class.get(cls, 0) + 1
                print(f"   - {cls} ({conf:.1%}) on {part}")

        # Draw overlays
        overlay = img.copy()
        for d_idx, dmg in enumerate(damages):
            polygon = dmg.get("polygon", [])
            color = (0, 255, 255) # Yellow for simplicity
            if polygon and len(polygon) >= 3:
                pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=2)
                cv2.fillPoly(overlay, [pts], color)
        
        cv2.imwrite(str(output_dir / f"{img_path.stem}_overlay.jpg"), overlay)

    print("\n" + "=" * 80)
    print("QUICKSHARE RUN SUMMARY")
    print("=" * 80)
    print(f"Total images processed: {total_images}")
    print(f"Images with NO damage detected: {no_damage_count} ({no_damage_count/total_images:.1%})")
    print(f"Images WITH damage detected: {total_images - no_damage_count} ({(total_images - no_damage_count)/total_images:.1%})")
    print(f"Total damage instances detected: {total_damages}")
    print("\nDetections by Class:")
    for cls, count in sorted(detections_by_class.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {cls}: {count}")
    print(f"\nOverlay outputs saved in: {output_dir}")

if __name__ == '__main__':
    run_quickshare_test()
