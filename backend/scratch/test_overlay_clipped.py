import sys
import os
import cv2
import numpy as np
from pathlib import Path

# Setup paths
BACKEND = Path("/home/kartikay/Desktop/car detection/backend")
sys.path.insert(0, str(BACKEND))

from app.services.part_segmenter import PartSegmenter
from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced

def test_clipping():
    # Define source images
    img1_path = Path("/home/kartikay/.gemini/antigravity/brain/80d03bd9-f2d6-4f1d-95ca-cad27cfc7cad/media__1780912338661.jpg")
    img2_path = Path("/home/kartikay/.gemini/antigravity/brain/80d03bd9-f2d6-4f1d-95ca-cad27cfc7cad/media__1780912343006.jpg")
    
    output_dir = Path("/home/kartikay/Desktop/car detection/backend/scratch")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    segmenter = PartSegmenter()
    analyzer = DamageAnalyzerEnhanced()
    
    for idx, img_path in enumerate([img1_path, img2_path], 1):
        if not img_path.exists():
            print(f"Image not found: {img_path}")
            continue
            
        print(f"Processing image {idx}: {img_path.name}")
        image = cv2.imread(str(img_path))
        
        # 1. Run M3 Part segmenter
        parts_result = segmenter.segment(image)
        parts = parts_result.get("parts", [])
        print(f"  M3 found {len(parts)} parts.")
        for p in parts:
            print(f"    - Part: {p.get('name')}, polygon len: {len(p.get('polygon', [])) if p.get('polygon') else 0}")
            
        # 2. Run M4 Damage analyzer (with our new clipping logic)
        m4_result = analyzer.analyze(image, parts=parts)
        damages = m4_result.get("damages", [])
        print(f"  M4 found {len(damages)} damages.")
        
        # 3. Render visual overlay (same logic as pipeline)
        overlay = image.copy()
        
        # Draw M3 part outlines in yellow/green
        for part in parts:
            poly = part.get("polygon")
            if poly and len(poly) >= 3:
                pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(overlay, [pts], True, (0, 255, 255), 1)
                
        # Draw damages in red
        for d in damages:
            dmg_type = d.get("damage_type", "damage")
            part_name = d.get("part_name", "unknown")
            conf = d.get("confidence", 0.0)
            poly = d.get("polygon")
            bbox = d.get("bounding_box")
            
            color = (0, 0, 255) # Red
            
            if poly and len(poly) >= 3:
                # Fill polygon
                pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
                overlay_temp = overlay.copy()
                cv2.fillPoly(overlay_temp, [pts], color)
                cv2.addWeighted(overlay_temp, 0.3, overlay, 0.7, 0, overlay)
                cv2.polylines(overlay, [pts], True, color, 2)
            elif bbox and len(bbox) >= 4:
                x1, y1, x2, y2 = map(int, bbox)
                overlay_temp = overlay.copy()
                cv2.rectangle(overlay_temp, (x1, y1), (x2, y2), color, -1)
                cv2.addWeighted(overlay_temp, 0.2, overlay, 0.8, 0, overlay)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                
            # Draw text label at center of polygon or bbox
            if bbox and len(bbox) >= 4:
                cx = (bbox[0] + bbox[2]) // 2
                cy = (bbox[1] + bbox[3]) // 2
                label = f"{dmg_type} ({int(conf*100)}%) | {part_name}"
                cv2.putText(overlay, label, (cx - 80, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                
        # Save output
        out_path = output_dir / f"output_clipped_{idx}.jpg"
        cv2.imwrite(str(out_path), overlay)
        print(f"  Saved visual result to {out_path}")

if __name__ == "__main__":
    test_clipping()
