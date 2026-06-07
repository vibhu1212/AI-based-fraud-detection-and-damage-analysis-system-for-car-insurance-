"""
M3 manually controlled batch quality checking and visualization generator
"""
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import json

BACKEND = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND))

from app.services.part_segmenter import PartSegmenter
from app.api.modules import _run_m3

def run_m3_batch_validation():
    print("=" * 80)
    print("M3 BATCH QUALITY CHECK AND VISUALIZATION RUNNER")
    print("=" * 80)
    print()
    
    val_images_dir = BACKEND / "datasets" / "prepared" / "part_segmentation" / "images" / "val"
    output_dir = BACKEND / "output" / "m3_validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not val_images_dir.exists():
        print(f"❌ Validation images directory not found at: {val_images_dir}")
        return
        
    image_paths = sorted(val_images_dir.glob("*.jpg"))
    print(f"Found {len(image_paths)} images in validation set.")
    
    segmenter = PartSegmenter()
    print(f"Loaded Segmenter using model: {segmenter.model_type}")
    print()
    
    stats = {
        "processed": 0,
        "failed": 0,
        "total_parts_detected": 0,
        "total_confidence": 0.0,
        "parts_frequency": {}
    }
    
    t_start = time.time()
    
    for i, img_path in enumerate(image_paths, 1):
        try:
            # Read raw bytes for module API simulation
            with open(img_path, "rb") as f:
                img_bytes = f.read()
                
            # Simulate _run_m3 API call which generates the colored overlay
            img = cv2.imread(str(img_path))
            t0 = time.time()
            result = segmenter.segment(img)
            elapsed_ms = (time.time() - t0) * 1000
            
            parts = result.get("parts", [])
            stats["processed"] += 1
            stats["total_parts_detected"] += len(parts)
            
            for part in parts:
                name = part["name"]
                conf = part["confidence"]
                stats["total_confidence"] += conf
                stats["parts_frequency"][name] = stats["parts_frequency"].get(name, 0) + 1
                
            # Render visual overlay using M3 endpoint logic
            rendered = _run_m3(img_bytes)
            
            # Save the visual output overlay to disk for manual visual inspection
            if i in [1, 5, 10, 20, 30, 40, 50, 60, 70, 80] or img_path.stem == "train274":
                overlay_path = output_dir / f"{img_path.stem}_m3_overlay.jpg"
                # If rendered succeeded and contains base64 image or similar output
                # Let's save a clean cv2 overlay locally for deep checks!
                from app.api.modules import _read_image
                # Run overlay drawing manually to save a physical JPG
                overlay = img.copy()
                colors = [
                    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
                    (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
                    (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
                    (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195),
                    (128, 128, 0), (255, 215, 180), (0, 0, 128)
                ]
                for idx, part in enumerate(parts):
                    polygon = part.get("polygon")
                    bbox = part.get("bounding_box", [])
                    color = colors[idx % len(colors)]
                    
                    if len(bbox) >= 4:
                        x1, y1, x2, y2 = map(int, bbox)
                    else:
                        continue
                        
                    if polygon and len(polygon) > 0:
                        contours_list = [polygon] if isinstance(polygon[0][0], (int, float)) else polygon
                        overlay_temp = overlay.copy()
                        for contour in contours_list:
                            if len(contour) >= 3:
                                pts = np.array(contour, dtype=np.int32).reshape((-1, 1, 2))
                                cv2.fillPoly(overlay_temp, [pts], color)
                        cv2.addWeighted(overlay_temp, 0.4, overlay, 0.6, 0, overlay)
                        for contour in contours_list:
                            if len(contour) >= 3:
                                pts = np.array(contour, dtype=np.int32).reshape((-1, 1, 2))
                                cv2.polylines(overlay, [pts], True, color, 2, lineType=cv2.LINE_AA)
                                
                    part_name = part.get('name', 'unknown')
                    label = f"{part_name} {part.get('confidence'):.0%}"
                    font_scale = 0.45
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                    
                    # Heuristic spatial-density label positioning
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    if polygon and len(polygon) > 0:
                        try:
                            contours_list = [polygon] if isinstance(polygon[0][0], (int, float)) else polygon
                            best_contour = None
                            max_area = -1
                            for contour in contours_list:
                                if len(contour) >= 3:
                                    pts = np.array(contour, dtype=np.int32).reshape((-1, 1, 2))
                                    area = cv2.contourArea(pts)
                                    if area > max_area:
                                        max_area = area
                                        best_contour = pts
                                        
                            if best_contour is not None and max_area > 100:
                                pts_flat = best_contour.reshape(-1, 2)
                                h_bbox = y2 - y1
                                if part_name in ["windshield", "rear_window", "roof"]:
                                    threshold_y = y1 + int(h_bbox * 0.35)
                                    filtered_pts = pts_flat[pts_flat[:, 1] < threshold_y]
                                elif part_name in ["front_bumper", "rear_bumper", "front_left_wheel", "front_right_wheel", "rear_left_wheel", "rear_right_wheel"]:
                                    threshold_y = y1 + int(h_bbox * 0.50)
                                    filtered_pts = pts_flat[pts_flat[:, 1] > threshold_y]
                                else:
                                    filtered_pts = pts_flat
                                    
                                if len(filtered_pts) >= 3:
                                    M = cv2.moments(filtered_pts.reshape((-1, 1, 2)))
                                    if M["m00"] > 0:
                                        cx = int(M["m10"] / M["m00"])
                                        cy = int(M["m01"] / M["m00"])
                                    else:
                                        cx = int(np.mean(filtered_pts[:, 0]))
                                        cy = int(np.mean(filtered_pts[:, 1]))
                                else:
                                    M = cv2.moments(best_contour)
                                    if M["m00"] > 0:
                                        cx = int(M["m10"] / M["m00"])
                                        cy = int(M["m01"] / M["m00"])
                        except Exception:
                            pass
                            
                    # Center label box at (cx, cy)
                    lx = int(cx - tw / 2)
                    ly = int(cy + th / 2)
                    
                    h_img, w_img = overlay.shape[:2]
                    lx = max(10, min(lx, w_img - tw - 10))
                    ly = max(th + 10, min(ly, h_img - 10))
                    
                    cv2.rectangle(overlay, (lx - 4, ly - th - 6), (lx + tw + 4, ly + 2), color, -1)
                    cv2.putText(overlay, label, (lx, ly - 2),
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                                
                # Add header info
                h, w = overlay.shape[:2]
                cv2.rectangle(overlay, (0, 0), (w, 40), (20, 20, 20), -1)
                header_text = f"Parts: {len(parts)} | Model: YOLO26m-seg | Image: {img_path.name}"
                cv2.putText(overlay, header_text, (15, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                cv2.imwrite(str(overlay_path), overlay)
                
            print(f"[{i:02d}/{len(image_paths)}] processed {img_path.name} in {elapsed_ms:.1f}ms - {len(parts)} parts detected")
            
        except Exception as e:
            print(f"❌ Failed to process {img_path.name}: {e}")
            stats["failed"] += 1
            
    t_elapsed = time.time() - t_start
    avg_conf = stats["total_confidence"] / max(stats["total_parts_detected"], 1)
    
    print()
    print("=" * 80)
    print("BATCH METRICS RESULTS")
    print("=" * 80)
    print(f"Total processed           : {stats['processed']}")
    print(f"Total failures            : {stats['failed']}")
    print(f"Total parts detected      : {stats['total_parts_detected']}")
    print(f"Avg parts per image       : {stats['total_parts_detected'] / max(stats['processed'], 1):.2f}")
    print(f"Avg detection confidence  : {avg_conf:.1%}")
    print(f"Total execution time      : {t_elapsed:.2f} seconds")
    print()
    print("Part Frequency Breakdown:")
    for name, freq in sorted(stats["parts_frequency"].items(), key=lambda x: x[1], reverse=True):
        print(f"  - {name:<25}: {freq:<4} (found in {freq/stats['processed']:.1%} of images)")
        
    print()
    print(f"✓ Premium overlay visualizations written to: {output_dir}")
    print("=" * 80)

if __name__ == "__main__":
    run_m3_batch_validation()
