#!/usr/bin/env python3
"""
M4 Damage Segmentation Pipeline Manual verification and Quality Checking runner
==============================================================================
Loads the active training checkpoint weights (best.pt) or fallbacks dynamically,
runs validation images through the M3 + M4 pipeline, generates segment/bounding box overlays,
and saves result logs for manual validation.
"""

import sys
import time
import os
from pathlib import Path
import cv2
import numpy as np
import json

# Initialize path to backend root
BACKEND = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND))

from app.services.part_segmenter import PartSegmenter
from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced

def run_m4_manual_test():
    print("=" * 80)
    print("M4 PIPELINE MANUAL VERIFICATION & VISUALIZATION GENERATOR")
    print("=" * 80)
    print()

    # Define paths
    val_images_dir = BACKEND / "datasets" / "prepared" / "damage_detection" / "val" / "images"
    output_dir = BACKEND / "output" / "m4_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not val_images_dir.exists():
        print(f"❌ Validation images directory not found at: {val_images_dir}")
        return

    image_paths = sorted(val_images_dir.glob("*.jpg"))
    print(f"Found {len(image_paths)} images in the validation set.")
    print()

    # Instantiate M3 and M4 services
    print("Initializing services...")
    segmenter = PartSegmenter()
    analyzer = DamageAnalyzerEnhanced()

    # Log loaded models
    m3_model_name = Path(segmenter.model.ckpt_path).name if (hasattr(segmenter, 'model') and segmenter.model is not None) else "heuristic"
    print(f"M3 Part Segmenter Loaded: {m3_model_name} ({segmenter.model_type})")
    print(f"M4 Damage Analyzer Loaded: {analyzer.active_model} ({analyzer._model_type})")
    print(f"Model path: {analyzer._loaded_model_path}")
    print()

    # Color map for damage classes
    damage_colors = {
        "broken-part":      (0, 0, 255),      # Red
        "major-damage":     (128, 0, 128),     # Purple
        "windscreen-damage":(255, 0, 0),       # Blue
        "dent":             (0, 165, 255),     # Orange
        "paint-damage":     (255, 255, 0),     # Cyan
        "light-damage":     (0, 255, 0),       # Green
        "scratch":          (0, 255, 255),     # Yellow
    }
    default_color = (128, 128, 128)

    severity_colors = {
        "negligible": (0, 255, 0),
        "minor":      (0, 255, 0),
        "moderate":   (0, 165, 255),
        "severe":     (0, 0, 255),
    }

    # Run on a batch of test images (e.g., first 10, or up to 20 images)
    max_images = min(15, len(image_paths))
    processed_count = 0
    total_damages_detected = 0

    print(f"Starting processing for first {max_images} validation images...")
    print("-" * 80)

    for idx, img_path in enumerate(image_paths[:max_images], 1):
        t0 = time.time()
        try:
            # 1. Load image
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"❌ Failed to load image {img_path.name}")
                continue

            # 2. Run M3 vehicle parts segmenter
            parts_result = segmenter.segment(img)
            parts = parts_result.get("parts", [])

            # 3. Run M4 damage analyzer
            result = analyzer.analyze(img, parts=parts)
            damages = result.get("damages", [])
            severity_info = result.get("severity", {})

            elapsed_ms = (time.time() - t0) * 1000
            processed_count += 1
            total_damages_detected += len(damages)

            # 4. Draw overlays (simulate modules.py overlay generator)
            overlay = img.copy()

            for d_idx, dmg in enumerate(damages):
                polygon = dmg.get("polygon", [])
                bbox = dmg.get("bounding_box", [])
                damage_class = dmg.get("damage_class", dmg.get("damage_type", "unknown"))
                confidence = dmg.get("confidence", 0)
                part_name = dmg.get("part_name", "unknown")
                dmg_type = dmg.get("damage_type", "unknown")

                color = damage_colors.get(damage_class, default_color)

                # Draw polygon mask if available
                if polygon and len(polygon) >= 3:
                    pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
                    overlay_temp = overlay.copy()
                    cv2.fillPoly(overlay_temp, [pts], color)
                    cv2.addWeighted(overlay_temp, 0.25, overlay, 0.75, 0, overlay)
                    cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=2)

                    # Label position at polygon centroid
                    M = cv2.moments(pts)
                    if M["m00"] > 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                    elif bbox and len(bbox) >= 4:
                        cx = int((bbox[0] + bbox[2]) // 2)
                        cy = int((bbox[1] + bbox[3]) // 2)
                    else:
                        cx, cy = 50, 50 + d_idx * 30
                elif bbox and len(bbox) >= 4:
                    # Fallback to bbox
                    x1, y1, x2, y2 = map(int, bbox)
                    overlay_temp = overlay.copy()
                    cv2.rectangle(overlay_temp, (x1, y1), (x2, y2), color, -1)
                    cv2.addWeighted(overlay_temp, 0.2, overlay, 0.8, 0, overlay)
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                else:
                    continue

                # Add labels
                label = f"#{d_idx+1} {dmg_type}"
                label2 = f"{confidence:.0%} | {part_name}"
                font_scale = 0.40

                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                lx = max(0, min(cx - tw // 2, overlay.shape[1] - tw - 4))
                ly = max(th + 4, cy - 10)
                cv2.rectangle(overlay, (lx, ly - th - 4), (lx + tw + 4, ly + 2), color, -1)
                cv2.putText(overlay, label, (lx + 2, ly - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, lineType=cv2.LINE_AA)

                (tw2, th2), _ = cv2.getTextSize(label2, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, 1)
                lx2 = max(0, min(cx - tw2 // 2, overlay.shape[1] - tw2 - 4))
                ly2 = ly + 4
                cv2.rectangle(overlay, (lx2, ly2), (lx2 + tw2 + 4, ly2 + th2 + 6), color, -1)
                cv2.putText(overlay, label2, (lx2 + 2, ly2 + th2 + 3),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.85, (255, 255, 255), 1, lineType=cv2.LINE_AA)

            # Draw header bar
            h, w = overlay.shape[:2]
            severity_level = severity_info.get("severity_level", "unknown")
            severity_score = severity_info.get("severity_score", 0)
            sev_color = severity_colors.get(severity_level, (128, 128, 128))

            cv2.rectangle(overlay, (0, 0), (w, 45), (0, 0, 0), -1)
            cv2.rectangle(overlay, (10, 10), (10 + int(severity_score * 200), 30), sev_color, -1)
            cv2.rectangle(overlay, (10, 10), (210, 30), (255, 255, 255), 2)

            model_used = result.get("model_used", "unknown")
            header = f"Damages: {len(damages)} | Severity: {severity_level.upper()} ({severity_score:.2f}) | Model: {model_used}"
            cv2.putText(overlay, header, (220, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, lineType=cv2.LINE_AA)

            # Save visual output overlay to disk
            out_img_path = output_dir / f"{img_path.stem}_m4_test_overlay.jpg"
            cv2.imwrite(str(out_img_path), overlay)

            # Print stats
            print(f"[{idx:02d}/{max_images}] Processed {img_path.name} in {elapsed_ms:.1f}ms — Detected {len(damages)} damages. Severity: {severity_level} ({severity_score:.2f})")
            if damages:
                for d_idx, dmg in enumerate(damages):
                    print(f"   - Damage #{d_idx+1}: {dmg['damage_type']} ({dmg['confidence']:.1%}) on Part: {dmg['part_name']}")
        except Exception as e:
            print(f"❌ Failed to process {img_path.name}: {e}")

    print("-" * 80)
    print("M4 Manual Verification Run Complete!")
    print(f"Successfully processed {processed_count} images.")
    print(f"Total damages detected: {total_damages_detected}")
    print(f"✓ Visualization overlay files written to: {output_dir}")
    print("=" * 80)

if __name__ == "__main__":
    run_m4_manual_test()
