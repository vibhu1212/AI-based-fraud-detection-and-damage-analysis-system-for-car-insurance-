"""
InsurAI Pipeline — QuickShare Batch Analysis & Verification Script
Processes all 99 images in datasets/QuickShare_2603162320, generates annotated outputs,
and compiles a high-fidelity performance and failure report.
"""
import sys
import os
import time
import json
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

# Setup project root import path
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import base64

# Import the orchestrator
from app.pipeline.orchestrator import PipelineOrchestrator

def b64_to_image(b64_str: str) -> np.ndarray:
    """Decode base64 string to BGR image."""
    img_bytes = base64.b64decode(b64_str)
    nparr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def main():
    print("=" * 80)
    print("      InsurAI Pipeline: QuickShare Batch Evaluation & Verification")
    print("=" * 80)
    
    # 1. Define paths
    quickshare_dir = ROOT_DIR.parent / "datasets" / "QuickShare_2603162320"
    output_dir = ROOT_DIR / "output" / "quickshare_analysis"
    annotated_dir = output_dir / "annotated_images"
    reports_dir = output_dir / "reports"
    
    annotated_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"✓ Input Directory: {quickshare_dir}")
    print(f"✓ Output Directory: {output_dir}")
    
    # 2. Get list of images
    image_paths = sorted(list(quickshare_dir.glob("*.jpg")))
    if not image_paths:
        print("❌ No images found in QuickShare directory!")
        sys.exit(1)
        
    print(f"✓ Found {len(image_paths)} images to process.")
    
    # 3. Initialize Orchestrator
    print("\n[Initializing Pipeline Orchestrator...]")
    orchestrator = PipelineOrchestrator()
    print("✓ Orchestrator ready.")
    
    # 4. Process each image
    all_results = []
    print("\n" + "-" * 80)
    print(f"{'Image ID':<25} | {'Vehicle Type':<12} | {'Damage Count':<12} | {'Severity':<10} | {'Estimated Cost':<15}")
    print("-" * 80)
    
    for i, img_path in enumerate(image_paths, 1):
        img_name = img_path.name
        
        # Read image
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"{img_name:<25} | ❌ FAILED TO LOAD IMAGE")
            continue
            
        try:
            start_t = time.time()
            # Run pipeline (skipping M5 depth)
            res = orchestrator.run(img, modules=["M0", "M1", "M2", "M3", "M4", "M6", "M7"])
            elapsed = time.time() - start_t
            
            # Extract details
            veh_info = res.get("vehicle_id", {})
            veh_type = veh_info.get("vehicle_type", "CAR")
            veh_conf = veh_info.get("confidence", 0.0)
            
            damages = res.get("damages", [])
            severity_info = res.get("severity", {})
            severity_level = severity_info.get("severity_level", "unknown")
            severity_score = severity_info.get("severity_score", 0.0)
            
            cost_info = res.get("cost", {})
            total_cost = cost_info.get("adjusted_total", 0.0)
            
            print(f"{img_name:<25} | {veh_type:<12} | {len(damages):<12} | {severity_level:<10} | ₹{total_cost:,.2f}")
            
            # Save annotated image
            # M0 outputs the redacted image in base64. Let's decode it to annotate.
            redacted_img = img
            if "quality_gate" in res and "redacted_image_b64" in res["quality_gate"]:
                try:
                    redacted_img = b64_to_image(res["quality_gate"]["redacted_image_b64"])
                except Exception:
                    pass
            
            # Draw bounding boxes and text overlays
            annotated_img = redacted_img.copy()
            for damage in damages:
                bbox = damage.get("bounding_box", [])
                if len(bbox) == 4:
                    x1, y1, x2, y2 = map(int, bbox)
                    dmg_type = damage.get("damage_type", "damage")
                    dmg_conf = damage.get("confidence", 0.0)
                    dmg_sev = damage.get("severity", "moderate")
                    
                    colors = {
                        "minor": (0, 255, 0),       # Green
                        "moderate": (0, 165, 255),   # Orange
                        "severe": (0, 0, 255),       # Red
                        "totalled": (128, 0, 128),   # Purple
                    }
                    color = colors.get(dmg_sev, (0, 165, 255))
                    
                    cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
                    label = f"{dmg_type} ({dmg_conf:.0%})"
                    cv2.putText(annotated_img, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # Overlay summary block
            overlay_x, overlay_y = 15, 30
            overlay_lines = [
                f"InsurAI Damage Report",
                f"Image: {img_name}",
                f"Vehicle: {veh_type} ({veh_conf:.1%})",
                f"Damages: {len(damages)} detected",
                f"Severity: {severity_level.upper()} ({severity_score:.2f})",
                f"Est. Cost: INR {total_cost:,.2f}",
                f"Inference Time: {elapsed:.2f}s"
            ]
            
            for line in overlay_lines:
                cv2.putText(annotated_img, line, (overlay_x, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                overlay_y += 22
                
            # Write annotated image to disk
            cv2.imwrite(str(annotated_dir / f"annotated_{img_name}"), annotated_img)
            
            # Save result entry
            all_results.append({
                "image_name": img_name,
                "vehicle_type": veh_type,
                "vehicle_confidence": veh_conf,
                "damage_count": len(damages),
                "severity_level": severity_level,
                "severity_score": severity_score,
                "total_cost": total_cost,
                "inference_time_seconds": elapsed,
                "damages_list": [
                    {
                        "type": d.get("damage_type"),
                        "part": d.get("part"),
                        "confidence": d.get("confidence"),
                        "bbox": d.get("bounding_box")
                    } for d in damages
                ]
            })
            
        except Exception as e:
            print(f"{img_name:<25} | ❌ PIPELINE ERROR: {e}")
            import traceback
            traceback.print_exc()
            
    # 5. Compile summary statistics and save JSON report
    total_processed = len(all_results)
    if total_processed > 0:
        avg_time = sum(r["inference_time_seconds"] for r in all_results) / total_processed
        total_estimated_costs = sum(r["total_cost"] for r in all_results)
        damages_by_type = {}
        vehicles_by_type = {}
        severity_by_level = {"minor": 0, "moderate": 0, "severe": 0, "unknown": 0}
        
        for r in all_results:
            v_type = r["vehicle_type"]
            vehicles_by_type[v_type] = vehicles_by_type.get(v_type, 0) + 1
            
            sev_level = r["severity_level"]
            severity_by_level[sev_level] = severity_by_level.get(sev_level, 0) + 1
            
            for d in r["damages_list"]:
                d_type = d["type"]
                damages_by_type[d_type] = damages_by_type.get(d_type, 0) + 1
                
        summary_stats = {
            "evaluation_timestamp": datetime.now().isoformat(),
            "total_images_processed": total_processed,
            "average_inference_time_seconds": avg_time,
            "total_estimated_costs_inr": total_estimated_costs,
            "vehicle_type_distribution": vehicles_by_type,
            "severity_distribution": severity_by_level,
            "damage_type_distribution": damages_by_type,
        }
        
        # Save JSON results
        report_data = {
            "summary": summary_stats,
            "detailed_results": all_results
        }
        
        with open(reports_dir / "quickshare_evaluation_report.json", "w") as f:
            json.dump(report_data, f, indent=4)
            
        print("\n" + "=" * 80)
        print("      QuickShare Evaluation Summary Report")
        print("=" * 80)
        print(f"✓ Total Images Processed: {total_processed}")
        print(f"✓ Average Processing Time: {avg_time:.2f} seconds")
        print(f"✓ Total Claims Estimated: ₹{total_estimated_costs:,.2f}")
        print("\n✓ Vehicle Type Counts:")
        for vt, cnt in vehicles_by_type.items():
            print(f"  - {vt}: {cnt}")
        print("\n✓ Severity Breakdown:")
        for sl, cnt in severity_by_level.items():
            print(f"  - {sl}: {cnt}")
        print("\n✓ Top 5 Detected Damage Types:")
        sorted_damages = sorted(damages_by_type.items(), key=lambda x: x[1], reverse=True)[:5]
        for dt, cnt in sorted_damages:
            print(f"  - {dt}: {cnt}")
        print("=" * 80)
        print(f"✓ All reports successfully compiled and saved to {reports_dir}")
        print("=" * 80)

if __name__ == "__main__":
    main()
