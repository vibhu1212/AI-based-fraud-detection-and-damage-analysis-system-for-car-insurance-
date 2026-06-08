#!/usr/bin/env python3
import sys
from pathlib import Path
import cv2

BACKEND = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND))

from app.pipeline.orchestrator import PipelineOrchestrator

def main():
    print("=" * 80)
    print("TESTING PIPELINE ORCHESTRATOR")
    print("=" * 80)

    val_images_dir = BACKEND / "datasets" / "prepared" / "damage_detection" / "val" / "images"
    image_paths = sorted(val_images_dir.glob("*.jpg"))
    if not image_paths:
        print("❌ No validation images found.")
        return

    test_img_path = next((p for p in image_paths if "val_00008" in p.name), image_paths[0])
    print(f"Loading test image: {test_img_path}")
    image = cv2.imread(str(test_img_path))
    if image is None:
        print("❌ Failed to load image.")
        return

    print("Running PipelineOrchestrator...")
    orchestrator = PipelineOrchestrator()
    # Run all modules M0, M1, M2, M3, M4, M5, M6, M7
    result = orchestrator.run(image, modules=["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"])

    print("\nPipeline Result Summary:")
    print(f"Status: {result.get('status')}")
    print(f"Executed: {result.get('modules_executed')}")
    print(f"Failed: {result.get('modules_failed')}")
    print(f"Errors: {result.get('errors')}")
    print(f"Total time: {result.get('total_time_ms')} ms")

    print("\nVehicle ID Result (M2):")
    print(result.get("vehicle_id"))

    print("\nSeverity Result (M4):")
    print(result.get("severity"))

    print("\nCost Estimation Result (M6):")
    cost = result.get("cost")
    if cost:
        print(f"Base Total: {cost.get('base_total')}")
        print(f"Adjusted Total: {cost.get('adjusted_total')}")
        print(f"Breakdown count: {len(cost.get('cost_breakdown', []))}")
        for item in cost.get("cost_breakdown", [])[:3]:
            print(f"  - {item.get('part')} ({item.get('damage_type')}): total={item.get('total_cost')}")
    else:
        print("None")

    print("\nReport Result (M7):")
    report = result.get("report")
    if report:
        print(f"Version: {report.get('report_version')}")
        print(f"Decision: {report.get('decision')}")
        print(f"Recommendation: {report.get('recommendation')}")
        print("Report sections:", list(report.keys()))
    else:
        print("None")

    print("=" * 80)

if __name__ == "__main__":
    main()
