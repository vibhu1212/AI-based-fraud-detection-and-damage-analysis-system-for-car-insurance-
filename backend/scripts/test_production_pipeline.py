"""
Test Complete Production Pipeline with Enhanced Modules
Tests M0 → M2 → M3 → M4 (Enhanced) → M5 (Depth) → M6 (V3) → M7 (Enhanced with LLM)
"""
import sys
import cv2
import json
import argparse
import numpy as np
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.pipeline.orchestrator import PipelineOrchestrator


def _sanitize(obj):
    """Recursively convert numpy types to native Python types."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def test_production_pipeline(image_path: str, openrouter_api_key: str = None):
    """Test the complete production pipeline."""
    print("=" * 80)
    print("PRODUCTION PIPELINE TEST")
    print("=" * 80)
    print(f"Image: {image_path}")
    print(f"LLM Enabled: {bool(openrouter_api_key)}")
    print()

    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Failed to load image: {image_path}")
        return

    h, w = image.shape[:2]
    print(f"✓ Image loaded: {w}x{h} pixels")
    print()

    # Create orchestrator
    orchestrator = PipelineOrchestrator()

    # Run pipeline with all modules
    config = {}
    if openrouter_api_key:
        config["openrouter_api_key"] = openrouter_api_key

    print("Running pipeline...")
    print("-" * 80)

    result = orchestrator.run(
        image=image,
        modules=["M0", "M2", "M3", "M4", "M5", "M6", "M7"],
        config=config,
    )

    print()
    print("=" * 80)
    print("PIPELINE RESULTS")
    print("=" * 80)
    print()

    # Overall status
    print(f"Status: {result['status'].upper()}")
    print(f"Total Time: {result['total_time_ms']}ms")
    print(f"Modules Executed: {', '.join(result['modules_executed'])}")
    if result['modules_failed']:
        print(f"⚠️  Modules Failed: {', '.join(result['modules_failed'])}")
    print()

    # M0 — Quality Gate
    if "quality_gate" in result:
        qg = result["quality_gate"]
        print("─" * 80)
        print("M0 — QUALITY GATE & PII MASKING")
        print("─" * 80)
        print(f"  Status: {'✓ PASSED' if qg.get('passed') else '✗ FAILED'}")
        print(f"  Blur Score: {qg.get('blur_score', 0):.2f}")
        print(f"  Exposure Score: {qg.get('exposure_score', 0):.2f}")
        print(f"  PII Found: {qg.get('pii_found', False)}")
        print(f"  Faces Detected: {qg.get('faces_detected', 0)}")
        print(f"  Plates Detected: {qg.get('plates_detected', 0)}")
        print(f"  Time: {qg.get('inference_time_ms', 0)}ms")
        print()

    # M2 — Vehicle ID
    if "vehicle_id" in result:
        vid = result["vehicle_id"]
        print("─" * 80)
        print("M2 — VEHICLE IDENTIFICATION")
        print("─" * 80)
        print(f"  Type: {vid.get('vehicle_type', 'unknown')}")
        print(f"  Confidence: {vid.get('confidence', 0):.2%}")
        print(f"  Display Name: {vid.get('display_name', 'N/A')}")
        print(f"  Time: {vid.get('inference_time_ms', 0)}ms")
        print()

    # M3 — Parts
    if "parts" in result:
        parts = result["parts"]
        print("─" * 80)
        print("M3 — PART SEGMENTATION")
        print("─" * 80)
        print(f"  Parts Detected: {len(parts)}")
        if parts:
            print(f"  Top Parts:")
            for i, part in enumerate(parts[:5], 1):
                if isinstance(part, dict):
                    print(f"    {i}. {part.get('name', 'unknown')} "
                          f"(conf: {part.get('confidence', 0):.2%})")
        print()

    # M4 — Damages (Enhanced)
    if "damages" in result:
        damages = result["damages"]
        severity = result.get("severity", {})
        print("─" * 80)
        print("M4 — DAMAGE ANALYSIS (ENHANCED)")
        print("─" * 80)
        print(f"  Total Damages: {len(damages)}")
        print(f"  Severity Level: {severity.get('severity_level', 'unknown').upper()}")
        print(f"  Severity Score: {severity.get('severity_score', 0):.4f}")
        print(f"  Total Area: {severity.get('total_area_percentage', 0):.2f}%")
        print(f"  High Confidence: {severity.get('high_confidence_damages', 0)}")
        print(f"  Avg Confidence: {severity.get('avg_confidence', 0):.2%}")
        
        if severity.get('critical_parts_affected'):
            print(f"  Critical Parts: {', '.join(severity['critical_parts_affected'])}")
        
        if damages:
            print(f"\n  Detected Damages:")
            for i, dmg in enumerate(damages, 1):
                print(f"    {i}. {dmg.get('damage_type', 'unknown')} on {dmg.get('part', 'unknown')}")
                print(f"       Severity: {dmg.get('severity', 'unknown')} "
                      f"(score: {dmg.get('severity_score', 0):.3f})")
                print(f"       Confidence: {dmg.get('confidence', 0):.2%}")
                print(f"       Area: {dmg.get('area_percentage', 0):.2f}%")
        print()

    # M5 — Depth Estimation
    if "depth_estimation" in result:
        depth = result["depth_estimation"]
        print("─" * 80)
        print("M5 — 3D DEPTH ESTIMATION")
        print("─" * 80)
        print(f"  Method: {depth.get('method', 'unknown')}")
        print(f"  Max Depth: {depth.get('max_deformation_depth_mm', 0):.2f} mm")
        print(f"  Total Volume: {depth.get('total_volume_cm3', 0):.3f} cm³")
        print(f"  Damages Measured: {depth.get('num_damages_measured', 0)}")
        print(f"  Time: {depth.get('inference_time_ms', 0)}ms")
        
        if depth.get('per_damage'):
            print(f"\n  Per-Damage Depth:")
            for pd in depth['per_damage'][:5]:
                print(f"    • {pd.get('damage_type', 'unknown')}: "
                      f"{pd.get('deformation_depth_mm', 0):.2f} mm, "
                      f"{pd.get('damage_volume_cm3', 0):.3f} cm³")
        print()

    # M6 — Cost Estimation (V3)
    if "cost" in result:
        cost = result["cost"]
        print("─" * 80)
        print("M6 — COST ESTIMATION (ENHANCED V3)")
        print("─" * 80)
        print(f"  Base Total: ₹{cost.get('base_total', 0):,.2f}")
        print(f"  Parts Cost: ₹{cost.get('parts_cost', 0):,.2f}")
        print(f"  Labor Cost: ₹{cost.get('labor_cost', 0):,.2f}")
        print(f"  Severity Markup: ₹{cost.get('severity_markup', 0):,.2f} "
              f"({cost.get('severity_markup_percent', 0):.1f}%)")
        print(f"  FINAL TOTAL: ₹{cost.get('adjusted_total', 0):,.2f}")
        print(f"  Confidence Level: {cost.get('confidence_level', 'unknown').upper()}")
        print(f"  Vehicle Type: {cost.get('vehicle_type', 'unknown')}")
        print(f"  Time: {cost.get('inference_time_ms', 0)}ms")
        
        if cost.get('cost_breakdown'):
            print(f"\n  Cost Breakdown:")
            for item in cost['cost_breakdown'][:5]:
                print(f"    • {item.get('damage_type', 'unknown')} on {item.get('part', 'unknown')}")
                print(f"      Parts: ₹{item.get('parts_cost', 0):,.2f}, "
                      f"Labor: ₹{item.get('labor_cost', 0):,.2f}, "
                      f"Total: ₹{item.get('total_cost', 0):,.2f}")
        print()

    # M7 — Report Generation (Enhanced)
    if "report" in result:
        report = result["report"]
        print("─" * 80)
        print("M7 — REPORT GENERATION (ENHANCED)")
        print("─" * 80)
        print(f"  Version: {report.get('report_version', 'unknown')}")
        print(f"  LLM Enabled: {report.get('report_json', {}).get('metadata', {}).get('llm_enabled', False)}")
        print(f"  Time: {report.get('inference_time_ms', 0)}ms")
        
        if report.get('summary_text'):
            print(f"\n  AI Summary:")
            summary_lines = report['summary_text'].split('\n')
            for line in summary_lines[:3]:
                if line.strip():
                    print(f"    {line.strip()}")
        
        if report.get('recommendations'):
            print(f"\n  Recommendations:")
            for i, rec in enumerate(report['recommendations'][:3], 1):
                print(f"    {i}. {rec}")
        print()

    # Save results
    output_dir = Path(__file__).parent.parent / "output" / "production_pipeline_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save JSON
    json_path = output_dir / f"{Path(image_path).stem}_result.json"
    with open(json_path, "w") as f:
        # Remove base64 images for readability and convert numpy types
        result_copy = _sanitize(result.copy())
        if "quality_gate" in result_copy and "redacted_image_b64" in result_copy["quality_gate"]:
            result_copy["quality_gate"]["redacted_image_b64"] = "<base64_data>"
        if "report" in result_copy and "annotated_image_b64" in result_copy["report"]:
            result_copy["report"]["annotated_image_b64"] = "<base64_data>"
        
        json.dump(result_copy, f, indent=2)
    
    print(f"✓ Results saved to: {json_path}")

    # Save annotated image
    if "report" in result and "annotated_image_b64" in result["report"]:
        import base64
        img_data = base64.b64decode(result["report"]["annotated_image_b64"])
        img_path = output_dir / f"{Path(image_path).stem}_annotated.jpg"
        with open(img_path, "wb") as f:
            f.write(img_data)
        print(f"✓ Annotated image saved to: {img_path}")

    print()
    print("=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test production pipeline")
    parser.add_argument("image", help="Path to test image")
    parser.add_argument("--api-key", help="OpenRouter API key for LLM-powered reports")
    
    args = parser.parse_args()
    
    test_production_pipeline(args.image, args.api_key)
