"""
Complete Production Pipeline Test
Tests the entire M0 → M2 → M3 → M4 → M5 → M6 → M7 pipeline with enhanced modules
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from datetime import datetime
import json

# Import enhanced services
from app.services.quality_gate_enhanced import EnhancedQualityGateValidator
from app.services.pii_masker import redact, image_to_b64
from app.services.vehicle_classifier import VehicleClassifier
from app.services.part_segmenter import PartSegmenter
from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced
from app.services.cost_estimator_v3 import CostEstimatorV3
from app.services.report_generator_enhanced import ReportGeneratorEnhanced


def run_complete_pipeline(image_path: str, openrouter_api_key: str):
    """Run the complete production pipeline on a single image."""
    
    print("="*80)
    print("COMPLETE PRODUCTION PIPELINE TEST")
    print("="*80)
    print()
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Failed to load image: {image_path}")
        return None
    
    print(f"Image: {Path(image_path).name}")
    print(f"Size: {image.shape[1]}x{image.shape[0]}")
    print()
    
    pipeline_start = datetime.now()
    results = {}
    
    # ========================================================================
    # M0: Quality Gate + PII Masking
    # ========================================================================
    print("█"*80)
    print("M0: QUALITY GATE + PII MASKING")
    print("█"*80)
    
    try:
        validator = EnhancedQualityGateValidator()
        quality = validator.validate_photo(image)
        
        redacted_img, pii_meta = redact(image)
        
        m0_result = {
            **quality,
            **pii_meta,
            "status": "passed" if quality.get("passed") else "failed",
        }
        
        results["m0"] = m0_result
        processed_image = redacted_img
        
        print(f"✓ Quality: {'PASSED' if quality.get('passed') else 'FAILED'}")
        print(f"  Blur score: {quality.get('blur_score', 0):.2f}")
        print(f"  Exposure score: {quality.get('exposure_score', 0):.2f}")
        print(f"  PII found: {pii_meta.get('pii_found', False)}")
        print(f"  Faces: {pii_meta.get('faces_detected', 0)}, Plates: {pii_meta.get('plates_detected', 0)}")
        print()
        
    except Exception as e:
        print(f"❌ M0 failed: {e}")
        processed_image = image
        results["m0"] = {"status": "error", "error": str(e)}
    
    # ========================================================================
    # M2: Vehicle Classification
    # ========================================================================
    print("█"*80)
    print("M2: VEHICLE CLASSIFICATION")
    print("█"*80)
    
    try:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            cv2.imwrite(tmp.name, processed_image)
            tmp_path = tmp.name
        
        try:
            classifier = VehicleClassifier()
            m2_result = classifier.classify(tmp_path)
            
            if m2_result is None:
                m2_result = {
                    "vehicle_type": "Car",
                    "confidence": 0.0,
                    "status": "model_not_available"
                }
        finally:
            Path(tmp_path).unlink(missing_ok=True)
        
        results["m2"] = m2_result
        
        print(f"✓ Vehicle: {m2_result.get('vehicle_type', 'Unknown')}")
        print(f"  Confidence: {m2_result.get('confidence', 0):.2%}")
        print()
        
    except Exception as e:
        print(f"❌ M2 failed: {e}")
        results["m2"] = {"vehicle_type": "Car", "confidence": 0.0, "status": "error"}
    
    # ========================================================================
    # M3: Part Segmentation
    # ========================================================================
    print("█"*80)
    print("M3: PART SEGMENTATION")
    print("█"*80)
    
    try:
        segmenter = PartSegmenter()
        m3_result = segmenter.segment(processed_image)
        
        results["m3"] = m3_result
        parts = m3_result.get("parts", [])
        
        print(f"✓ Parts detected: {len(parts)}")
        if parts:
            part_names = [p.get("name") for p in parts[:5]]
            print(f"  Top 5: {', '.join(part_names)}")
        print()
        
    except Exception as e:
        print(f"❌ M3 failed: {e}")
        results["m3"] = {"parts": [], "status": "error"}
        parts = []
    
    # ========================================================================
    # M4: Damage Detection (Enhanced)
    # ========================================================================
    print("█"*80)
    print("M4: DAMAGE DETECTION (ENHANCED)")
    print("█"*80)
    
    try:
        analyzer = DamageAnalyzerEnhanced(min_confidence=0.40)
        m4_result = analyzer.analyze(processed_image, parts=parts)
        
        results["m4"] = m4_result
        damages = m4_result.get("damages", [])
        severity = m4_result.get("severity", {})
        
        print(f"✓ Damages detected: {len(damages)}")
        print(f"  Severity: {severity.get('severity_level', 'unknown')} ({severity.get('severity_score', 0):.2f})")
        print(f"  High confidence: {severity.get('high_confidence_damages', 0)}")
        print(f"  Avg confidence: {severity.get('avg_confidence', 0):.2%}")
        
        if damages:
            damage_types = {}
            for d in damages:
                dt = d.get("damage_type")
                damage_types[dt] = damage_types.get(dt, 0) + 1
            print(f"  Types: {', '.join(f'{k}({v})' for k, v in damage_types.items())}")
        print()
        
    except Exception as e:
        print(f"❌ M4 failed: {e}")
        results["m4"] = {"damages": [], "severity": {}, "status": "error"}
        damages = []
        severity = {}
    
    # ========================================================================
    # M5: Volume Quantification (Skipped - requires depth estimation)
    # ========================================================================
    print("█"*80)
    print("M5: VOLUME QUANTIFICATION (SKIPPED)")
    print("█"*80)
    print("⚠️  M5 requires depth estimation - skipped for single image")
    print()
    
    results["m5"] = {"status": "skipped", "note": "Requires depth estimation"}
    
    # ========================================================================
    # M6: Cost Estimation (Enhanced V3)
    # ========================================================================
    print("█"*80)
    print("M6: COST ESTIMATION (ENHANCED V3)")
    print("█"*80)
    
    try:
        estimator = CostEstimatorV3()
        
        vehicle_type = results["m2"].get("vehicle_type", "Car")
        vehicle_conf = results["m2"].get("confidence", 1.0)
        
        m6_result = estimator.estimate_with_severity(
            vehicle_type=vehicle_type,
            damages=damages,
            severity=severity,
            vehicle_confidence=vehicle_conf
        )
        
        results["m6"] = m6_result
        
        print(f"✓ Cost estimation complete")
        print(f"  Vehicle: {m6_result.get('vehicle_type')} (multiplier: {m6_result.get('vehicle_multiplier')}x)")
        print(f"  Parts cost: ₹{m6_result.get('parts_cost', 0):,.0f}")
        print(f"  Labor cost: ₹{m6_result.get('labor_cost', 0):,.0f}")
        print(f"  Base total: ₹{m6_result.get('base_total', 0):,.0f}")
        print(f"  Severity markup ({m6_result.get('severity_markup_percent', 0)}%): ₹{m6_result.get('severity_markup', 0):,.0f}")
        print(f"  TOTAL ESTIMATE: ₹{m6_result.get('adjusted_total', 0):,.0f}")
        print()
        
    except Exception as e:
        print(f"❌ M6 failed: {e}")
        import traceback
        traceback.print_exc()
        results["m6"] = {"total_cost": 0, "status": "error"}
    
    # ========================================================================
    # M7: Report Generation (Enhanced with LLM)
    # ========================================================================
    print("█"*80)
    print("M7: REPORT GENERATION (ENHANCED WITH LLM)")
    print("█"*80)
    
    try:
        reporter = ReportGeneratorEnhanced(openrouter_api_key=openrouter_api_key)
        
        m7_result = reporter.generate(
            image=processed_image,
            quality_gate=results.get("m0", {}),
            vehicle_id=results.get("m2", {}),
            parts=parts,
            damages=damages,
            severity=severity,
            cost_estimate=results.get("m6", {}),
            volume_data=results.get("m5"),
        )
        
        results["m7"] = m7_result
        
        print(f"✓ Report generated")
        print(f"  Report ID: {m7_result['report_json']['metadata']['report_id']}")
        print(f"  LLM enabled: {m7_result['report_json']['metadata']['llm_enabled']}")
        print()
        print("Summary:")
        print("-" * 80)
        print(m7_result.get("summary_text", "No summary"))
        print()
        print("Recommendations:")
        print("-" * 80)
        for i, rec in enumerate(m7_result.get("recommendations", []), 1):
            print(f"{i}. {rec}")
        print()
        
    except Exception as e:
        print(f"❌ M7 failed: {e}")
        import traceback
        traceback.print_exc()
        results["m7"] = {"status": "error"}
    
    # ========================================================================
    # Pipeline Summary
    # ========================================================================
    pipeline_time = (datetime.now() - pipeline_start).total_seconds()
    
    print("="*80)
    print("PIPELINE COMPLETE")
    print("="*80)
    print(f"Total time: {pipeline_time:.2f}s")
    print()
    print("Module Status:")
    for module in ["m0", "m2", "m3", "m4", "m5", "m6", "m7"]:
        status = "✓" if module in results and results[module].get("status") != "error" else "✗"
        print(f"  {status} {module.upper()}")
    print()
    
    # Save results
    output_dir = Path("backend/output/complete_pipeline")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_name = Path(image_path).stem
    
    # Save JSON
    json_path = output_dir / f"{image_name}_complete_{timestamp}.json"
    with open(json_path, 'w') as f:
        # Remove base64 images for JSON
        results_copy = json.loads(json.dumps(results, default=str))
        if "m7" in results_copy and "annotated_image_b64" in results_copy["m7"]:
            results_copy["m7"]["annotated_image_b64"] = "<base64_data_removed>"
        json.dump(results_copy, f, indent=2)
    
    print(f"✓ Results saved: {json_path}")
    
    # Save annotated image
    if "m7" in results and "annotated_image_b64" in results["m7"]:
        import base64
        img_data = base64.b64decode(results["m7"]["annotated_image_b64"])
        img_path = output_dir / f"{image_name}_annotated_{timestamp}.jpg"
        with open(img_path, 'wb') as f:
            f.write(img_data)
        print(f"✓ Annotated image saved: {img_path}")
    
    print()
    return results


def main():
    """Main test function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test complete production pipeline")
    parser.add_argument("image", type=str, help="Path to test image")
    parser.add_argument("--api-key", type=str, 
                       default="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",
                       help="OpenRouter API key for M7 LLM")
    
    args = parser.parse_args()
    
    if not Path(args.image).exists():
        print(f"❌ Image not found: {args.image}")
        return
    
    run_complete_pipeline(args.image, args.api_key)


if __name__ == "__main__":
    main()
