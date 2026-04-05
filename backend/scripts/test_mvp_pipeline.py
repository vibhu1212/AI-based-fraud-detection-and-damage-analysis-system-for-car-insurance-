"""
MVP Pipeline Test - Full M0-M2-M4 Integration
Tests the complete pipeline with trained models
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import json
import time
from app.services.pii_masker import redact
from app.services.vehicle_classifier import VehicleClassifier
from app.services.damage_analyzer import DamageAnalyzer

def test_mvp_pipeline(image_path: str, save_output: bool = True):
    """Test complete MVP pipeline: M0 → M2 → M4"""
    
    print("=" * 80)
    print("MVP PIPELINE TEST - M0 (PII) → M2 (Vehicle) → M4 (Damage)")
    print("=" * 80)
    print()
    
    # Load image
    img_path = Path(image_path)
    if not img_path.exists():
        print(f"❌ Image not found: {image_path}")
        return
    
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"❌ Failed to load image: {image_path}")
        return
    
    print(f"Image: {img_path.name}")
    print(f"Size: {img.shape[1]}x{img.shape[0]}")
    print()
    
    # Create output directory
    output_dir = Path("backend/output/mvp_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    # ========================================================================
    # M0: PII Masking (Damage-Aware)
    # ========================================================================
    print("─" * 80)
    print("M0: PII MASKING (DAMAGE-AWARE)")
    print("─" * 80)
    
    start = time.time()
    redacted_img, pii_metadata = redact(img.copy(), enable_damage_awareness=True)
    m0_time = time.time() - start
    
    print(f"✓ PII Masking complete ({m0_time:.2f}s)")
    print(f"  Faces: {pii_metadata['faces_blurred']}/{pii_metadata['faces_detected']}")
    print(f"  Plates: {pii_metadata['plates_blurred']}/{pii_metadata['plates_detected']}")
    print(f"  Damage regions: {pii_metadata['damage_regions']}")
    print(f"  Skipped (damage overlap): {pii_metadata['faces_skipped']} faces, {pii_metadata['plates_skipped']} plates")
    print()
    
    results['m0'] = {
        'time_ms': round(m0_time * 1000),
        'faces_detected': pii_metadata['faces_detected'],
        'faces_blurred': pii_metadata['faces_blurred'],
        'plates_detected': pii_metadata['plates_detected'],
        'plates_blurred': pii_metadata['plates_blurred'],
        'damage_regions': pii_metadata['damage_regions'],
        'damage_aware': pii_metadata['damage_aware']
    }
    
    if save_output:
        cv2.imwrite(str(output_dir / f"m0_redacted_{img_path.name}"), redacted_img)
        print(f"  → Saved: m0_redacted_{img_path.name}")
        print()
    
    # ========================================================================
    # M2: Vehicle Classification
    # ========================================================================
    print("─" * 80)
    print("M2: VEHICLE CLASSIFICATION")
    print("─" * 80)
    
    classifier = VehicleClassifier()
    
    start = time.time()
    vehicle_result = classifier.classify(redacted_img)
    m2_time = time.time() - start
    
    if vehicle_result is None:
        print(f"⚠ Vehicle Classification failed or unavailable")
        vehicle_result = {
            'vehicle_type': 'UNKNOWN',
            'confidence': 0.0,
            'raw_class': 'unknown',
            'display_name': 'Unknown'
        }
    
    print(f"✓ Vehicle Classification complete ({m2_time:.2f}s)")
    print(f"  Vehicle Type: {vehicle_result['vehicle_type']}")
    print(f"  Confidence: {vehicle_result['confidence']:.2%}")
    print(f"  Display Name: {vehicle_result.get('display_name', vehicle_result['vehicle_type'])}")
    print()
    
    results['m2'] = {
        'time_ms': round(m2_time * 1000),
        'vehicle_type': vehicle_result['vehicle_type'],
        'confidence': vehicle_result['confidence'],
        'display_name': vehicle_result.get('display_name', vehicle_result['vehicle_type'])
    }
    
    # ========================================================================
    # M4: Damage Detection & Analysis
    # ========================================================================
    print("─" * 80)
    print("M4: DAMAGE DETECTION & ANALYSIS")
    print("─" * 80)
    
    analyzer = DamageAnalyzer()
    
    start = time.time()
    damage_result = analyzer.analyze(redacted_img)
    m4_time = time.time() - start
    
    print(f"✓ Damage Analysis complete ({m4_time:.2f}s)")
    print(f"  Damages detected: {damage_result['total_damages']}")
    print(f"  Severity: {damage_result['severity']['severity_level']} ({damage_result['severity']['severity_score']:.2f})")
    print(f"  Total area: {damage_result['severity']['total_area_percentage']:.1f}%")
    print(f"  Model: {damage_result['model_used']}")
    print()
    
    if damage_result['damages']:
        print("  Damage Details:")
        for i, dmg in enumerate(damage_result['damages'][:5], 1):  # Show top 5
            print(f"    {i}. {dmg['damage_type']} - {dmg['severity']} (conf: {dmg['confidence']:.2f}, area: {dmg['area_percentage']:.1f}%)")
        if len(damage_result['damages']) > 5:
            print(f"    ... and {len(damage_result['damages']) - 5} more")
        print()
    
    results['m4'] = {
        'time_ms': round(m4_time * 1000),
        'total_damages': damage_result['total_damages'],
        'severity_level': damage_result['severity']['severity_level'],
        'severity_score': damage_result['severity']['severity_score'],
        'model_used': damage_result['model_used'],
        'damages': damage_result['damages'][:10]  # Top 10 for JSON
    }
    
    # Draw damage bounding boxes on redacted image
    if save_output and damage_result['damages']:
        annotated_img = redacted_img.copy()
        for dmg in damage_result['damages']:
            x1, y1, x2, y2 = map(int, dmg['bounding_box'])
            color = (0, 0, 255) if dmg['severity'] == 'severe' else (0, 165, 255) if dmg['severity'] == 'moderate' else (0, 255, 0)
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
            label = f"{dmg['damage_type']} ({dmg['confidence']:.2f})"
            cv2.putText(annotated_img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        cv2.imwrite(str(output_dir / f"m4_annotated_{img_path.name}"), annotated_img)
        print(f"  → Saved: m4_annotated_{img_path.name}")
        print()
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("=" * 80)
    print("MVP PIPELINE SUMMARY")
    print("=" * 80)
    
    total_time = m0_time + m2_time + m4_time
    print(f"Total processing time: {total_time:.2f}s")
    print(f"  M0 (PII Masking): {m0_time:.2f}s ({m0_time/total_time*100:.1f}%)")
    print(f"  M2 (Vehicle Classification): {m2_time:.2f}s ({m2_time/total_time*100:.1f}%)")
    print(f"  M4 (Damage Analysis): {m4_time:.2f}s ({m4_time/total_time*100:.1f}%)")
    print()
    
    print(f"Vehicle: {vehicle_result['vehicle_type']} ({vehicle_result['confidence']:.1%})")
    print(f"Damages: {damage_result['total_damages']} detected")
    print(f"Severity: {damage_result['severity']['severity_level']} ({damage_result['severity']['severity_score']:.2f})")
    print(f"PII Protected: {pii_metadata['faces_blurred']} faces, {pii_metadata['plates_blurred']} plates")
    print()
    
    results['summary'] = {
        'total_time_ms': round(total_time * 1000),
        'vehicle_type': vehicle_result['vehicle_type'],
        'total_damages': damage_result['total_damages'],
        'severity_level': damage_result['severity']['severity_level'],
        'pii_protected': pii_metadata['faces_blurred'] + pii_metadata['plates_blurred']
    }
    
    # Save JSON results
    if save_output:
        json_path = output_dir / f"results_{img_path.stem}.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"✓ Results saved to: {json_path}")
        print()
    
    print("=" * 80)
    print("✓ MVP PIPELINE TEST COMPLETE")
    print("=" * 80)
    
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_mvp_pipeline.py <image_path>")
        print()
        print("Example:")
        print('  python test_mvp_pipeline.py "C:\\path\\to\\damaged_car.jpg"')
        sys.exit(1)
    
    image_path = sys.argv[1]
    test_mvp_pipeline(image_path)
