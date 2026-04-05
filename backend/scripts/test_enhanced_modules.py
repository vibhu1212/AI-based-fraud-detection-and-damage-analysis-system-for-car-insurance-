"""
Test Enhanced Production-Grade Modules
Tests M2, M4 (enhanced), and M5 (v3) with real images
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from datetime import datetime
import json
from ultralytics import YOLO
import torch

# Import enhanced services
from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced
from app.services.cost_estimator_v3 import CostEstimatorV3


def test_m2_vehicle_classification(image_path: str, model_path: str):
    """Test M2 Vehicle Classification"""
    print("\n" + "="*80)
    print("M2: VEHICLE CLASSIFICATION TEST")
    print("="*80)
    
    model_file = Path(model_path)
    if not model_file.exists():
        print(f"❌ Model not found: {model_path}")
        return None
    
    print(f"Model: {model_path}")
    print(f"Image: {Path(image_path).name}")
    
    model = YOLO(model_path)
    
    start_time = datetime.now()
    results = model.predict(
        source=image_path,
        conf=0.25,
        imgsz=224,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        verbose=False
    )
    inference_time = (datetime.now() - start_time).total_seconds()
    
    result = results[0]
    
    if hasattr(result, 'probs') and result.probs is not None:
        probs = result.probs.data.cpu().numpy()
        top5_indices = np.argsort(probs)[-5:][::-1]
        
        print(f"\n✓ Inference complete ({inference_time:.3f}s)")
        print(f"\nTop 5 Predictions:")
        for idx in top5_indices:
            class_name = model.names[idx]
            confidence = probs[idx]
            print(f"  {class_name}: {confidence:.2%}")
        
        top_class = model.names[top5_indices[0]]
        top_conf = probs[top5_indices[0]]
        
        # Confidence warning
        if top_conf < 0.70:
            print(f"\n⚠️  Low confidence warning: {top_conf:.2%} < 70%")
            print(f"   Consider top-2: {model.names[top5_indices[1]]} ({probs[top5_indices[1]]:.2%})")
        
        return {
            'vehicle_type': top_class,
            'confidence': float(top_conf),
            'inference_time': inference_time,
            'top5': [(model.names[i], float(probs[i])) for i in top5_indices]
        }
    else:
        print("❌ No classification results")
        return None


def test_m4_damage_detection_enhanced(image_path: str):
    """Test M4 Enhanced Damage Detection"""
    print("\n" + "="*80)
    print("M4: ENHANCED DAMAGE DETECTION TEST")
    print("="*80)
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Failed to load image: {image_path}")
        return None
    
    print(f"Image: {Path(image_path).name}")
    print(f"Using: DamageAnalyzerEnhanced (min_conf=0.40)")
    
    # Initialize enhanced analyzer
    analyzer = DamageAnalyzerEnhanced(min_confidence=0.40)
    
    # Run analysis
    result = analyzer.analyze(image)
    
    print(f"\n✓ Analysis complete ({result['inference_time_ms']}ms)")
    print(f"Model: {result['model_used']}")
    print(f"Confidence threshold: {result['confidence_threshold']}")
    
    if result['total_damages'] == 0:
        print("\n⚠ No damage detected (all detections filtered out)")
        return result
    
    print(f"\nDetected Damages: {result['total_damages']}")
    
    # Group by damage type
    damage_counts = {}
    for damage in result['damages']:
        dtype = damage['damage_type']
        if dtype not in damage_counts:
            damage_counts[dtype] = []
        damage_counts[dtype].append(damage)
    
    for damage_type, dmgs in sorted(damage_counts.items()):
        avg_conf = np.mean([d['confidence'] for d in dmgs])
        avg_area = np.mean([d['area_percentage'] for d in dmgs])
        print(f"  {damage_type}: {len(dmgs)}x (conf: {avg_conf:.2%}, area: {avg_area:.1f}%)")
    
    # Severity
    severity = result['severity']
    print(f"\nSeverity: {severity['severity_level']} (score: {severity['severity_score']:.2f})")
    print(f"  High confidence damages: {severity['high_confidence_damages']}")
    print(f"  Avg confidence: {severity['avg_confidence']:.2%}")
    
    return result


def test_m5_cost_estimation_v3(m2_result: dict, m4_result: dict):
    """Test M5 Enhanced Cost Estimation"""
    print("\n" + "="*80)
    print("M5: ENHANCED COST ESTIMATION TEST (V3)")
    print("="*80)
    
    if not m2_result or not m4_result:
        print("❌ Missing M2 or M4 results")
        return None
    
    vehicle_type = m2_result.get('vehicle_type', 'Car')
    vehicle_conf = m2_result.get('confidence', 1.0)
    damages = m4_result.get('damages', [])
    severity = m4_result.get('severity', {})
    
    # Initialize enhanced estimator
    estimator = CostEstimatorV3()
    
    # Estimate with severity
    result = estimator.estimate_with_severity(
        vehicle_type=vehicle_type,
        damages=damages,
        severity=severity,
        vehicle_confidence=vehicle_conf
    )
    
    print(f"\nVehicle: {result['vehicle_type']} (multiplier: {result['vehicle_multiplier']}x)")
    print(f"Damage count: {result['damage_count']}")
    print(f"Confidence level: {result['confidence_level']}")
    
    print(f"\nCost Breakdown:")
    for item in result['cost_breakdown']:
        print(f"  {item['damage_type']} ({item['part']}):")
        print(f"    Parts: ₹{item['parts_cost']:,.0f} | Labor: ₹{item['labor_cost']:,.0f} | Total: ₹{item['total_cost']:,.0f}")
        print(f"    Confidence: {item['confidence']:.2%} | Area: {item['area_percentage']:.1f}%")
    
    print(f"\nCost Summary:")
    print(f"  Parts cost: ₹{result['parts_cost']:,.0f}")
    print(f"  Labor cost: ₹{result['labor_cost']:,.0f}")
    print(f"  Base total: ₹{result['base_total']:,.0f}")
    print(f"  Severity markup ({result['severity_markup_percent']}%): ₹{result['severity_markup']:,.0f}")
    print(f"  TOTAL ESTIMATE: ₹{result['adjusted_total']:,.0f}")
    
    return result


def visualize_enhanced(image_path: str, m2_result: dict, m4_result: dict, m5_result: dict, output_path: str):
    """Create enhanced visualization"""
    img = cv2.imread(image_path)
    if img is None:
        return
    
    # Draw damages with enhanced info
    if m4_result and m4_result.get('damages'):
        for damage in m4_result['damages']:
            bbox = damage['bounding_box']
            x1, y1, x2, y2 = map(int, bbox)
            
            # Color based on severity
            severity = damage.get('severity', 'moderate')
            colors = {
                'minor': (0, 255, 0),  # Green
                'moderate': (0, 165, 255),  # Orange
                'severe': (0, 0, 255),  # Red
                'totalled': (128, 0, 128),  # Purple
            }
            color = colors.get(severity, (0, 165, 255))
            
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            # Label with confidence and area
            label = f"{damage['damage_type']} {damage['confidence']:.0%}"
            label2 = f"{damage['area_percentage']:.1f}% {severity}"
            
            cv2.putText(img, label, (x1, y1-25), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, color, 2)
            cv2.putText(img, label2, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.4, color, 1)
    
    # Add info overlay
    if m2_result:
        vehicle_text = f"Vehicle: {m2_result['vehicle_type']} ({m2_result['confidence']:.0%})"
        cv2.putText(img, vehicle_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (0, 255, 0), 2)
    
    if m4_result and m4_result.get('severity'):
        severity = m4_result['severity']
        severity_text = f"Severity: {severity['severity_level']} ({severity['severity_score']:.2f})"
        cv2.putText(img, severity_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (0, 255, 255), 2)
    
    if m5_result:
        cost_text = f"Est. Cost: Rs.{m5_result['adjusted_total']:,.0f}"
        cv2.putText(img, cost_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (255, 255, 0), 2)
    
    cv2.imwrite(output_path, img)


def main():
    """Main test function"""
    print("="*80)
    print("ENHANCED PRODUCTION-GRADE MODULE TESTING")
    print("="*80)
    print()
    
    # Configuration
    test_images_dir = Path(r"C:\Users\Abhinav Saini\OneDrive\Desktop\13.12.2025\QuickShare_2604041130")
    m2_model = "backend/runs/vehicle_classification/yolo11n_vehicle_v26/weights/best.pt"
    output_dir = Path("backend/output/enhanced_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check M2 model
    if not Path(m2_model).exists():
        print(f"❌ M2 model not found: {m2_model}")
        return
    
    # Get test images
    test_images = sorted(test_images_dir.glob("*.jpg"))[:5]
    
    if not test_images:
        print(f"❌ No images found in: {test_images_dir}")
        return
    
    print(f"Found {len(test_images)} test images")
    print()
    
    # Test each image
    all_results = []
    for image_path in test_images:
        print("\n" + "█"*80)
        print(f"TESTING IMAGE: {image_path.name}")
        print("█"*80)
        
        try:
            # Test M2
            m2_result = test_m2_vehicle_classification(str(image_path), m2_model)
            
            # Test M4 Enhanced
            m4_result = test_m4_damage_detection_enhanced(str(image_path))
            
            # Test M5 V3
            m5_result = test_m5_cost_estimation_v3(m2_result, m4_result)
            
            # Visualize
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            image_name = image_path.stem
            output_path = output_dir / f"{image_name}_enhanced_{timestamp}.jpg"
            visualize_enhanced(str(image_path), m2_result, m4_result, m5_result, str(output_path))
            
            print(f"\n✓ Annotated image saved: {output_path}")
            
            # Save JSON
            json_path = output_dir / f"{image_name}_enhanced_{timestamp}.json"
            results = {
                'image': str(image_path),
                'timestamp': timestamp,
                'm2_vehicle_classification': m2_result,
                'm4_damage_detection_enhanced': m4_result,
                'm5_cost_estimation_v3': m5_result
            }
            
            with open(json_path, 'w') as f:
                json.dump(results, f, indent=2)
            
            print(f"✓ Results saved: {json_path}")
            
            all_results.append(results)
            
        except Exception as e:
            print(f"\n❌ Error testing {image_path.name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Summary
    print("\n" + "="*80)
    print("TESTING SUMMARY")
    print("="*80)
    print(f"\nTotal images tested: {len(all_results)}")
    print(f"Output directory: {output_dir}")
    
    if all_results:
        total_damages = sum(r['m4_damage_detection_enhanced']['total_damages'] for r in all_results)
        total_cost = sum(r['m5_cost_estimation_v3']['adjusted_total'] for r in all_results)
        
        print(f"\nTotal damages detected: {total_damages}")
        print(f"Total estimated cost: ₹{total_cost:,.0f}")
        
        print("\nEnhancements Applied:")
        print("  ✓ M4: Confidence threshold (0.40)")
        print("  ✓ M4: Bbox size validation")
        print("  ✓ M4: Enhanced severity calculation")
        print("  ✓ M5: Realistic cost database")
        print("  ✓ M5: Size-based multipliers")
        print("  ✓ M5: Labor cost inclusion")
        print("  ✓ M5: Confidence weighting")
        print("  ✓ M5: Severity markup")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
