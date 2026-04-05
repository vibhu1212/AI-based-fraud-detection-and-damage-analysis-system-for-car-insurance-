"""
Production-Grade Module Testing Script
Tests M2 (Vehicle Classification), M4 (Damage Detection), and M5 (Cost Estimation)
on real images and provides detailed analysis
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
    
    # Load model
    model = YOLO(model_path)
    
    # Run inference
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
    
    # Get top predictions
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
        
        return {
            'vehicle_type': top_class,
            'confidence': float(top_conf),
            'inference_time': inference_time,
            'top5': [(model.names[i], float(probs[i])) for i in top5_indices]
        }
    else:
        print("❌ No classification results")
        return None


def test_m4_damage_detection(image_path: str, model_path: str):
    """Test M4 Damage Detection"""
    print("\n" + "="*80)
    print("M4: DAMAGE DETECTION TEST")
    print("="*80)
    
    model_file = Path(model_path)
    if not model_file.exists():
        print(f"❌ Model not found: {model_path}")
        return None
    
    print(f"Model: {model_path}")
    print(f"Image: {Path(image_path).name}")
    
    # Load model
    model = YOLO(model_path)
    
    # Run inference
    start_time = datetime.now()
    results = model.predict(
        source=image_path,
        conf=0.25,
        iou=0.7,
        imgsz=640,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        verbose=False
    )
    inference_time = (datetime.now() - start_time).total_seconds()
    
    result = results[0]
    
    print(f"\n✓ Inference complete ({inference_time:.3f}s)")
    
    if result.boxes is None or len(result.boxes) == 0:
        print("⚠ No damage detected")
        return {
            'damages': [],
            'total_damages': 0,
            'inference_time': inference_time
        }
    
    # Process detections
    damages = []
    damage_counts = {}
    
    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])
        bbox = box.xyxy[0].cpu().numpy().tolist()
        
        damages.append({
            'type': class_name,
            'confidence': confidence,
            'bbox': bbox
        })
        
        damage_counts[class_name] = damage_counts.get(class_name, 0) + 1
    
    print(f"\nDetected Damages: {len(damages)}")
    for damage_type, count in sorted(damage_counts.items()):
        avg_conf = np.mean([d['confidence'] for d in damages if d['type'] == damage_type])
        print(f"  {damage_type}: {count}x (avg confidence: {avg_conf:.2%})")
    
    # Calculate severity
    severity_score = min(len(damages) / 10.0, 1.0)  # Normalize to 0-1
    severity = 'minor' if severity_score < 0.3 else 'moderate' if severity_score < 0.7 else 'severe'
    
    print(f"\nSeverity: {severity} (score: {severity_score:.2f})")
    
    return {
        'damages': damages,
        'total_damages': len(damages),
        'damage_counts': damage_counts,
        'severity': severity,
        'severity_score': severity_score,
        'inference_time': inference_time
    }


def test_m5_cost_estimation(m2_result: dict, m4_result: dict):
    """Test M5 Cost Estimation"""
    print("\n" + "="*80)
    print("M5: COST ESTIMATION TEST")
    print("="*80)
    
    if not m2_result or not m4_result:
        print("❌ Missing M2 or M4 results")
        return None
    
    # Simple cost estimation logic
    base_costs = {
        'dent': 5000,
        'scratch': 3000,
        'crack': 8000,
        'glass shatter': 15000,
        'lamp broken': 10000,
        'tire flat': 4000,
    }
    
    vehicle_multipliers = {
        'Car': 1.0,
        'Bus': 2.0,
        'Truck': 1.8,
        'Van': 1.2,
        'Motorcycle': 0.6,
        'Bicycle': 0.3,
    }
    
    vehicle_type = m2_result.get('vehicle_type', 'Car')
    multiplier = vehicle_multipliers.get(vehicle_type, 1.0)
    
    total_cost = 0
    cost_breakdown = {}
    
    for damage in m4_result.get('damages', []):
        damage_type = damage['type']
        base_cost = base_costs.get(damage_type, 5000)
        cost = base_cost * multiplier
        total_cost += cost
        
        if damage_type not in cost_breakdown:
            cost_breakdown[damage_type] = {'count': 0, 'cost': 0}
        cost_breakdown[damage_type]['count'] += 1
        cost_breakdown[damage_type]['cost'] += cost
    
    print(f"\nVehicle Type: {vehicle_type} (multiplier: {multiplier}x)")
    print(f"\nCost Breakdown:")
    for damage_type, info in sorted(cost_breakdown.items()):
        print(f"  {damage_type}: {info['count']}x = ₹{info['cost']:,.0f}")
    
    print(f"\nTotal Estimated Cost: ₹{total_cost:,.0f}")
    
    return {
        'vehicle_type': vehicle_type,
        'vehicle_multiplier': multiplier,
        'cost_breakdown': cost_breakdown,
        'total_cost': total_cost
    }


def visualize_results(image_path: str, m2_result: dict, m4_result: dict, output_path: str):
    """Create annotated visualization"""
    img = cv2.imread(image_path)
    if img is None:
        return
    
    # Draw damage bounding boxes
    if m4_result and m4_result.get('damages'):
        for damage in m4_result['damages']:
            bbox = damage['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            
            # Color based on damage type
            color = (0, 0, 255)  # Red for damage
            
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            label = f"{damage['type']} {damage['confidence']:.2f}"
            cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, color, 2)
    
    # Add vehicle type and severity info
    if m2_result:
        vehicle_text = f"Vehicle: {m2_result['vehicle_type']} ({m2_result['confidence']:.2%})"
        cv2.putText(img, vehicle_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (0, 255, 0), 2)
    
    if m4_result:
        severity_text = f"Severity: {m4_result.get('severity', 'unknown')}"
        cv2.putText(img, severity_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (0, 255, 255), 2)
    
    cv2.imwrite(output_path, img)


def test_single_image(image_path: str, m2_model: str, m4_model: str, output_dir: Path):
    """Test all modules on a single image"""
    print("\n" + "█"*80)
    print(f"TESTING IMAGE: {Path(image_path).name}")
    print("█"*80)
    
    # Test M2
    m2_result = test_m2_vehicle_classification(image_path, m2_model)
    
    # Test M4
    m4_result = test_m4_damage_detection(image_path, m4_model)
    
    # Test M5
    m5_result = test_m5_cost_estimation(m2_result, m4_result)
    
    # Create visualization
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_name = Path(image_path).stem
    output_path = output_dir / f"{image_name}_annotated_{timestamp}.jpg"
    visualize_results(image_path, m2_result, m4_result, str(output_path))
    
    print(f"\n✓ Annotated image saved: {output_path}")
    
    # Save JSON results
    json_path = output_dir / f"{image_name}_results_{timestamp}.json"
    results = {
        'image': str(image_path),
        'timestamp': timestamp,
        'm2_vehicle_classification': m2_result,
        'm4_damage_detection': m4_result,
        'm5_cost_estimation': m5_result
    }
    
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"✓ Results saved: {json_path}")
    
    return results


def main():
    """Main test function"""
    print("="*80)
    print("PRODUCTION-GRADE MODULE TESTING")
    print("="*80)
    print()
    
    # Configuration
    test_images_dir = Path(r"C:\Users\Abhinav Saini\OneDrive\Desktop\13.12.2025\QuickShare_2604041130")
    m2_model = "backend/runs/vehicle_classification/yolo11n_vehicle_v26/weights/best.pt"
    m4_model = "backend/runs/damage_detection/yolo11m_damage_v16/weights/best.pt"
    output_dir = Path("backend/output/production_test")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check models
    print("Checking models...")
    if not Path(m2_model).exists():
        print(f"❌ M2 model not found: {m2_model}")
        return
    if not Path(m4_model).exists():
        print(f"❌ M4 model not found: {m4_model}")
        return
    print("✓ All models found")
    print()
    
    # Get test images
    test_images = sorted(test_images_dir.glob("*.jpg"))[:5]  # Test first 5 images
    
    if not test_images:
        print(f"❌ No images found in: {test_images_dir}")
        return
    
    print(f"Found {len(test_images)} test images")
    print()
    
    # Test each image
    all_results = []
    for image_path in test_images:
        try:
            result = test_single_image(str(image_path), m2_model, m4_model, output_dir)
            all_results.append(result)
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
    print()
    
    # Aggregate statistics
    if all_results:
        m2_times = [r['m2_vehicle_classification']['inference_time'] for r in all_results if r.get('m2_vehicle_classification')]
        m4_times = [r['m4_damage_detection']['inference_time'] for r in all_results if r.get('m4_damage_detection')]
        
        print("Performance Metrics:")
        if m2_times:
            print(f"  M2 avg inference time: {np.mean(m2_times):.3f}s")
        if m4_times:
            print(f"  M4 avg inference time: {np.mean(m4_times):.3f}s")
        
        total_damages = sum(r['m4_damage_detection']['total_damages'] for r in all_results if r.get('m4_damage_detection'))
        print(f"\nTotal damages detected: {total_damages}")
        
        total_cost = sum(r['m5_cost_estimation']['total_cost'] for r in all_results if r.get('m5_cost_estimation'))
        print(f"Total estimated cost: ₹{total_cost:,.0f}")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
