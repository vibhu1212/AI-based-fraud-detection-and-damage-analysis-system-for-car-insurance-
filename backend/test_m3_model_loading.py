"""
Test M3 Part Segmenter Model Loading

Verifies that M3 loads the latest trained model correctly.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.services.part_segmenter import PartSegmenter

def test_m3_model_loading():
    """Test M3 model loading and display info."""
    
    print("=" * 80)
    print("M3 PART SEGMENTER MODEL LOADING TEST")
    print("=" * 80)
    print()
    
    # Initialize segmenter
    print("Initializing M3 Part Segmenter...")
    segmenter = PartSegmenter()
    print()
    
    # Get model info
    info = segmenter.get_model_info()
    
    print("Model Information:")
    print("-" * 80)
    print(f"Model Type: {info.get('model_type')}")
    print(f"Model Available: {info.get('model_available')}")
    
    if info.get('model_available'):
        print(f"Model Path: {info.get('model_path', 'N/A')}")
        print(f"Model Name: {info.get('model_name', 'N/A')}")
        print(f"Model Size: {info.get('model_size_mb', 0):.2f} MB")
        
        if 'epochs_trained' in info:
            print(f"Epochs Trained: {info['epochs_trained']}")
        
        if 'num_classes' in info:
            print(f"Number of Classes: {info['num_classes']}")
            print(f"Classes: {', '.join(info.get('classes', []))}")
    else:
        print("⚠ No model loaded - using heuristic fallback")
    
    print()
    print("=" * 80)
    
    # Check if using latest trained model
    if info.get('model_available') and 'runs' in info.get('model_path', ''):
        print("✓ Using latest trained model from runs directory")
        if 'epochs_trained' in info:
            print(f"✓ Model trained for {info['epochs_trained']} epochs")
    elif info.get('model_available'):
        print("✓ Using production model from models directory")
    else:
        print("❌ No trained model found - using heuristic fallback")
    
    print()
    
    # Test segmentation
    print("Testing segmentation on dummy image...")
    import numpy as np
    dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
    
    result = segmenter.segment(dummy_image)
    
    print(f"✓ Segmentation successful")
    print(f"  Parts detected: {result.get('total_parts_detected', 0)}")
    print(f"  Method used: {result.get('model_used', 'unknown')}")
    print(f"  Inference time: {result.get('inference_time_ms', 0)}ms")
    print()

if __name__ == "__main__":
    test_m3_model_loading()
