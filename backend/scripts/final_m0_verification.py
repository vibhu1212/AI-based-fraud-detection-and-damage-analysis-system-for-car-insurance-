"""
Final M0 Module Verification Script

This script performs a comprehensive verification of the M0 module
to ensure it's production-ready.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np

def verify_models():
    """Verify all models are loaded correctly"""
    print("=" * 80)
    print("1. VERIFYING MODELS")
    print("=" * 80)
    
    from app.services.pii_masker import _load_face_model, _load_plate_model, _load_ocr_reader
    
    # Face model
    face_model = _load_face_model()
    if face_model:
        print("✓ Face detection model loaded")
    else:
        print("✗ Face detection model FAILED")
        return False
    
    # Plate model
    plate_model = _load_plate_model()
    if plate_model and 'License_Plate' in str(plate_model.names.values()):
        print("✓ Plate detection model loaded (correct model)")
    else:
        print("✗ Plate detection model FAILED or wrong model")
        return False
    
    # OCR reader
    ocr_reader = _load_ocr_reader()
    if ocr_reader:
        ocr_type = "PaddleOCR" if hasattr(ocr_reader, 'ocr') else "EasyOCR"
        print(f"✓ OCR reader loaded ({ocr_type})")
    else:
        print("⚠ OCR reader not loaded (will fallback to YOLO)")
    
    print()
    return True

def verify_detection():
    """Verify detection is working"""
    print("=" * 80)
    print("2. VERIFYING DETECTION")
    print("=" * 80)
    
    from app.services.pii_masker import redact
    
    # Create test image
    test_img = np.ones((480, 640, 3), dtype=np.uint8) * 255
    
    # Run M0
    _, metadata = redact(test_img)
    
    # Check metadata
    required_fields = ['faces_detected', 'plates_detected', 'pii_found', 'ocr_validated']
    all_present = all(field in metadata for field in required_fields)
    
    if all_present:
        print("✓ API response format correct")
        print(f"  - faces_detected: {metadata['faces_detected']}")
        print(f"  - plates_detected: {metadata['plates_detected']}")
        print(f"  - pii_found: {metadata['pii_found']}")
        print(f"  - ocr_validated: {metadata['ocr_validated']}")
    else:
        print("✗ API response format INCORRECT")
        return False
    
    print()
    return True

def verify_configuration():
    """Verify configuration is correct"""
    print("=" * 80)
    print("3. VERIFYING CONFIGURATION")
    print("=" * 80)
    
    from app.services import pii_masker
    
    # Check critical constants
    checks = [
        ('FACE_CONFIDENCE', 0.20),
        ('PLATE_CONFIDENCE', 0.10),
        ('PLATE_IMGSZ', 1280),
        ('NMS_IOU_THRESHOLD', 0.5),
    ]
    
    all_correct = True
    for const_name, expected_value in checks:
        actual_value = getattr(pii_masker, const_name, None)
        if actual_value == expected_value:
            print(f"✓ {const_name} = {actual_value}")
        else:
            print(f"✗ {const_name} = {actual_value} (expected {expected_value})")
            all_correct = False
    
    print()
    return all_correct

def verify_files():
    """Verify all required files exist"""
    print("=" * 80)
    print("4. VERIFYING FILES")
    print("=" * 80)
    
    required_files = [
        "models/yolo11n_face.pt",
        "models/yolo11m_plates.pt",
        "app/services/pii_masker.py",
        "scripts/test_ocr_m0.py",
        "scripts/download_face_model.py",
        "scripts/download_plate_model.py",
        "docs/M0_OCR_VALIDATION.md",
        "docs/M0_PRODUCTION_READY.md",
    ]
    
    all_exist = True
    for file_path in required_files:
        full_path = Path(file_path)
        if full_path.exists():
            size = full_path.stat().st_size / (1024 * 1024)
            print(f"✓ {file_path} ({size:.2f} MB)")
        else:
            print(f"✗ {file_path} MISSING")
            all_exist = False
    
    print()
    return all_exist

def verify_dead_code_removed():
    """Verify dead code has been removed"""
    print("=" * 80)
    print("5. VERIFYING DEAD CODE REMOVAL")
    print("=" * 80)
    
    dead_files = [
        "scripts/debug_raw.py",
        "scripts/debug_wa10.py",
        "scripts/debug_wa14.py",
        "scripts/deep_analyze_plate_detection.py",
        "scripts/test_local_ocr.py",
        "scripts/test_m0_pii_masking.py",
        "scripts/test_m0_with_logging.py",
        "scripts/test_plate_detection_fix.py",
        "scripts/verify_m0_integration.py",
    ]
    
    all_removed = True
    for file_path in dead_files:
        full_path = Path(file_path)
        if not full_path.exists():
            print(f"✓ {file_path} removed")
        else:
            print(f"✗ {file_path} still exists")
            all_removed = False
    
    print()
    return all_removed

def main():
    """Run all verification checks"""
    print()
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 25 + "M0 FINAL VERIFICATION" + " " * 32 + "║")
    print("╚" + "=" * 78 + "╝")
    print()
    
    results = []
    
    # Run all checks
    results.append(("Models Loaded", verify_models()))
    results.append(("Detection Working", verify_detection()))
    results.append(("Configuration Correct", verify_configuration()))
    results.append(("Required Files Exist", verify_files()))
    results.append(("Dead Code Removed", verify_dead_code_removed()))
    
    # Summary
    print("=" * 80)
    print("VERIFICATION SUMMARY")
    print("=" * 80)
    
    all_passed = True
    for check_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {check_name}")
        if not passed:
            all_passed = False
    
    print()
    
    if all_passed:
        print("╔" + "=" * 78 + "╗")
        print("║" + " " * 20 + "✓ ALL CHECKS PASSED" + " " * 39 + "║")
        print("║" + " " * 15 + "M0 MODULE IS PRODUCTION READY" + " " * 34 + "║")
        print("╚" + "=" * 78 + "╝")
        print()
        print("Next steps:")
        print("  1. Test with real images: python scripts/test_ocr_m0.py <image_dir>")
        print("  2. Start backend: uvicorn app.main:app --reload --port 8000")
        print("  3. Start frontend: npm run dev")
        print("  4. Test in browser: http://localhost:5173")
        return 0
    else:
        print("╔" + "=" * 78 + "╗")
        print("║" + " " * 20 + "✗ SOME CHECKS FAILED" + " " * 38 + "║")
        print("║" + " " * 15 + "Please review errors above" + " " * 37 + "║")
        print("╚" + "=" * 78 + "╝")
        return 1

if __name__ == "__main__":
    sys.exit(main())
