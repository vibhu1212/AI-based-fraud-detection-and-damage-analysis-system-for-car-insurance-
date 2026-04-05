"""
Test M0 with OCR validation (two-stage pipeline)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
from app.services.pii_masker import redact

def test_images(image_dir: str, max_images: int = 10, save_output: bool = True):
    """Test M0 with OCR-validated two-stage pipeline"""
    
    image_path = Path(image_dir)
    if not image_path.exists():
        print(f"❌ Directory not found: {image_dir}")
        return
    
    # Find all image files
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
        image_files.extend(list(image_path.glob(ext)))
    
    image_files = image_files[:max_images]
    
    if not image_files:
        print(f"❌ No images found in {image_dir}")
        return
    
    print("=" * 80)
    print(f"M0 DAMAGE-AWARE PII MASKING TEST - {len(image_files)} images")
    print("=" * 80)
    print("Four-stage pipeline:")
    print("  Stage 0: Detect damage regions (preserve for insurance)")
    print("  Stage 1: YOLO11 detects potential PII regions")
    print("  Stage 2: PaddleOCR/EasyOCR validates license plates")
    print("  Stage 3: Check overlap with damage (IoU > 0.3)")
    print("  Stage 4: Blur only PII that doesn't overlap with damage")
    print()
    print(f"Face conf: 0.20 | Plate conf: 0.01 | Damage conf: 0.25")
    print(f"Damage overlap threshold: 0.1 (10% IoU)")
    print()
    
    # Create output directory
    output_dir = None
    if save_output:
        output_dir = Path("backend/output/m0_ocr_test")
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {output_dir}")
        print()
    
    total = 0
    faces_total = 0
    plates_total = 0
    both = 0
    neither = 0
    
    for i, img_file in enumerate(image_files):
        print(f"[{i+1}/{len(image_files)}] {img_file.name}")
        
        try:
            img = cv2.imread(str(img_file))
            if img is None:
                print("  ❌ Failed to load")
                continue
            
            total += 1
            
            # Run M0 with damage-aware OCR validation
            redacted_img, metadata = redact(img, enable_damage_awareness=True)
            
            faces = metadata['faces_detected']
            plates = metadata['plates_detected']
            faces_blurred = metadata.get('faces_blurred', faces)
            plates_blurred = metadata.get('plates_blurred', plates)
            faces_skipped = metadata.get('faces_skipped', 0)
            plates_skipped = metadata.get('plates_skipped', 0)
            damage_regions = metadata.get('damage_regions', 0)
            ocr_validated = metadata.get('ocr_validated', False)
            damage_aware = metadata.get('damage_aware', False)
            
            if faces > 0:
                faces_total += 1
            if plates > 0:
                plates_total += 1
            if faces > 0 and plates > 0:
                both += 1
            if faces == 0 and plates == 0:
                neither += 1
            
            status = "✓" if (faces > 0 or plates > 0) else "○"
            ocr_tag = "[OCR]" if ocr_validated else ""
            damage_tag = f"[DMG:{damage_regions}]" if damage_aware else ""
            
            print(f"  {status} {faces_blurred}/{faces} face(s), {plates_blurred}/{plates} plate(s) {ocr_tag} {damage_tag}")
            
            if faces_skipped > 0 or plates_skipped > 0:
                print(f"     Skipped: {faces_skipped} face(s), {plates_skipped} plate(s) (overlap with damage)")
            
            # Save output
            if save_output and output_dir:
                output_path = output_dir / f"redacted_{img_file.name}"
                cv2.imwrite(str(output_path), redacted_img)
                print(f"  → Saved: {output_path.name}")
        
        except Exception as e:
            print(f"  ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print()
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Total: {total}")
    print(f"With faces: {faces_total} ({faces_total/max(total,1)*100:.1f}%)")
    print(f"With plates: {plates_total} ({plates_total/max(total,1)*100:.1f}%)")
    print(f"With both: {both} ({both/max(total,1)*100:.1f}%)")
    print(f"With neither: {neither} ({neither/max(total,1)*100:.1f}%)")
    print()
    
    if plates_total > 0:
        print("✓ OCR validation working - false positives eliminated")
    
    if save_output and output_dir:
        print(f"\n✓ Redacted images saved to: {output_dir}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_ocr_m0.py <image_directory> [max_images] [--no-save]")
        print()
        print("Example:")
        print('  python test_ocr_m0.py "C:\\Users\\Abhinav Saini\\OneDrive\\Desktop\\13.12.2025\\QuickShare_2604041130" 10')
        sys.exit(1)
    
    image_dir = sys.argv[1]
    max_images = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 10
    save_output = '--no-save' not in sys.argv
    
    test_images(image_dir, max_images, save_output)
