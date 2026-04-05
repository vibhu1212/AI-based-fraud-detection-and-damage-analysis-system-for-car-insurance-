"""
Test M3->M4 integration with enhanced fallback logic
"""
import numpy as np
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

def test_part_assignment_with_fallback():
    """Test the enhanced part assignment logic with fallback"""
    
    print("=" * 80)
    print("M3 -> M4 ENHANCED PART ASSIGNMENT TEST")
    print("=" * 80)
    print()
    
    # Simulate M3 parts output (limited coverage)
    parts = [
        {
            "name": "front_bumper",
            "bounding_box": [100, 400, 500, 600],
            "confidence": 0.85,
            "mask_path": None,
        },
        {
            "name": "hood",
            "bounding_box": [150, 200, 450, 400],
            "confidence": 0.90,
            "mask_path": None,
        },
        {
            "name": "vehicle_body",
            "bounding_box": [0, 0, 640, 480],
            "confidence": 0.95,
            "mask_path": None,
        },
    ]
    
    # Simulate M4 damages - some overlap, some don't
    damages = [
        {
            "damage_type": "dent",
            "bounding_box": [200, 450, 350, 550],  # Overlaps with front_bumper
            "confidence": 0.90,
            "area_percentage": 5.0,
            "part": "unknown",
        },
        {
            "damage_type": "scratch",
            "bounding_box": [250, 250, 400, 350],  # Overlaps with hood
            "confidence": 0.85,
            "area_percentage": 3.0,
            "part": "unknown",
        },
        {
            "damage_type": "dent",
            "bounding_box": [50, 100, 150, 180],  # NO OVERLAP - should use fallback
            "confidence": 0.88,
            "area_percentage": 2.5,
            "part": "unknown",
        },
        {
            "damage_type": "scratch",
            "bounding_box": [500, 300, 600, 400],  # NO OVERLAP - should use fallback
            "confidence": 0.82,
            "area_percentage": 2.0,
            "part": "unknown",
        },
    ]
    
    print("Simulated M3 Parts:")
    for part in parts:
        print(f"  - {part['name']}: bbox={part['bounding_box']}")
    print()
    
    print("Simulated M4 Damages (before assignment):")
    for i, dmg in enumerate(damages):
        print(f"  {i+1}. {dmg['damage_type']}: bbox={dmg['bounding_box']}, part={dmg['part']}")
    print()
    
    # Import the actual assignment function
    from app.services.damage_analyzer_enhanced import DamageAnalyzerEnhanced
    
    analyzer = DamageAnalyzerEnhanced()
    damages_assigned = analyzer._assign_parts_to_damages(damages.copy(), parts)
    
    print("After Enhanced Part Assignment (with fallback):")
    for i, dmg in enumerate(damages_assigned):
        print(f"  {i+1}. {dmg['damage_type']}: bbox={dmg['bounding_box']}, part={dmg['part']}")
    print()
    
    # Check results
    parts_assigned = sum(1 for d in damages_assigned if d.get('part') != 'unknown')
    parts_by_overlap = sum(1 for i, d in enumerate(damages_assigned) if i < 2 and d.get('part') != 'unknown')
    parts_by_fallback = sum(1 for i, d in enumerate(damages_assigned) if i >= 2 and d.get('part') != 'unknown')
    
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Total parts assigned: {parts_assigned}/{len(damages_assigned)}")
    print(f"  - By overlap (IOU): {parts_by_overlap}/2")
    print(f"  - By fallback (proximity): {parts_by_fallback}/2")
    
    if parts_assigned == len(damages_assigned):
        print("✓ All damages were assigned to parts!")
        print("✓ Fallback logic is working!")
    elif parts_assigned > parts_by_overlap:
        print(f"✓ Fallback helped assign {parts_by_fallback} additional parts")
    else:
        print("❌ Fallback logic not working properly")
    
    print()

if __name__ == "__main__":
    test_part_assignment_with_fallback()
