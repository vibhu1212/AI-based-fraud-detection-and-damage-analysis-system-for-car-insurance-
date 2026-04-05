#!/usr/bin/env python3
"""
Explore the structure of the downloaded TAU dataset
"""

import os
from pathlib import Path

def explore_structure():
    print("="*60)
    print("🔍 Exploring TAU Dataset Structure")
    print("="*60)
    
    source_dir = Path("D:/vehicle")
    
    if not source_dir.exists():
        print(f"❌ Directory not found: {source_dir}")
        return
    
    print(f"\n📂 Exploring: {source_dir}\n")
    
    # List all items in the directory
    items = list(source_dir.iterdir())
    
    print(f"Found {len(items)} items:\n")
    
    for item in sorted(items):
        if item.is_dir():
            # Count files in directory
            try:
                file_count = len(list(item.rglob("*.*")))
                print(f"📁 {item.name}/ ({file_count} files)")
                
                # Show subdirectories
                subdirs = [d for d in item.iterdir() if d.is_dir()]
                if subdirs and len(subdirs) <= 20:
                    for subdir in sorted(subdirs)[:10]:
                        img_count = len(list(subdir.glob("*.jpg"))) + len(list(subdir.glob("*.jpeg"))) + len(list(subdir.glob("*.png")))
                        print(f"   └─ {subdir.name}/ ({img_count} images)")
                    if len(subdirs) > 10:
                        print(f"   └─ ... and {len(subdirs) - 10} more folders")
            except Exception as e:
                print(f"📁 {item.name}/ (error reading: {e})")
        else:
            size_mb = item.stat().st_size / (1024 * 1024)
            print(f"📄 {item.name} ({size_mb:.2f} MB)")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    explore_structure()
