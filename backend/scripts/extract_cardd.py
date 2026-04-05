#!/usr/bin/env python3
"""
Extract CarDD dataset from zip file with progress tracking.
Handles large zip files more reliably than PowerShell Expand-Archive.
"""

import zipfile
import os
from pathlib import Path
from tqdm import tqdm

def extract_cardd(zip_path: str, output_dir: str):
    """Extract CarDD zip file with progress bar."""
    zip_path = Path(zip_path)
    output_dir = Path(output_dir)
    
    if not zip_path.exists():
        print(f"Error: Zip file not found at {zip_path}")
        return False
    
    print(f"Extracting {zip_path.name} ({zip_path.stat().st_size / (1024**3):.2f} GB)")
    print(f"Destination: {output_dir}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Get list of files
            file_list = zip_ref.namelist()
            print(f"Total files to extract: {len(file_list)}")
            
            # Extract with progress bar
            for file in tqdm(file_list, desc="Extracting", unit="file"):
                zip_ref.extract(file, output_dir)
        
        print(f"\n✓ Successfully extracted to {output_dir}")
        return True
        
    except Exception as e:
        print(f"\n✗ Error during extraction: {e}")
        return False

if __name__ == "__main__":
    zip_path = r"D:\CarDD_release.zip"
    output_dir = "backend/datasets/raw/cardd"
    
    success = extract_cardd(zip_path, output_dir)
    
    if success:
        # List extracted contents
        output_path = Path(output_dir)
        print("\nExtracted contents:")
        for item in sorted(output_path.rglob("*"))[:20]:  # Show first 20 items
            if item.is_file():
                print(f"  {item.relative_to(output_path)}")
        
        if len(list(output_path.rglob("*"))) > 20:
            print(f"  ... and {len(list(output_path.rglob('*'))) - 20} more items")
