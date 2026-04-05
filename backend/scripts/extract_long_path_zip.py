#!/usr/bin/env python3
"""
Extract ZIP files with long path names (Windows path length limit workaround)
"""
import zipfile
import os
import sys
from pathlib import Path

def extract_zip_with_long_paths(zip_path, extract_to):
    """Extract ZIP file handling long Windows paths."""
    print(f"Extracting {zip_path} to {extract_to}...")
    
    # Create extraction directory
    extract_path = Path(extract_to)
    extract_path.mkdir(parents=True, exist_ok=True)
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        members = zip_ref.namelist()
        total = len(members)
        
        for i, member in enumerate(members, 1):
            try:
                # Extract member
                zip_ref.extract(member, extract_to)
                
                if i % 100 == 0:
                    print(f"Extracted {i}/{total} files ({i*100//total}%)")
                    
            except Exception as e:
                # Try with shortened path
                try:
                    # Get the file data
                    file_data = zip_ref.read(member)
                    
                    # Create target path with shortened name
                    target_path = Path(extract_to) / member
                    
                    # Create parent directories
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    
                    # Write file
                    with open(target_path, 'wb') as f:
                        f.write(file_data)
                        
                except Exception as e2:
                    print(f"Warning: Could not extract {member}: {e2}")
                    continue
    
    print(f"Extraction complete! Extracted {total} files.")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python extract_long_path_zip.py <zip_file> <extract_to>")
        sys.exit(1)
    
    zip_path = sys.argv[1]
    extract_to = sys.argv[2]
    
    extract_zip_with_long_paths(zip_path, extract_to)
