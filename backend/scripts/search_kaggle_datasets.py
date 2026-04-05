#!/usr/bin/env python3
"""
Search Kaggle for Available Datasets

This script searches Kaggle for datasets suitable for M2, M3, M4 training
and displays detailed information about each dataset.

Usage:
    python search_kaggle_datasets.py
    python search_kaggle_datasets.py --module m2
    python search_kaggle_datasets.py --detailed
"""

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_kaggle_api() -> bool:
    """Check if Kaggle API is configured."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    
    if not kaggle_json.exists():
        logger.error("❌ Kaggle API credentials not found!")
        logger.error("\nSetup Instructions:")
        logger.error("1. Go to https://www.kaggle.com/account")
        logger.error("2. Scroll to 'API' section")
        logger.error("3. Click 'Create New API Token'")
        logger.error("4. Save kaggle.json to ~/.kaggle/")
        logger.error("5. Run: chmod 600 ~/.kaggle/kaggle.json")
        logger.error("\nOr on Windows:")
        logger.error("1-3. Same as above")
        logger.error("4. Save to %USERPROFILE%\\.kaggle\\kaggle.json")
        return False
    
    logger.info("✓ Kaggle API credentials found")
    return True


def test_kaggle_connection() -> bool:
    """Test Kaggle API connection."""
    try:
        cmd = ["kaggle", "datasets", "list", "--max-size", "1GB", "-p", "1"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            logger.info("✓ Kaggle API connection successful")
            return True
        else:
            logger.error(f"❌ Kaggle API error: {result.stderr}")
            return False
    except FileNotFoundError:
        logger.error("❌ Kaggle CLI not installed!")
        logger.error("Install with: pip install kaggle")
        return False
    except subprocess.TimeoutExpired:
        logger.error("❌ Kaggle API connection timeout")
        return False
    except Exception as e:
        logger.error(f"❌ Error testing Kaggle connection: {e}")
        return False


def search_datasets(query: str, max_results: int = 20) -> List[Dict]:
    """Search for datasets on Kaggle."""
    try:
        logger.info(f"\nSearching Kaggle for: '{query}'...")
        
        cmd = ["kaggle", "datasets", "list", "-s", query, "--max-size", "20GB"]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
        
        datasets = []
        lines = result.stdout.strip().split('\n')
        
        if len(lines) <= 1:
            logger.warning(f"No datasets found for query: {query}")
            return []
        
        # Parse results (skip header)
        for line in lines[1:max_results+1]:
            if line.strip():
                parts = line.split(maxsplit=4)
                if len(parts) >= 2:
                    datasets.append({
                        "ref": parts[0],
                        "title": parts[1] if len(parts) > 1 else "",
                        "size": parts[2] if len(parts) > 2 else "Unknown",
                        "updated": parts[3] if len(parts) > 3 else "Unknown",
                        "downloads": parts[4] if len(parts) > 4 else "Unknown"
                    })
        
        logger.info(f"Found {len(datasets)} datasets")
        return datasets
        
    except subprocess.TimeoutExpired:
        logger.error("Search timeout - Kaggle may be slow")
        return []
    except subprocess.CalledProcessError as e:
        logger.error(f"Search failed: {e.stderr}")
        return []
    except Exception as e:
        logger.error(f"Error searching: {e}")
        return []


def get_dataset_info(dataset_ref: str) -> Dict:
    """Get detailed information about a dataset."""
    try:
        cmd = ["kaggle", "datasets", "metadata", "-p", "/tmp", dataset_ref]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            metadata_file = Path("/tmp") / "dataset-metadata.json"
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    return json.load(f)
        
        return {}
    except Exception as e:
        logger.debug(f"Could not get metadata for {dataset_ref}: {e}")
        return {}


def display_datasets(datasets: List[Dict], detailed: bool = False) -> None:
    """Display dataset information."""
    if not datasets:
        logger.warning("No datasets to display")
        return
    
    print("\n" + "="*80)
    print(f"FOUND {len(datasets)} DATASETS")
    print("="*80 + "\n")
    
    for i, ds in enumerate(datasets, 1):
        print(f"{i}. {ds['ref']}")
        print(f"   Title: {ds['title']}")
        print(f"   Size: {ds['size']}")
        print(f"   Updated: {ds['updated']}")
        
        if detailed:
            info = get_dataset_info(ds['ref'])
            if info:
                print(f"   Description: {info.get('description', 'N/A')[:100]}...")
                print(f"   License: {info.get('licenses', [{}])[0].get('name', 'N/A')}")
        
        print(f"   Download: kaggle datasets download -d {ds['ref']} --unzip")
        print()


def search_module_datasets(module: str, detailed: bool = False) -> None:
    """Search for datasets for a specific module."""
    search_queries = {
        "m2": [
            "indian vehicle classification",
            "vehicle type classification",
            "car bus truck classification"
        ],
        "m3": [
            "car parts segmentation",
            "vehicle parts detection",
            "car body parts"
        ],
        "m4": [
            "car damage detection",
            "vehicle damage assessment",
            "car dent scratch detection"
        ]
    }
    
    if module not in search_queries:
        logger.error(f"Unknown module: {module}")
        return
    
    all_datasets = []
    
    for query in search_queries[module]:
        datasets = search_datasets(query, max_results=10)
        all_datasets.extend(datasets)
    
    # Remove duplicates
    seen = set()
    unique_datasets = []
    for ds in all_datasets:
        if ds['ref'] not in seen:
            seen.add(ds['ref'])
            unique_datasets.append(ds)
    
    display_datasets(unique_datasets, detailed)


def main():
    parser = argparse.ArgumentParser(description="Search Kaggle for training datasets")
    parser.add_argument(
        "--module",
        choices=["all", "m2", "m3", "m4"],
        default="all",
        help="Module to search datasets for"
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Show detailed dataset information"
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Custom search query"
    )
    
    args = parser.parse_args()
    
    # Check Kaggle API setup
    if not check_kaggle_api():
        sys.exit(1)
    
    if not test_kaggle_connection():
        sys.exit(1)
    
    print("\n" + "="*80)
    print("KAGGLE DATASET SEARCH FOR M2-M4 TRAINING")
    print("="*80)
    
    if args.query:
        # Custom query
        datasets = search_datasets(args.query, max_results=20)
        display_datasets(datasets, args.detailed)
    elif args.module == "all":
        # Search all modules
        for module in ["m2", "m3", "m4"]:
            print(f"\n{'='*80}")
            print(f"MODULE {module.upper()}")
            print("="*80)
            search_module_datasets(module, args.detailed)
    else:
        # Search specific module
        search_module_datasets(args.module, args.detailed)
    
    print("\n" + "="*80)
    print("DOWNLOAD INSTRUCTIONS")
    print("="*80)
    print("\nTo download a dataset:")
    print("  kaggle datasets download -d <dataset-ref> -p <output-dir> --unzip")
    print("\nExample:")
    print("  kaggle datasets download -d datacluster/indian-vehicle-dataset \\")
    print("    -p backend/datasets/raw/vehicle_classification --unzip")
    print("\nOr use the automated script:")
    print("  python backend/scripts/download_training_datasets.py --module all")
    print()


if __name__ == "__main__":
    main()
