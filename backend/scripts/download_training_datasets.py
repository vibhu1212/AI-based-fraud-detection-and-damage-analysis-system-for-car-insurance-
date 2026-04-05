#!/usr/bin/env python3
"""
Download Training Datasets for M2, M3, M4 Modules

This script searches for and downloads the best available datasets for:
- M2: Vehicle Classification (Indian vehicles)
- M3: Part Segmentation (car parts)
- M4: Damage Detection (car damage)

Based on research findings:
- CarDD dataset for damage detection (GitHub)
- DSMLR Car-Parts-Segmentation for part segmentation (GitHub)
- Indian Vehicle datasets from Kaggle/GitHub
- Additional Kaggle datasets for each module

Usage:
    python download_training_datasets.py --module all
    python download_training_datasets.py --module m2
    python download_training_datasets.py --module m3
    python download_training_datasets.py --module m4
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional
import requests
import zipfile
import shutil

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Base paths
SCRIPT_DIR = Path(__file__).parent
BACKEND_DIR = SCRIPT_DIR.parent
DATASETS_DIR = BACKEND_DIR / "datasets" / "raw"

# Dataset configurations based on research
DATASET_SOURCES = {
    "m2_vehicle_classification": [
        {
            "name": "Indian Vehicle Dataset",
            "type": "kaggle",
            "id": "datacluster/indian-vehicle-dataset",
            "description": "50,000+ Indian vehicle images with classification labels",
            "priority": 1
        },
        {
            "name": "Vehicle Classification Dataset",
            "type": "kaggle",
            "id": "marquis03/vehicle-classification",
            "description": "General vehicle classification dataset",
            "priority": 2
        }
    ],
    "m3_part_segmentation": [
        {
            "name": "DSMLR Car Parts Segmentation",
            "type": "github",
            "url": "https://github.com/dsmlr/Car-Parts-Segmentation",
            "description": "Car parts dataset for object detection and semantic segmentation",
            "priority": 1
        },
        {
            "name": "Car Parts Segmentation",
            "type": "kaggle",
            "id": "marquis03/car-parts-segmentation",
            "description": "Car parts segmentation dataset",
            "priority": 2
        }
    ],
    "m4_damage_detection": [
        {
            "name": "CarDD Dataset",
            "type": "github",
            "url": "https://github.com/CarDD-USTC/CarDD-USTC.github.io",
            "description": "4,000 high-resolution images, 9,000+ annotations, 6 damage categories",
            "priority": 1,
            "note": "Requires license form submission at https://cardd-ustc.github.io/"
        },
        {
            "name": "Car Damage Detection",
            "type": "kaggle",
            "id": "lplenka/car-damage-detection",
            "description": "Car damage detection dataset with various damage types",
            "priority": 2
        },
        {
            "name": "Vehicle Damage Detection",
            "type": "kaggle",
            "id": "anujms/vehicle-damage-detection",
            "description": "Vehicle damage detection dataset",
            "priority": 3
        }
    ]
}


def check_kaggle_api() -> bool:
    """Check if Kaggle API is configured."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        logger.error("Kaggle API credentials not found!")
        logger.error("Please follow these steps:")
        logger.error("1. Go to https://www.kaggle.com/account")
        logger.error("2. Click 'Create New API Token'")
        logger.error("3. Save kaggle.json to ~/.kaggle/")
        logger.error("4. Run: chmod 600 ~/.kaggle/kaggle.json")
        return False
    return True


def search_kaggle_datasets(query: str, max_results: int = 10) -> List[Dict]:
    """Search for datasets on Kaggle."""
    try:
        cmd = ["kaggle", "datasets", "list", "-s", query, "--max-size", "10GB"]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        datasets = []
        lines = result.stdout.strip().split('\n')[1:]  # Skip header
        for line in lines[:max_results]:
            if line.strip():
                parts = line.split()
                if len(parts) >= 2:
                    datasets.append({
                        "ref": parts[0],
                        "title": ' '.join(parts[1:])
                    })
        
        return datasets
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to search Kaggle: {e}")
        return []


def download_kaggle_dataset(dataset_id: str, output_dir: Path) -> bool:
    """Download a dataset from Kaggle."""
    try:
        logger.info(f"Downloading Kaggle dataset: {dataset_id}")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        cmd = ["kaggle", "datasets", "download", "-d", dataset_id, "-p", str(output_dir), "--unzip"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info(f"✓ Successfully downloaded: {dataset_id}")
            return True
        else:
            logger.warning(f"✗ Failed to download {dataset_id}: {result.stderr}")
            return False
            
    except Exception as e:
        logger.error(f"Error downloading {dataset_id}: {e}")
        return False


def download_github_dataset(url: str, output_dir: Path, name: str) -> bool:
    """Download a dataset from GitHub."""
    try:
        logger.info(f"Cloning GitHub repository: {url}")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        repo_dir = output_dir / name.replace(" ", "_").lower()
        
        cmd = ["git", "clone", url, str(repo_dir)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info(f"✓ Successfully cloned: {name}")
            return True
        else:
            logger.warning(f"✗ Failed to clone {name}: {result.stderr}")
            return False
            
    except Exception as e:
        logger.error(f"Error cloning {name}: {e}")
        return False


def download_module_datasets(module: str) -> Dict:
    """Download datasets for a specific module."""
    results = {
        "module": module,
        "downloaded": [],
        "failed": [],
        "skipped": []
    }
    
    if module not in DATASET_SOURCES:
        logger.error(f"Unknown module: {module}")
        return results
    
    module_dir = DATASETS_DIR / module.replace("_", "/")
    logger.info(f"\n{'='*60}")
    logger.info(f"Downloading datasets for {module.upper()}")
    logger.info(f"Output directory: {module_dir}")
    logger.info(f"{'='*60}\n")
    
    sources = sorted(DATASET_SOURCES[module], key=lambda x: x["priority"])
    
    for source in sources:
        logger.info(f"\nAttempting: {source['name']}")
        logger.info(f"Description: {source['description']}")
        
        if "note" in source:
            logger.warning(f"NOTE: {source['note']}")
            results["skipped"].append({
                "name": source["name"],
                "reason": source["note"]
            })
            continue
        
        if source["type"] == "kaggle":
            if not check_kaggle_api():
                results["skipped"].append({
                    "name": source["name"],
                    "reason": "Kaggle API not configured"
                })
                continue
            
            success = download_kaggle_dataset(source["id"], module_dir)
            
        elif source["type"] == "github":
            success = download_github_dataset(source["url"], module_dir, source["name"])
        
        else:
            logger.warning(f"Unknown source type: {source['type']}")
            success = False
        
        if success:
            results["downloaded"].append(source["name"])
        else:
            results["failed"].append(source["name"])
    
    return results


def search_additional_datasets(module: str) -> None:
    """Search for additional datasets on Kaggle."""
    if not check_kaggle_api():
        return
    
    search_queries = {
        "m2_vehicle_classification": "indian vehicle classification",
        "m3_part_segmentation": "car parts segmentation",
        "m4_damage_detection": "car damage detection"
    }
    
    if module not in search_queries:
        return
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Searching for additional {module} datasets on Kaggle...")
    logger.info(f"{'='*60}\n")
    
    datasets = search_kaggle_datasets(search_queries[module])
    
    if datasets:
        logger.info(f"Found {len(datasets)} additional datasets:")
        for i, ds in enumerate(datasets, 1):
            logger.info(f"{i}. {ds['ref']} - {ds['title']}")
        logger.info("\nTo download any of these, run:")
        logger.info("kaggle datasets download -d <dataset-ref> -p <output-dir> --unzip")
    else:
        logger.info("No additional datasets found")


def generate_download_report(results: List[Dict], output_file: Path) -> None:
    """Generate a download report."""
    report = {
        "timestamp": str(Path(__file__).stat().st_mtime),
        "modules": results
    }
    
    with open(output_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"\n{'='*60}")
    logger.info("DOWNLOAD SUMMARY")
    logger.info(f"{'='*60}\n")
    
    for result in results:
        logger.info(f"Module: {result['module']}")
        logger.info(f"  Downloaded: {len(result['downloaded'])} datasets")
        logger.info(f"  Failed: {len(result['failed'])} datasets")
        logger.info(f"  Skipped: {len(result['skipped'])} datasets")
        
        if result['downloaded']:
            logger.info(f"  ✓ Successfully downloaded:")
            for name in result['downloaded']:
                logger.info(f"    - {name}")
        
        if result['failed']:
            logger.warning(f"  ✗ Failed to download:")
            for name in result['failed']:
                logger.warning(f"    - {name}")
        
        if result['skipped']:
            logger.info(f"  ⊘ Skipped:")
            for item in result['skipped']:
                logger.info(f"    - {item['name']}: {item['reason']}")
        
        logger.info("")
    
    logger.info(f"Full report saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Download training datasets for M2-M4 modules")
    parser.add_argument(
        "--module",
        choices=["all", "m2", "m3", "m4"],
        default="all",
        help="Module to download datasets for (default: all)"
    )
    parser.add_argument(
        "--search-only",
        action="store_true",
        help="Only search for datasets, don't download"
    )
    
    args = parser.parse_args()
    
    # Map short names to full names
    module_map = {
        "m2": "m2_vehicle_classification",
        "m3": "m3_part_segmentation",
        "m4": "m4_damage_detection"
    }
    
    if args.search_only:
        if args.module == "all":
            for module in module_map.values():
                search_additional_datasets(module)
        else:
            search_additional_datasets(module_map[args.module])
        return
    
    # Download datasets
    results = []
    
    if args.module == "all":
        for module in module_map.values():
            result = download_module_datasets(module)
            results.append(result)
    else:
        result = download_module_datasets(module_map[args.module])
        results.append(result)
    
    # Generate report
    report_file = DATASETS_DIR / "download_report.json"
    generate_download_report(results, report_file)
    
    logger.info("\n" + "="*60)
    logger.info("NEXT STEPS")
    logger.info("="*60)
    logger.info("1. Review downloaded datasets in backend/datasets/raw/")
    logger.info("2. Run dataset analysis:")
    logger.info("   python backend/scripts/analyze_datasets.py")
    logger.info("3. Prepare datasets for training:")
    logger.info("   python backend/scripts/prepare_datasets.py")
    logger.info("4. Start model training:")
    logger.info("   python backend/scripts/train_yolo_vehicle.py")


if __name__ == "__main__":
    main()
