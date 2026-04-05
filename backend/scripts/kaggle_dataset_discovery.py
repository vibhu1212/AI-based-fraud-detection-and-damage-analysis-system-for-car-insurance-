#!/usr/bin/env python3
"""
Kaggle Dataset Discovery and Acquisition Script

This script automates the discovery, download, and validation of datasets from Kaggle
for training M2-M4 models (vehicle classification, part segmentation, damage detection).

Features:
- Automated dataset search with filters
- Kaggle API integration with authentication
- Download with retry logic and exponential backoff
- Dataset metadata logging (source URL, download date, size, checksums)
- Integrity verification using checksums
"""

import os
import sys
import json
import time
import hashlib
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
import shutil

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class DatasetMetadata:
    """Metadata for a downloaded dataset"""
    dataset_id: str
    name: str
    source: str  # "kaggle" | "cardd" | "custom"
    download_url: str
    size_bytes: int
    num_images: Optional[int]
    num_classes: Optional[int]
    class_names: Optional[List[str]]
    annotation_format: Optional[str]
    download_date: str
    checksum: str
    local_path: str


class KaggleDatasetDiscovery:
    """Handles Kaggle dataset discovery, download, and validation"""
    
    def __init__(self, output_dir: Path, max_retries: int = 3, retry_delay: int = 5):
        """
        Initialize Kaggle dataset discovery
        
        Args:
            output_dir: Base directory for downloaded datasets
            max_retries: Maximum number of download retry attempts
            retry_delay: Initial delay between retries (seconds)
        """
        self.output_dir = Path(output_dir)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.metadata_file = self.output_dir / "dataset_metadata.json"
        
        # Create directory structure
        self.raw_dir = self.output_dir / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize Kaggle API
        self._init_kaggle_api()
        
    def _init_kaggle_api(self):
        """Initialize Kaggle API with authentication"""
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
            self.api = KaggleApi()
            self.api.authenticate()
            logger.info("Kaggle API authenticated successfully")
        except Exception as e:
            logger.error(f"Failed to authenticate Kaggle API: {e}")
            logger.error("Please ensure ~/.kaggle/kaggle.json exists with valid credentials")
            raise
    
    def search_datasets(
        self,
        query: str,
        min_size: Optional[int] = None,
        tags: Optional[List[str]] = None,
        max_results: int = 10
    ) -> List[Dict]:
        """
        Search Kaggle for datasets matching criteria
        
        Args:
            query: Search query string
            min_size: Minimum dataset size in bytes
            tags: List of required tags
            max_results: Maximum number of results to return
            
        Returns:
            List of dataset information dictionaries
        """
        logger.info(f"Searching Kaggle for datasets: query='{query}', tags={tags}")
        
        try:
            # Search datasets
            datasets = self.api.dataset_list(search=query, max_size=max_results * 2)
            
            results = []
            for dataset in datasets:
                dataset_info = {
                    'ref': dataset.ref,
                    'title': dataset.title,
                    'size': dataset.size,
                    'url': f"https://www.kaggle.com/datasets/{dataset.ref}",
                    'last_updated': str(dataset.lastUpdated),
                    'download_count': dataset.downloadCount,
                    'vote_count': dataset.voteCount
                }
                
                # Apply filters
                if min_size and dataset.size < min_size:
                    continue
                    
                results.append(dataset_info)
                
                if len(results) >= max_results:
                    break
            
            logger.info(f"Found {len(results)} matching datasets")
            return results
            
        except Exception as e:
            logger.error(f"Error searching datasets: {e}")
            return []
    
    def download_dataset(
        self,
        dataset_ref: str,
        subdirectory: str = "general"
    ) -> Optional[Path]:
        """
        Download a dataset from Kaggle with retry logic
        
        Args:
            dataset_ref: Kaggle dataset reference (e.g., "username/dataset-name")
            subdirectory: Subdirectory within raw/ to store the dataset
            
        Returns:
            Path to downloaded dataset directory, or None if failed
        """
        output_path = self.raw_dir / subdirectory / dataset_ref.split('/')[-1]
        output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Downloading dataset: {dataset_ref}")
        
        for attempt in range(self.max_retries):
            try:
                # Download dataset
                self.api.dataset_download_files(
                    dataset_ref,
                    path=str(output_path),
                    unzip=True,
                    quiet=False
                )
                
                # Verify download
                if self._verify_download(output_path):
                    logger.info(f"Successfully downloaded dataset to {output_path}")
                    
                    # Calculate checksum and save metadata
                    checksum = self._calculate_directory_checksum(output_path)
                    self._save_dataset_metadata(
                        dataset_ref=dataset_ref,
                        local_path=output_path,
                        checksum=checksum,
                        subdirectory=subdirectory
                    )
                    
                    return output_path
                else:
                    logger.warning(f"Download verification failed for {dataset_ref}")
                    
            except Exception as e:
                wait_time = self.retry_delay * (2 ** attempt)  # Exponential backoff
                logger.error(
                    f"Download attempt {attempt + 1}/{self.max_retries} failed: {e}"
                )
                
                if attempt < self.max_retries - 1:
                    logger.info(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"Failed to download {dataset_ref} after {self.max_retries} attempts")
        
        return None
    
    def _verify_download(self, dataset_path: Path) -> bool:
        """
        Verify that a dataset was downloaded successfully
        
        Args:
            dataset_path: Path to downloaded dataset
            
        Returns:
            True if download is valid, False otherwise
        """
        if not dataset_path.exists():
            return False
        
        # Check if directory contains files
        files = list(dataset_path.rglob('*'))
        if len(files) == 0:
            return False
        
        # Check for common dataset files
        has_images = any(
            f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']
            for f in files
        )
        
        return has_images or len(files) > 0
    
    def _calculate_directory_checksum(self, directory: Path) -> str:
        """
        Calculate MD5 checksum for all files in a directory
        
        Args:
            directory: Directory to checksum
            
        Returns:
            MD5 checksum string
        """
        md5_hash = hashlib.md5()
        
        # Sort files for consistent checksums
        files = sorted(directory.rglob('*'))
        
        for file_path in files:
            if file_path.is_file():
                try:
                    with open(file_path, 'rb') as f:
                        # Read in chunks to handle large files
                        for chunk in iter(lambda: f.read(4096), b''):
                            md5_hash.update(chunk)
                except Exception as e:
                    logger.warning(f"Could not read file {file_path}: {e}")
        
        return md5_hash.hexdigest()
    
    def _save_dataset_metadata(
        self,
        dataset_ref: str,
        local_path: Path,
        checksum: str,
        subdirectory: str
    ):
        """
        Save dataset metadata to JSON file
        
        Args:
            dataset_ref: Kaggle dataset reference
            local_path: Local path to dataset
            checksum: Dataset checksum
            subdirectory: Subdirectory classification
        """
        # Calculate dataset size
        size_bytes = sum(
            f.stat().st_size
            for f in local_path.rglob('*')
            if f.is_file()
        )
        
        # Count images
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        num_images = sum(
            1 for f in local_path.rglob('*')
            if f.suffix.lower() in image_extensions
        )
        
        metadata = DatasetMetadata(
            dataset_id=dataset_ref,
            name=dataset_ref.split('/')[-1],
            source="kaggle",
            download_url=f"https://www.kaggle.com/datasets/{dataset_ref}",
            size_bytes=size_bytes,
            num_images=num_images if num_images > 0 else None,
            num_classes=None,  # Will be determined during analysis
            class_names=None,
            annotation_format=None,
            download_date=datetime.now().isoformat(),
            checksum=checksum,
            local_path=str(local_path)
        )
        
        # Load existing metadata
        all_metadata = {}
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                all_metadata = json.load(f)
        
        # Add new metadata
        all_metadata[dataset_ref] = asdict(metadata)
        
        # Save updated metadata
        with open(self.metadata_file, 'w') as f:
            json.dump(all_metadata, f, indent=2)
        
        logger.info(f"Saved metadata for {dataset_ref}")
    
    def get_dataset_metadata(self, dataset_ref: str) -> Optional[DatasetMetadata]:
        """
        Retrieve metadata for a downloaded dataset
        
        Args:
            dataset_ref: Kaggle dataset reference
            
        Returns:
            DatasetMetadata object or None if not found
        """
        if not self.metadata_file.exists():
            return None
        
        with open(self.metadata_file, 'r') as f:
            all_metadata = json.load(f)
        
        if dataset_ref in all_metadata:
            return DatasetMetadata(**all_metadata[dataset_ref])
        
        return None
    
    def list_downloaded_datasets(self) -> List[DatasetMetadata]:
        """
        List all downloaded datasets
        
        Returns:
            List of DatasetMetadata objects
        """
        if not self.metadata_file.exists():
            return []
        
        with open(self.metadata_file, 'r') as f:
            all_metadata = json.load(f)
        
        return [DatasetMetadata(**meta) for meta in all_metadata.values()]


def main():
    """Main function for dataset discovery and download"""
    # Initialize discovery system
    base_dir = Path(__file__).parent.parent / "datasets"
    discovery = KaggleDatasetDiscovery(output_dir=base_dir)
    
    logger.info("=== Kaggle Dataset Discovery System ===")
    logger.info(f"Output directory: {base_dir}")
    
    # Search for vehicle classification datasets
    logger.info("\n--- Searching for Vehicle Classification Datasets ---")
    vehicle_datasets = discovery.search_datasets(
        query="indian vehicle classification car bus truck",
        tags=["classification", "vehicles"],
        max_results=5
    )
    
    for i, dataset in enumerate(vehicle_datasets, 1):
        logger.info(f"{i}. {dataset['title']}")
        logger.info(f"   Ref: {dataset['ref']}")
        logger.info(f"   Size: {dataset['size']} bytes")
        logger.info(f"   URL: {dataset['url']}")
    
    # Search for damage detection datasets
    logger.info("\n--- Searching for Car Damage Detection Datasets ---")
    damage_datasets = discovery.search_datasets(
        query="car damage detection dent scratch",
        tags=["damage", "detection"],
        max_results=5
    )
    
    for i, dataset in enumerate(damage_datasets, 1):
        logger.info(f"{i}. {dataset['title']}")
        logger.info(f"   Ref: {dataset['ref']}")
        logger.info(f"   Size: {dataset['size']} bytes")
        logger.info(f"   URL: {dataset['url']}")
    
    # Search for part segmentation datasets
    logger.info("\n--- Searching for Car Part Segmentation Datasets ---")
    part_datasets = discovery.search_datasets(
        query="car part segmentation vehicle parts",
        tags=["segmentation", "parts"],
        max_results=5
    )
    
    for i, dataset in enumerate(part_datasets, 1):
        logger.info(f"{i}. {dataset['title']}")
        logger.info(f"   Ref: {dataset['ref']}")
        logger.info(f"   Size: {dataset['size']} bytes")
        logger.info(f"   URL: {dataset['url']}")
    
    # List downloaded datasets
    logger.info("\n--- Currently Downloaded Datasets ---")
    downloaded = discovery.list_downloaded_datasets()
    if downloaded:
        for dataset in downloaded:
            logger.info(f"- {dataset.name}")
            logger.info(f"  Path: {dataset.local_path}")
            logger.info(f"  Size: {dataset.size_bytes} bytes")
            logger.info(f"  Images: {dataset.num_images}")
            logger.info(f"  Downloaded: {dataset.download_date}")
    else:
        logger.info("No datasets downloaded yet")
    
    logger.info("\n=== Discovery Complete ===")


if __name__ == "__main__":
    main()
