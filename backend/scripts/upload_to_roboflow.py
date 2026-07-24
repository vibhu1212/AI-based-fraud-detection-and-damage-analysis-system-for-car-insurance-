import os
import sys
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from roboflow import Roboflow

def parse_args():
    parser = argparse.ArgumentParser(description="Upload labeled dataset to Roboflow")
    # 🛡️ Security: Load API key from environment variable to prevent hardcoded secrets
    parser.add_argument("--api-key", type=str, default=os.environ.get("ROBOFLOW_API_KEY"), help="Roboflow API Key")
    parser.add_argument("--project-id", type=str, default="auto-labeled-car-damage-segmentation", help="Roboflow Project ID")
    parser.add_argument("--dataset-dir", type=str, default="backend/datasets/labeled_garage", help="Dataset directory path")
    parser.add_argument("--workers", type=int, default=15, help="Number of concurrent upload workers")
    parser.add_argument("--batch-name", type=str, default="mal_import_batch", help="Batch name for the upload")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Initialize Paths
    dataset_path = Path(args.dataset_dir)
    images_dir = dataset_path / "images"
    labels_dir = dataset_path / "labels"
    classes_file = dataset_path / "_classes.txt"
    progress_file = dataset_path / "upload_progress.txt"
    
    if not images_dir.exists() or not labels_dir.exists():
        print(f"[ERROR] Images or labels directory not found in {args.dataset_dir}")
        sys.exit(1)
        
    if not classes_file.exists():
        print(f"[ERROR] Class mapping file (_classes.txt) not found in {args.dataset_dir}")
        sys.exit(1)

    # 2. Load already uploaded files (resumability)
    uploaded_files = set()
    if progress_file.exists():
        with open(progress_file, "r") as f:
            uploaded_files = {line.strip() for line in f if line.strip()}
            
    print(f"Loaded {len(uploaded_files)} already uploaded images from {progress_file.name}")

    # 3. Find files to upload
    all_image_paths = sorted(list(images_dir.glob("*")))
    images_to_upload = [img for img in all_image_paths if img.name not in uploaded_files]
    
    total_images = len(all_image_paths)
    to_upload_count = len(images_to_upload)
    
    print(f"Total dataset size: {total_images} images")
    print(f"Remaining to upload: {to_upload_count} images")
    
    if to_upload_count == 0:
        print("All images are already uploaded! Nothing to do.")
        return

    # 4. Initialize Roboflow
    if not args.api_key:
        print("[ERROR] Roboflow API key is missing. Please set ROBOFLOW_API_KEY environment variable or pass --api-key.")
        sys.exit(1)

    print(f"Connecting to Roboflow project '{args.project_id}'...")
    try:
        rf = Roboflow(api_key=args.api_key)
        workspace = rf.workspace()
        project = workspace.project(args.project_id)
        print(f"Successfully connected to project: {project.name} ({project.type})")
    except Exception as e:
        print(f"[ERROR] Failed to connect to Roboflow: {e}")
        sys.exit(1)

    # 5. Lock for thread-safe file operations
    progress_lock = threading.Lock()
    completed_count = total_images - to_upload_count
    
    def upload_single_file(image_path):
        nonlocal completed_count
        img_name = image_path.name
        lbl_path = labels_dir / f"{image_path.stem}.txt"
        
        # Check if label exists and is non-empty
        if lbl_path.exists() and lbl_path.stat().st_size > 0:
            ann_path = str(lbl_path)
        else:
            ann_path = None
            
        max_retries = 3
        backoff = 2
        
        for attempt in range(max_retries):
            try:
                t0 = time.time()
                project.upload(
                    image_path=str(image_path),
                    annotation_path=ann_path,
                    annotation_labelmap=str(classes_file),
                    batch_name=args.batch_name,
                    num_retry_uploads=0 # We handle retries ourselves
                )
                elapsed = time.time() - t0
                
                # Write to progress file immediately
                with progress_lock:
                    completed_count += 1
                    with open(progress_file, "a") as pf:
                        pf.write(f"{img_name}\n")
                    
                    status = "Labeled" if ann_path else "Unlabeled"
                    percent = (completed_count / total_images) * 100
                    print(f"[{completed_count}/{total_images}] ({percent:.1f}%) Successfully uploaded {img_name} [{status}] in {elapsed:.2f}s")
                return True
                
            except Exception as e:
                print(f"[WARNING] Attempt {attempt+1}/{max_retries} failed for {img_name}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(backoff ** attempt)
                else:
                    print(f"[ERROR] Permanent failure for {img_name} after {max_retries} attempts.")
                    return False

    # 6. Execute uploads concurrently
    print(f"Starting uploads with {args.workers} parallel workers...")
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(upload_single_file, img_path): img_path for img_path in images_to_upload}
        
        success_count = 0
        failure_count = 0
        
        for future in as_completed(futures):
            img_path = futures[future]
            try:
                success = future.result()
                if success:
                    success_count += 1
                else:
                    failure_count += 1
            except Exception as e:
                print(f"[ERROR] Future returned exception for {img_path.name}: {e}")
                failure_count += 1

    total_elapsed = time.time() - start_time
    print("\n" + "="*40)
    print("🎉 UPLOAD SUMMARY")
    print("="*40)
    print(f"Total time elapsed: {total_elapsed:.1f} seconds ({total_elapsed/60:.2f} minutes)")
    print(f"Average upload speed: {total_elapsed/to_upload_count:.2f} seconds per image")
    print(f"Successfully uploaded: {success_count} images")
    print(f"Failed uploads: {failure_count} images")
    print("="*40)

if __name__ == "__main__":
    main()
