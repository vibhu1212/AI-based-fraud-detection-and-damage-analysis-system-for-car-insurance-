import os
import sys
import shutil
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

def process_unlabeled_dataset(
    model_path: str,
    input_dir: str,
    output_dir: str,
    conf_threshold: float = 0.45,
    sample_limit: int = None,
    save_visualizations: bool = True
):
    print(f"🚀 Initializing Model-Assisted Labeling...")
    print(f"Model: {model_path}")
    print(f"Input Directory: {input_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Confidence Threshold: {conf_threshold}")
    if sample_limit:
        print(f"Processing a sample of the first {sample_limit} images...")
    else:
        print("Processing ALL images...")

    # Load YOLO model
    try:
        model = YOLO(model_path)
        class_names = model.names
        print(f"Loaded model with {len(class_names)} classes.")
    except Exception as e:
        sys.exit(f"[ERROR] Failed to load model: {e}")

    # Resolve paths
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    images_out = output_path / "images"
    labels_out = output_path / "labels"
    viz_out = output_path / "visualizations"

    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    if save_visualizations:
        viz_out.mkdir(parents=True, exist_ok=True)

    # Find all images
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".JPG", ".JPEG", ".PNG", ".WEBP"}
    all_files = sorted(list(input_path.iterdir()))
    image_files = [f for f in all_files if f.suffix in valid_exts]

    if not image_files:
        sys.exit(f"[ERROR] No valid images found in {input_dir}")

    print(f"Found {len(image_files)} total images.")

    # Apply sample limit if requested
    if sample_limit:
        image_files = image_files[:sample_limit]
        print(f"Selected {len(image_files)} images for sample run.")

    # Statistics tracking
    stats = {
        "processed_images": 0,
        "labeled_images": 0,
        "empty_images": 0,
        "class_counts": {},
        "failures": 0
    }

    # Process each image
    for img_file in tqdm(image_files, desc="Labeling images"):
        try:
            # 1. Run inference
            results = model.predict(
                source=str(img_file),
                conf=conf_threshold,
                verbose=False
            )
            if not results:
                stats["failures"] += 1
                continue

            res = results[0]
            orig_shape = res.orig_shape  # (h, w)
            h, w = orig_shape[0], orig_shape[1]

            # 2. Extract masks and labels
            polygons_list = []
            class_ids = []
            confidences = []

            if res.masks is not None and len(res.masks.xy) > 0:
                for idx, poly_pixels in enumerate(res.masks.xy):
                    cls_id = int(res.boxes.cls[idx].item())
                    conf = float(res.boxes.conf[idx].item())
                    
                    if len(poly_pixels) < 3:
                        continue # Need at least 3 points for a polygon

                    # Normalize coordinates
                    norm_coords = []
                    for pt in poly_pixels:
                        nx = pt[0] / w
                        ny = pt[1] / h
                        nx = max(0.0, min(1.0, nx))
                        ny = max(0.0, min(1.0, ny))
                        norm_coords.append(f"{nx:.6f} {ny:.6f}")
                    
                    polygons_list.append((cls_id, " ".join(norm_coords)))
                    class_ids.append(cls_id)
                    confidences.append(conf)

            # 3. Save label file and copy image
            label_filename = img_file.stem + ".txt"
            label_file_path = labels_out / label_filename
            dest_image_path = images_out / img_file.name

            # Copy image
            shutil.copy(img_file, dest_image_path)

            # Write annotations
            if polygons_list:
                with open(label_file_path, "w") as f:
                    for cls_id, coord_str in polygons_list:
                        f.write(f"{cls_id} {coord_str}\n")
                stats["labeled_images"] += 1
                
                # Update statistics
                for c_id in class_ids:
                    class_name = class_names.get(c_id, f"class_{c_id}")
                    stats["class_counts"][class_name] = stats["class_counts"].get(class_name, 0) + 1
            else:
                # Write empty file to represent no detections
                open(label_file_path, "w").close()
                stats["empty_images"] += 1

            stats["processed_images"] += 1

            # 4. Save visualization overlay if requested
            if save_visualizations:
                viz_img = cv2.imread(str(img_file))
                if viz_img is not None:
                    overlay = viz_img.copy()
                    
                    if res.masks is not None and len(res.masks.xy) > 0:
                        for idx, poly_pixels in enumerate(res.masks.xy):
                            cls_id = int(res.boxes.cls[idx].item())
                            class_name = class_names.get(cls_id, f"class_{cls_id}")
                            conf = float(res.boxes.conf[idx].item())
                            
                            pts = np.array(poly_pixels, dtype=np.int32)
                            if len(pts) > 2:
                                np.random.seed(cls_id)
                                color = [int(c) for c in np.random.randint(0, 255, size=3)]
                                
                                cv2.fillPoly(overlay, [pts], color)
                                cv2.polylines(viz_img, [pts], isClosed=True, color=color, thickness=2)
                                
                                label_text = f"{class_name} ({conf:.2f})"
                                text_pos = tuple(pts[0])
                                text_pos = (max(10, text_pos[0]), max(20, text_pos[1]))
                                cv2.putText(
                                    viz_img,
                                    label_text,
                                    text_pos,
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (255, 255, 255),
                                    2,
                                    cv2.LINE_AA
                                )
                                cv2.putText(
                                    viz_img,
                                    label_text,
                                    text_pos,
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    [int(c) for c in color],
                                    1,
                                    cv2.LINE_AA
                                )
                    
                    cv2.addWeighted(overlay, 0.35, viz_img, 0.65, 0, viz_img)
                    viz_save_path = viz_out / f"viz_{img_file.stem}.jpg"
                    cv2.imwrite(str(viz_save_path), viz_img)

        except Exception as e:
            print(f"\n[WARNING] Failed to process image {img_file.name}: {e}")
            stats["failures"] += 1

    # Print final summary
    print("\n" + "="*40)
    print("📊 MODEL-ASSISTED LABELING SUMMARY")
    print("="*40)
    print(f"Total processed: {stats['processed_images']}")
    print(f"Successfully labeled: {stats['labeled_images']}")
    print(f"Empty labels (no detections): {stats['empty_images']}")
    print(f"Failed images: {stats['failures']}")
    print("\nClass Instance Statistics:")
    for cls_name, count in sorted(stats["class_counts"].items(), key=lambda x: x[1], reverse=True):
        print(f"  - {cls_name}: {count}")
    print("="*40)

if __name__ == "__main__":
    MODEL_PATH = "backend/runs/part_segmentation/yolo11l_parts_combined_v2/weights/best.pt"
    INPUT_DIR = "backend/datasets/unlabeled_garage/garage_surveyer_data2"
    OUTPUT_DIR = "backend/datasets/labeled_garage"
    
    sample_limit = 15
    conf_threshold = 0.45

    if len(sys.argv) > 1:
        arg1 = sys.argv[1].lower()
        if arg1 == "all":
            sample_limit = None
        else:
            try:
                sample_limit = int(arg1)
            except ValueError:
                pass

    if len(sys.argv) > 2:
        try:
            conf_threshold = float(sys.argv[2])
        except ValueError:
            pass

    process_unlabeled_dataset(
        model_path=MODEL_PATH,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        conf_threshold=conf_threshold,
        sample_limit=sample_limit,
        save_visualizations=True
    )
