"""
Update Excel Sheet 5 with main v2 metrics (including Train/Val/Test split)
and detailed class-level validation statistics for each of the 3 models.
Also positions the confusion matrix images next to their respective class tables.
"""

import sys
import os
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from pathlib import Path
import numpy as np
import yaml
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

EXCEL_PATH = ROOT / "AI_Insurance_Weekly_Schedule.xlsx"
RUNS = ROOT / "backend" / "runs" / "part_segmentation"

MODEL_INFO = [
    {
        "run":          "yolo11l_parts_surveyor_v2",
        "select_key":   "surveyor",
        "label":        "Part Seg — Surveyor",
        "yaml":         "m3_surveyor",
    },
    {
        "run":          "yolo11l_parts_google_video_v2",
        "select_key":   "google",
        "label":        "Part Seg — Google/Video",
        "yaml":         "m3_google_video",
    },
    {
        "run":          "yolo11l_parts_combined_v2",
        "select_key":   "combined",
        "label":        "Part Seg — Combined",
        "yaml":         "m3_combined",
    },
]

def get_dataset_counts(select_key: str) -> tuple:
    folder_map = {
        "surveyor": "m3_surveyor",
        "google": "m3_google_video",
        "combined": "m3_combined"
    }
    folder_name = folder_map.get(select_key)
    if not folder_name:
        return 0, 0, 0
    prepared_dir = ROOT / "backend" / "datasets" / "prepared" / folder_name
    train_count = len(list((prepared_dir / "images" / "train").glob("*"))) if (prepared_dir / "images" / "train").exists() else 0
    val_count = len(list((prepared_dir / "images" / "val").glob("*"))) if (prepared_dir / "images" / "val").exists() else 0
    test_count = len(list((prepared_dir / "images" / "test").glob("*"))) if (prepared_dir / "images" / "test").exists() else 0
    return train_count, val_count, test_count

def get_final_metrics(run_name: str) -> dict:
    csv = RUNS / run_name / "results.csv"
    if not csv.exists():
        return {}
    import pandas as pd
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    col_map = "metrics/mAP50(B)"
    if col_map in df.columns:
        best_row = df.loc[df[col_map].idxmax()]
    else:
        best_row = df.iloc[-1]

    def g(col, default=0.0):
        return float(best_row.get(col, default)) if col in df.columns else default

    prec_b  = g("metrics/precision(B)")
    rec_b   = g("metrics/recall(B)")
    map50_b = g("metrics/mAP50(B)")
    prec_m  = g("metrics/precision(M)")
    rec_m   = g("metrics/recall(M)")
    map50_m = g("metrics/mAP50(M)")

    f1_b = (2 * prec_b * rec_b / (prec_b + rec_b)) if (prec_b + rec_b) > 0 else 0
    f1_m = (2 * prec_m * rec_m / (prec_m + rec_m)) if (prec_m + rec_m) > 0 else 0

    return {
        "box_f1":    round(f1_b, 4),
        "box_rec":   round(rec_b, 4),
        "box_map50": round(map50_b, 4),
        "mask_f1":   round(f1_m, 4),
        "mask_rec":  round(rec_m, 4),
        "best_epoch": int(best_row.get("epoch", 0)) if "epoch" in df.columns else 0,
    }

def get_class_stats(model_path: Path, yaml_path: Path) -> dict:
    """Run model validation and extract class-level stats with clean counts."""
    print(f"Running validation for class stats: {model_path.name}")
    model = YOLO(str(model_path))
    metrics = model.val(data=str(yaml_path), split="val", verbose=False)
    
    present_indices = metrics.ap_class_index.tolist()
    
    with open(yaml_path, 'r') as f:
        ydata = yaml.safe_load(f)
    unified_names = ydata["names"]
    
    # Count images/instances from labels/val (filtering out corrupt images ignored by YOLO)
    prepared_dir = yaml_path.parent
    val_images_dir = prepared_dir / "images" / "val"
    val_labels_dir = prepared_dir / "labels" / "val"
    
    images_count = {i: 0 for i in range(len(unified_names))}
    instances_count = {i: 0 for i in range(len(unified_names))}
    
    if val_labels_dir.exists():
        for txt in val_labels_dir.glob("*.txt"):
            stem = txt.stem
            img_path = None
            for ext in ['.jpg', '.jpeg', '.png', '.webp', '.avif']:
                p = val_images_dir / (stem + ext)
                if p.exists():
                    img_path = p
                    break
            if not img_path:
                continue
            try:
                with Image.open(img_path) as img:
                    img.verify()
            except Exception:
                continue # ignored by YOLO
                
            seen_in_image = set()
            with open(txt, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        cls_id = int(parts[0])
                        if cls_id in instances_count:
                            instances_count[cls_id] += 1
                            seen_in_image.add(cls_id)
            for cls_id in seen_in_image:
                images_count[cls_id] += 1
                
    # Build list of classes present
    class_rows = []
    for idx, class_idx in enumerate(present_indices):
        class_name = unified_names[class_idx]
        imgs = images_count.get(class_idx, 0)
        insts = instances_count.get(class_idx, 0)
        
        box_p = float(metrics.box.p[idx])
        box_r = float(metrics.box.r[idx])
        box_map50 = float(metrics.box.ap50[idx])
        box_map50_95 = float(metrics.box.ap[idx])
        
        mask_p = float(metrics.seg.p[idx])
        mask_r = float(metrics.seg.r[idx])
        mask_map50 = float(metrics.seg.ap50[idx])
        mask_map50_95 = float(metrics.seg.ap[idx])
        
        class_rows.append({
            "class_name": class_name,
            "images": imgs,
            "instances": insts,
            "box_p": box_p,
            "box_r": box_r,
            "box_map50": box_map50,
            "box_map50_95": box_map50_95,
            "mask_p": mask_p,
            "mask_r": mask_r,
            "mask_map50": mask_map50,
            "mask_map50_95": mask_map50_95
        })
        
    # Count total valid validation images
    valid_images_count = 0
    if val_images_dir.exists():
        for img_path in val_images_dir.glob("*"):
            try:
                with Image.open(img_path) as img:
                    img.verify()
                valid_images_count += 1
            except Exception:
                continue

    # Get overall aggregate row ('all')
    all_row = {
        "class_name": "all",
        "images": valid_images_count,
        "instances": sum(instances_count.values()),
        "box_p": float(metrics.box.mp),
        "box_r": float(metrics.box.mr),
        "box_map50": float(metrics.box.map50),
        "box_map50_95": float(metrics.box.map),
        "mask_p": float(metrics.seg.mp),
        "mask_r": float(metrics.seg.mr),
        "mask_map50": float(metrics.seg.map50),
        "mask_map50_95": float(metrics.seg.map)
    }
    
    return {
        "classes": class_rows,
        "all": all_row
    }

def update_excel_sheet():
    print("Loading workbook...")
    wb = openpyxl.load_workbook(str(EXCEL_PATH))
    ws = wb["classification model stats"]
    
    # 1. Clear rows 11 to 260 of Columns A to Z to start fresh
    print("Clearing worksheet area for class stats...")
    blank_font = Font()
    blank_fill = PatternFill(fill_type=None)
    blank_align = Alignment()
    blank_brd = Border()
    for r in range(11, 260):
        for c in range(1, 27):
            cell = ws.cell(row=r, column=c)
            cell.value = None
            cell.font = blank_font
            cell.fill = blank_fill
            cell.alignment = blank_align
            cell.border = blank_brd
            cell.number_format = "General"
        # Reset row height
        ws.row_dimensions[r].height = None
        
    # Also unmerge any merged cells in rows 11 to 260
    to_unmerge = [str(m) for m in ws.merged_cells.ranges if m.min_row >= 11]
    for ref in to_unmerge:
        ws.unmerge_cells(ref)

    # 2. Main table headers update (Rows 6-10)
    print("Updating main M3 summary table headers and results...")
    
    # Headers in Row 7:
    headers = [
        "Model Variant", "Architecture", "Classes",
        "Train Images", "Val Images", "Test Images",
        "Box F1 (Val)", "Box Recall (Val)", "mAP@50 (Val)",
        "Mask F1 (Val)", "Mask Recall (Val)",
        "QuickShare Recall", "QuickShare F1",
        "Weight Path"
    ]
    
    thin = Side(border_style="thin", color="D9D9D9")
    brd = Border(left=thin, right=thin, top=thin, bottom=thin)
    
    # Row 6 Banner:
    ws.merge_cells(start_row=6, start_column=1, end_row=6, end_column=14)
    t = ws.cell(row=6, column=1,
        value="Newly Trained M3 YOLO11l-seg Part Segmentation Models (40 Classes) — v2 Retrain · Post-Optimisation Results")
    t.font = Font(name="Arial", size=11, bold=True, color="FFFFFF")
    t.fill = PatternFill(start_color="1F3864", end_color="1F3864", fill_type="solid")
    t.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[6].height = 24

    for ci, h in enumerate(headers, 1):
        c = ws.cell(row=7, column=ci, value=h)
        c.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
        c.fill = PatternFill(start_color="2F5597", end_color="2F5597", fill_type="solid")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = brd
    ws.row_dimensions[7].height = 30

    # QuickShare values from previous run (hardcoded or extracted from script)
    qs_results = {
        "surveyor": (0.949, 0.607),
        "google": (0.949, 0.597),
        "combined": (0.990, 0.632)
    }

    # Populate main rows 8, 9, 10
    pct = "0.0%"
    num = "#,##0"
    
    for ri, info in enumerate(MODEL_INFO):
        r = 8 + ri
        ws.row_dimensions[r].height = 20
        
        tr, val, te = get_dataset_counts(info["select_key"])
        metrics = get_final_metrics(info["run"])
        qs_rec, qs_f1 = qs_results[info["select_key"]]
        
        vals = [
            info["label"], "YOLO11l-seg", 40,
            tr, val, te,
            metrics["box_f1"], metrics["box_rec"], metrics["box_map50"],
            metrics["mask_f1"], metrics["mask_rec"],
            qs_rec, qs_f1,
            f"backend/runs/part_segmentation/{info['run']}/weights/best.pt"
        ]
        
        fmts = ["General", "General", num, num, num, num, pct, pct, pct, pct, pct, pct, pct, "General"]
        bolds = [True] + [False] * 13
        haligns = ["left"] + ["center"] * 12 + ["left"]
        
        for ci, (val_item, fmt, bold, halign) in enumerate(zip(vals, fmts, bolds, haligns), 1):
            c = ws.cell(row=r, column=ci, value=val_item)
            c.font = Font(name="Calibri", size=11, bold=bold)
            c.alignment = Alignment(horizontal=halign, vertical="center")
            c.border = brd
            c.number_format = fmt

    # Setup styles for class tables
    header_fill = PatternFill(start_color="305496", end_color="305496", fill_type="solid")
    header_font = Font(name="Arial", size=9, bold=True, color="FFFFFF")
    title_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    title_font = Font(name="Arial", size=10, bold=True, color="1F3864")
    
    class_headers = [
        "Class Name", "Images", "Instances", 
        "Box P", "Box R", "Box mAP@50", "Box mAP@50-95",
        "Mask P", "Mask R", "Mask mAP@50", "Mask mAP@50-95"
    ]
    
    # 3. Process each model separately
    model_start_rows = [12, 55, 98]
    image_anchor_rows = [13, 56, 99]
    
    for info, s_row in zip(MODEL_INFO, model_start_rows):
        model_path = RUNS / info["run"] / "weights" / "best.pt"
        yaml_path = ROOT / "backend" / "datasets" / "prepared" / info["yaml"] / "data.yaml"
        
        # Get metrics
        stats = get_class_stats(model_path, yaml_path)
        
        # Heading Banner (A{s_row}:K{s_row})
        ws.merge_cells(start_row=s_row, start_column=1, end_row=s_row, end_column=11)
        banner_cell = ws.cell(row=s_row, column=1, value=f"{info['label']} — Detailed Class-Level Performance Metrics")
        banner_cell.font = title_font
        banner_cell.fill = title_fill
        banner_cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
        ws.row_dimensions[s_row].height = 24
        
        # Table Headers (Row s_row + 1)
        h_row = s_row + 1
        ws.row_dimensions[h_row].height = 22
        for ci, h in enumerate(class_headers, 1):
            c = ws.cell(row=h_row, column=ci, value=h)
            c.font = header_font
            c.fill = header_fill
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = brd
            
        # Put "all" summary row first (Row s_row + 2)
        r_all = h_row + 1
        ws.row_dimensions[r_all].height = 18
        all_data = stats["all"]
        all_vals = [
            all_data["class_name"].upper(), all_data["images"], all_data["instances"],
            all_data["box_p"], all_data["box_r"], all_data["box_map50"], all_data["box_map50_95"],
            all_data["mask_p"], all_data["mask_r"], all_data["mask_map50"], all_data["mask_map50_95"]
        ]
        all_fmts = ["General", num, num, pct, pct, pct, pct, pct, pct, pct, pct]
        for ci, (val, fmt) in enumerate(zip(all_vals, all_fmts), 1):
            c = ws.cell(row=r_all, column=ci, value=val)
            c.font = Font(name="Calibri", size=10, bold=True)
            c.fill = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
            c.alignment = Alignment(horizontal="left" if ci == 1 else "center", vertical="center")
            c.border = brd
            c.number_format = fmt
            
        # Put individual classes
        curr_row = r_all + 1
        for class_data in stats["classes"]:
            ws.row_dimensions[curr_row].height = 18
            vals = [
                class_data["class_name"], class_data["images"], class_data["instances"],
                class_data["box_p"], class_data["box_r"], class_data["box_map50"], class_data["box_map50_95"],
                class_data["mask_p"], class_data["mask_r"], class_data["mask_map50"], class_data["mask_map50_95"]
            ]
            for ci, (val, fmt) in enumerate(zip(vals, all_fmts), 1):
                c = ws.cell(row=curr_row, column=ci, value=val)
                c.font = Font(name="Calibri", size=10)
                c.alignment = Alignment(horizontal="left" if ci == 1 else "center", vertical="center")
                c.border = brd
                c.number_format = fmt
            curr_row += 1
            
    # 4. Move Confusion Matrix images to Column M (col index 12, which is M)
    print("Positioning Confusion Matrix Heatmap images next to tables...")
    images_sorted = sorted(ws._images, key=lambda img: img.anchor._from.row if hasattr(img.anchor, '_from') else 999)
    if len(images_sorted) >= 3:
        for idx, (img, anchor_row) in enumerate(zip(images_sorted[:3], image_anchor_rows)):
            print(f"Moving Image {idx} to Row {anchor_row}, Col M...")
            img.anchor._from.col = 12  # Column M
            img.anchor._from.row = anchor_row - 1 # 0-indexed row index
            if img.anchor.to:
                img.anchor.to.col = 22 # Column W
                img.anchor.to.row = (anchor_row - 1) + 29
            
            # Write a label at Column M above the image
            ws.cell(row=anchor_row - 1, column=13, value=f"{MODEL_INFO[idx]['label']} — Confusion Matrix Heatmap").font = Font(name="Arial", size=10, bold=True, color="1F3864")
    else:
        print(f"⚠️  Expected 3 images in the sheet, but only found {len(images_sorted)}!")

    # 5. Make sure columns are wide enough
    col_widths = {
        "A": 30, "B": 10, "C": 10, "D": 10, "E": 10, "F": 12, "G": 14, "H": 10, "I": 10, "J": 12, "K": 14,
        "L": 4,  "M": 30
    }
    for col, width in col_widths.items():
        ws.column_dimensions[col].width = width

    # Save
    print(f"Saving workbook to {EXCEL_PATH}...")
    wb.save(str(EXCEL_PATH))
    print("🎉 Excel sheet updated successfully with all class-level stats and image layouts!")

if __name__ == "__main__":
    update_excel_sheet()
