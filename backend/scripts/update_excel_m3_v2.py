"""
Auto-evaluate M3 v2 models on QuickShare and update Excel with final stats.
"""

import sys
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from pathlib import Path
import cv2

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.services.part_segmenter import PartSegmenter

RUNS = ROOT / "backend" / "runs" / "part_segmentation"
EXCEL_PATH = ROOT / "AI_Insurance_Weekly_Schedule.xlsx"
QUICKSHARE_DIR = ROOT / "datasets" / "QuickShare_2603162320"

def get_dataset_counts(select_key: str) -> tuple:
    folder_map = {
        "surveyor": "m3_surveyor",
        "google": "m3_google_video",
        "combined": "m3_combined"
    }
    folder_name = folder_map.get(select_key)
    if not folder_name:
        return 0, 0
    prepared_dir = ROOT / "backend" / "datasets" / "prepared" / folder_name
    train_count = len(list((prepared_dir / "images" / "train").glob("*"))) if (prepared_dir / "images" / "train").exists() else 0
    val_count = len(list((prepared_dir / "images" / "val").glob("*"))) if (prepared_dir / "images" / "val").exists() else 0
    return train_count, val_count

MODEL_INFO = [
    {
        "run":          "yolo11l_parts_surveyor_v2",
        "select_key":   "surveyor",
        "label":        "Part Seg — Surveyor",
    },
    {
        "run":          "yolo11l_parts_google_video_v2",
        "select_key":   "google",
        "label":        "Part Seg — Google/Video",
    },
    {
        "run":          "yolo11l_parts_combined_v2",
        "select_key":   "combined",
        "label":        "Part Seg — Combined",
    },
]

def get_final_metrics(run_name: str) -> dict:
    """Read last row of results.csv for best epoch metrics."""
    csv = RUNS / run_name / "results.csv"
    if not csv.exists():
        return {}
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    # Find best mAP50(B) row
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

    # Box F1
    f1_b = (2 * prec_b * rec_b / (prec_b + rec_b)) if (prec_b + rec_b) > 0 else 0
    # Mask F1
    f1_m = (2 * prec_m * rec_m / (prec_m + rec_m)) if (prec_m + rec_m) > 0 else 0

    return {
        "box_f1":    round(f1_b, 4),
        "box_rec":   round(rec_b, 4),
        "box_map50": round(map50_b, 4),
        "mask_f1":   round(f1_m, 4),
        "mask_rec":  round(rec_m, 4),
        "best_epoch": int(best_row.get("epoch", 0)) if "epoch" in df.columns else 0,
    }

def run_quickshare_eval(select_key: str) -> tuple:
    """Run QuickShare evaluation using the newly trained model weights."""
    print(f"Running QuickShare evaluation for model: {select_key}")
    seg = PartSegmenter(model_select=select_key)
    if seg.model is None:
        print(f"  [Error] Failed to load model weights for {select_key}!")
        return 0.0, 0.0

    images = sorted(QUICKSHARE_DIR.glob("*.jpg"))
    if not images:
        print("  [Error] No QuickShare images found!")
        return 0.0, 0.0

    detections = 0
    total = 0
    parts_total = 0
    conf_sum = 0.0

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        r = seg.segment(img)
        parts = [p for p in r.get("parts", []) if not p.get("inferred", False)]
        total += 1
        if len(parts) > 0:
            detections += 1
        parts_total += len(parts)
        if parts:
            conf_sum += sum(p.get("confidence", 0) for p in parts) / len(parts)

    recall = detections / total if total > 0 else 0.0
    avg_conf = conf_sum / detections if detections > 0 else 0.0
    precision_proxy = avg_conf
    f1 = (2 * precision_proxy * recall / (precision_proxy + recall)) if (precision_proxy + recall) > 0 else 0.0

    print(f"  QuickShare Recall: {recall:.3f}, F1: {f1:.3f}")
    return recall, f1

def update_excel(rows_data: list):
    wb = openpyxl.load_workbook(str(EXCEL_PATH))
    ws = wb["classification model stats"]

    # Unmerge rows 5-20
    to_remove = [str(m) for m in ws.merged_cells.ranges
                 if m.min_row >= 5 and m.max_row <= 20]
    for ref in to_remove:
        ws.unmerge_cells(ref)

    # Clear rows 5-20
    blank_font  = Font()
    blank_fill  = PatternFill(fill_type=None)
    blank_align = Alignment()
    blank_brd   = Border()
    for r in range(5, 21):
        for c in range(1, 15):
            cell = ws.cell(row=r, column=c)
            cell.value = None
            cell.font = blank_font
            cell.fill = blank_fill
            cell.alignment = blank_align
            cell.border = blank_brd
            cell.number_format = "General"
        ws.row_dimensions[r].height = None

    thin = Side(border_style="thin", color="D9D9D9")
    brd  = Border(left=thin, right=thin, top=thin, bottom=thin)
    pct  = "0.0%"
    num  = "#,##0"

    # Row 5: gap
    ws.row_dimensions[5].height = 10

    # Row 6: banner
    ws.merge_cells(start_row=6, start_column=1, end_row=6, end_column=13)
    t = ws.cell(row=6, column=1,
        value="Newly Trained M3 YOLO11l-seg Part Segmentation Models (40 Classes) — v2 Retrain · Post-Optimisation Results")
    t.font      = Font(name="Arial", size=11, bold=True, color="FFFFFF")
    t.fill      = PatternFill(start_color="1F3864", end_color="1F3864", fill_type="solid")
    t.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[6].height = 24

    # Row 7: headers
    headers = [
        "Model Variant", "Architecture", "Classes",
        "Train Images", "Val Images",
        "Box F1 (Val)", "Box Recall (Val)", "mAP@50 (Val)",
        "Mask F1 (Val)", "Mask Recall (Val)",
        "QuickShare Recall", "QuickShare F1",
        "Weight Path"
    ]
    for ci, h in enumerate(headers, 1):
        c = ws.cell(row=7, column=ci, value=h)
        c.font      = Font(name="Arial", size=10, bold=True, color="FFFFFF")
        c.fill      = PatternFill(start_color="2F5597", end_color="2F5597", fill_type="solid")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border    = brd
    ws.row_dimensions[7].height = 30

    # Rows 8-10: data
    for ri, row in enumerate(rows_data):
        r = 8 + ri
        ws.row_dimensions[r].height = 20
        vals = [
            row["label"], "YOLO11l-seg", 40,
            row["train"], row["val"],
            row["box_f1"], row["box_rec"], row["box_map50"],
            row["mask_f1"], row["mask_rec"],
            row["qs_recall"], row["qs_f1"],
            f"backend/runs/part_segmentation/{row['run']}/weights/best.pt"
        ]
        fmts = ["General","General",num,num,num,pct,pct,pct,pct,pct,pct,pct,"General"]
        bolds = [True] + [False]*12
        haligns = ["left"] + ["center"]*11 + ["left"]

        for ci, (val, fmt, bold, halign) in enumerate(zip(vals, fmts, bolds, haligns), 1):
            c = ws.cell(row=r, column=ci, value=val)
            c.font          = Font(name="Calibri", size=11, bold=bold)
            c.alignment     = Alignment(horizontal=halign, vertical="center")
            c.border        = brd
            if isinstance(val, float):
                c.number_format = fmt
            else:
                c.number_format = "General"

    # Column widths
    col_widths = [34, 14, 9, 13, 10, 13, 15, 13, 13, 15, 18, 14, 65]
    for ci, w in enumerate(col_widths, 1):
        ws.column_dimensions[get_column_letter(ci)].width = w

    wb.save(str(EXCEL_PATH))
    print("✅ Excel sheet updated with v2 training and QuickShare results!")

if __name__ == "__main__":
    rows_data = []
    for info in MODEL_INFO:
        metrics = get_final_metrics(info["run"])
        if not metrics:
            print(f"⚠️  No results.csv for {info['run']} — skipping")
            continue
        
        # Get dynamic counts
        tr_cnt, val_cnt = get_dataset_counts(info["select_key"])
        info_copy = {**info, "train": tr_cnt, "val": val_cnt}
        
        # Run QuickShare eval
        qs_recall, qs_f1 = run_quickshare_eval(info["select_key"])
        
        rows_data.append({
            **info_copy,
            **metrics,
            "qs_recall": qs_recall,
            "qs_f1": qs_f1
        })
        print(f"  {info['label']:35s}  Box mAP@50={metrics['box_map50']:.3f}  "
              f"Box F1={metrics['box_f1']:.3f}  Mask F1={metrics['mask_f1']:.3f}  "
              f"QS Recall={qs_recall:.3f}  (epoch {metrics['best_epoch']})")

    if rows_data:
        update_excel(rows_data)
    else:
        print("No completed models found — training may still be running.")
