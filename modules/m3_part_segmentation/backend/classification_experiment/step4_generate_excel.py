"""
Step 4 – Generate Excel Workbook with Full Experiment Tracking
===============================================================
Sheets:
  1. Dataset Statistics
  2. Training Summary
  3. Validation Results
  4. Test Results (overall)
  5-7. Per-Class Metrics (Surveyor / Google / Combined)
  8. Comparison – F1
  9. Comparison – Recall
  10. Comparison – Precision
"""

import json
from pathlib import Path
import openpyxl
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side, numbers
)
from openpyxl.utils import get_column_letter
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.series import SeriesLabel

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parents[4]
EXP_DIR   = BASE_DIR / "backend" / "classification_experiment"
STATS_DIR = EXP_DIR / "stats"
LOG_DIR   = EXP_DIR / "training_logs"
EVAL_DIR  = EXP_DIR / "evaluation"
OUT_XLSX  = EXP_DIR / "classification_experiment_results.xlsx"

# ─────────────────────────────────────────────
# Style helpers
# ─────────────────────────────────────────────
PURPLE = "7C3AED"
BLUE   = "3B82F6"
GREEN  = "10B981"
GRAY   = "374151"
WHITE  = "FFFFFF"
LIGHT  = "F3F4F6"

def header_fill(hex_color):
    return PatternFill("solid", fgColor=hex_color)

def alt_fill():
    return PatternFill("solid", fgColor="EDE9FE")

def thin_border():
    s = Side(style="thin", color="D1D5DB")
    return Border(left=s, right=s, top=s, bottom=s)

def hdr(ws, row, col, text, bg=PURPLE, fg=WHITE, bold=True):
    c = ws.cell(row=row, column=col, value=text)
    c.fill = header_fill(bg)
    c.font = Font(color=fg, bold=bold, size=10)
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    c.border = thin_border()
    return c

def cell(ws, row, col, value, bg=None, bold=False, align="center", fmt=None):
    c = ws.cell(row=row, column=col, value=value)
    if bg:
        c.fill = PatternFill("solid", fgColor=bg)
    c.font = Font(bold=bold, size=9)
    c.alignment = Alignment(horizontal=align, vertical="center")
    c.border = thin_border()
    if fmt:
        c.number_format = fmt
    return c

def pct(v):
    return round(float(v) * 100, 2) if v is not None else 0.0

def set_col_widths(ws, widths):
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w

# ─────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────
def load_data():
    with open(STATS_DIR / "unified_classes.json") as f:
        mapping = json.load(f)
    unified = mapping["classes"]

    with open(STATS_DIR / "dataset_stats.json") as f:
        ds_stats = json.load(f)

    with open(LOG_DIR / "training_summary.json") as f:
        tr_summary = json.load(f)

    with open(EVAL_DIR / "all_results.json") as f:
        eval_all = json.load(f)

    return unified, ds_stats, tr_summary, eval_all


# ─────────────────────────────────────────────
# Sheet 1 – Dataset Statistics
# ─────────────────────────────────────────────
def sheet_dataset_stats(wb, unified, ds_stats):
    ws = wb.create_sheet("1 Dataset Statistics")
    ws.freeze_panes = "B3"

    # Header row
    tags = ["surveyor", "google", "combined"]
    headers = ["Class"] + [f"{t.capitalize()} Train" for t in tags] + \
              [f"{t.capitalize()} Val" for t in tags] + [f"{t.capitalize()} Test" for t in tags]
    for col, h in enumerate(headers, 1):
        bg = PURPLE if col == 1 else (BLUE if "Google" in h else (GREEN if "Combined" in h else PURPLE))
        hdr(ws, 1, col, h, bg=bg)

    # Summary rows (totals)
    row = 2
    hdr(ws, row, 1, "TOTAL IMAGES", bg=GRAY)
    for i, tag in enumerate(tags):
        s = ds_stats.get(tag, {})
        cell(ws, row, 2+i, s.get("train", 0), bold=True)
        cell(ws, row, 5+i, s.get("valid", 0), bold=True)
        cell(ws, row, 8+i, s.get("test",  0), bold=True)

    # Per-class rows
    for r, cls in enumerate(unified, 3):
        bg_row = LIGHT if r % 2 == 0 else None
        cell(ws, r, 1, cls, bg=bg_row, align="left")
        for i, tag in enumerate(tags):
            s = ds_stats.get(tag, {})
            train_c = s.get("train_class_counts", {}).get(cls, 0)
            val_c   = s.get("val_class_counts",   {}).get(cls, 0)
            test_c  = s.get("test_class_counts",  {}).get(cls, 0)
            cell(ws, r, 2+i, train_c, bg=bg_row)
            cell(ws, r, 5+i, val_c,   bg=bg_row)
            cell(ws, r, 8+i, test_c,  bg=bg_row)

    set_col_widths(ws, [32] + [12]*9)
    ws.row_dimensions[1].height = 30


# ─────────────────────────────────────────────
# Sheet 2 – Training Summary
# ─────────────────────────────────────────────
def sheet_training_summary(wb, tr_summary):
    ws = wb.create_sheet("2 Training Summary")
    fields = [
        ("Architecture",  "architecture"),
        ("# Classes",     "num_classes"),
        ("Image Size",    "img_size"),
        ("Batch Size",    "batch_size"),
        ("Optimizer",     "optimizer"),
        ("Scheduler",     "scheduler"),
        ("Learning Rate", "learning_rate"),
        ("Weight Decay",  "weight_decay"),
        ("Max Epochs",    "epochs_max"),
        ("Epochs Run",    "epochs_run"),
        ("Early Stop Pat.", "early_stopping_patience"),
        ("Best Val Acc %", None),
        ("Train Time (min)", None),
        ("Hardware",      "hardware"),
        ("Checkpoint",    "checkpoint_path"),
    ]

    hdr(ws, 1, 1, "Parameter",  bg=GRAY)
    hdr(ws, 1, 2, "Surveyor",   bg=PURPLE)
    hdr(ws, 1, 3, "Google",     bg=BLUE)
    hdr(ws, 1, 4, "Combined",   bg=GREEN)

    for r, (label, key) in enumerate(fields, 2):
        bg = LIGHT if r % 2 == 0 else None
        cell(ws, r, 1, label, bg=bg, bold=True, align="left")
        for c, tag in enumerate(["surveyor", "google", "combined"], 2):
            d = tr_summary.get(tag, {})
            if key:
                val = d.get(key, "—")
            elif label == "Best Val Acc %":
                val = round(d.get("best_val_acc", 0) * 100, 2)
            else:
                val = round(d.get("total_training_seconds", 0) / 60, 1)
            cell(ws, r, c, val, bg=bg)

    set_col_widths(ws, [22, 18, 18, 18])


# ─────────────────────────────────────────────
# Sheet 3 – Validation Results
# ─────────────────────────────────────────────
def sheet_validation(wb, eval_all):
    ws = wb.create_sheet("3 Validation Results")
    metrics = ["accuracy", "macro_f1"]
    rows = [("Accuracy %", "accuracy"), ("Macro F1 %", "macro_f1")]

    hdr(ws, 1, 1, "Metric", bg=GRAY)
    hdr(ws, 1, 2, "Surveyor", bg=PURPLE)
    hdr(ws, 1, 3, "Google",   bg=BLUE)
    hdr(ws, 1, 4, "Combined", bg=GREEN)

    for r, (label, key) in enumerate(rows, 2):
        bg = LIGHT if r % 2 == 0 else None
        cell(ws, r, 1, label, bg=bg, bold=True, align="left")
        for c, tag in enumerate(["surveyor", "google", "combined"], 2):
            val = eval_all["model_results"].get(tag, {}).get("validation", {}).get(key, 0)
            cell(ws, r, c, pct(val), bg=bg)

    set_col_widths(ws, [22, 18, 18, 18])


# ─────────────────────────────────────────────
# Sheet 4 – Test Results (Overall)
# ─────────────────────────────────────────────
def sheet_test_overall(wb, eval_all):
    ws = wb.create_sheet("4 Test Results (Overall)")
    metrics = [
        ("Accuracy %",          "accuracy"),
        ("Macro Precision %",   "macro_precision"),
        ("Macro Recall %",      "macro_recall"),
        ("Macro F1 %",          "macro_f1"),
        ("Weighted Precision %","weighted_precision"),
        ("Weighted Recall %",   "weighted_recall"),
        ("Weighted F1 %",       "weighted_f1"),
    ]
    hdr(ws, 1, 1, "Metric",    bg=GRAY)
    hdr(ws, 1, 2, "Surveyor",  bg=PURPLE)
    hdr(ws, 1, 3, "Google",    bg=BLUE)
    hdr(ws, 1, 4, "Combined",  bg=GREEN)

    for r, (label, key) in enumerate(metrics, 2):
        bg = LIGHT if r % 2 == 0 else None
        cell(ws, r, 1, label, bg=bg, bold=True, align="left")
        for c, tag in enumerate(["surveyor", "google", "combined"], 2):
            val = eval_all["model_results"].get(tag, {}).get("overall", {}).get(key, 0)
            cell(ws, r, c, pct(val), bg=bg)

    set_col_widths(ws, [26, 18, 18, 18])


# ─────────────────────────────────────────────
# Sheets 5–7 – Per-Class Metrics (one per model)
# ─────────────────────────────────────────────
def sheet_per_class(wb, tag, bg_color, eval_all, unified):
    _idx_map = {'surveyor': 1, 'google': 2, 'combined': 3}
    ws = wb.create_sheet(f"5-{_idx_map[tag]} {tag.capitalize()} Per-Class")
    ws.freeze_panes = "A2"

    heads = ["Class", "Precision %", "Recall %", "F1 %", "Support"]
    for c, h in enumerate(heads, 1):
        hdr(ws, 1, c, h, bg=bg_color)

    per_cls = eval_all["model_results"].get(tag, {}).get("per_class", {})
    for r, cls in enumerate(unified, 2):
        bg = LIGHT if r % 2 == 0 else None
        d = per_cls.get(cls, {"precision":0,"recall":0,"f1":0,"support":0})
        cell(ws, r, 1, cls, bg=bg, align="left")
        cell(ws, r, 2, pct(d["precision"]), bg=bg)
        cell(ws, r, 3, pct(d["recall"]),    bg=bg)
        cell(ws, r, 4, pct(d["f1"]),        bg=bg)
        cell(ws, r, 5, d["support"],        bg=bg)

    set_col_widths(ws, [34, 14, 12, 10, 10])
    ws.row_dimensions[1].height = 22


# ─────────────────────────────────────────────
# Sheets 8-10 – Comparison Tables
# ─────────────────────────────────────────────
def sheet_comparison(wb, metric: str, key: str, eval_all, unified):
    _num_map = {'f1': 8, 'recall': 9, 'precision': 10}
    ws = wb.create_sheet(f"{_num_map[key]} Compare {metric}")
    ws.freeze_panes = "A2"

    hdr(ws, 1, 1, "Class",    bg=GRAY)
    hdr(ws, 1, 2, "Surveyor", bg=PURPLE)
    hdr(ws, 1, 3, "Google",   bg=BLUE)
    hdr(ws, 1, 4, "Combined", bg=GREEN)
    hdr(ws, 1, 5, "Best",     bg="F59E0B")
    hdr(ws, 1, 6, "Delta (C-S)", bg=GRAY)

    tags = ["surveyor", "google", "combined"]
    for r, cls in enumerate(unified, 2):
        bg = LIGHT if r % 2 == 0 else None
        cell(ws, r, 1, cls, bg=bg, align="left")
        vals = []
        for c, tag in enumerate(tags, 2):
            v = eval_all["model_results"].get(tag, {}).get("per_class", {}).get(cls, {}).get(key, 0)
            v_pct = pct(v)
            vals.append(v_pct)
            cell(ws, r, c, v_pct, bg=bg)
        best = max(vals)
        cell(ws, r, 5, best, bg="FEF9C3", bold=True)
        # Delta: combined - surveyor
        delta = round(vals[2] - vals[0], 2)
        delta_bg = "D1FAE5" if delta > 0 else ("FEE2E2" if delta < 0 else None)
        cell(ws, r, 6, delta, bg=delta_bg)

    set_col_widths(ws, [34, 14, 14, 14, 12, 14])
    ws.row_dimensions[1].height = 22


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("Loading data …")
    unified, ds_stats, tr_summary, eval_all = load_data()

    wb = openpyxl.Workbook()
    # Remove default sheet
    del wb["Sheet"]

    print("Building Sheet 1 – Dataset Statistics …")
    sheet_dataset_stats(wb, unified, ds_stats)

    print("Building Sheet 2 – Training Summary …")
    sheet_training_summary(wb, tr_summary)

    print("Building Sheet 3 – Validation Results …")
    sheet_validation(wb, eval_all)

    print("Building Sheet 4 – Test Results (Overall) …")
    sheet_test_overall(wb, eval_all)

    for tag, bg in [("surveyor","7C3AED"),("google","3B82F6"),("combined","10B981")]:
        print(f"Building Per-Class sheet – {tag} …")
        sheet_per_class(wb, tag, bg, eval_all, unified)

    for metric, key in [("F1 Score","f1"),("Recall","recall"),("Precision","precision")]:
        print(f"Building Comparison sheet – {metric} …")
        sheet_comparison(wb, metric, key, eval_all, unified)

    wb.save(OUT_XLSX)
    print(f"\n✅  Excel workbook saved → {OUT_XLSX}")


if __name__ == "__main__":
    main()
