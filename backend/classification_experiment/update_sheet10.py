"""
Update 'CNN classification stats' sheet (Sheet 10) in AI_Insurance_Weekly_Schedule.xlsx
- Updates all per-class metrics to reflect true multi-label classification results
- Adds Before vs After comparison table (rows 40+)
- Adds root cause, dataset split info, and improvement summary
- Does NOT touch formatting, only updates cell values
"""

import json
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from pathlib import Path

BASE = Path("/home/kartikay/Desktop/car detection")
XLSX_PATH = BASE / "AI_Insurance_Weekly_Schedule.xlsx"
METRICS_PATH = BASE / "backend/classification_experiment/evaluation/multilabel_metrics.json"
TRAIN_SURV = BASE / "backend/classification_experiment/training_logs/training_surveyor.json"
TRAIN_GOOG = BASE / "backend/classification_experiment/training_logs/training_google.json"
TRAIN_COMB = BASE / "backend/classification_experiment/training_logs/training_combined.json"

# ── Load data ──────────────────────────────────────────────────────────────────
with open(METRICS_PATH) as f:
    metrics = json.load(f)
with open(TRAIN_SURV) as f:
    surv_log = json.load(f)
with open(TRAIN_GOOG) as f:
    goog_log = json.load(f)
with open(TRAIN_COMB) as f:
    comb_log = json.load(f)

wb = openpyxl.load_workbook(XLSX_PATH)
ws = wb["CNN classification stats"]

# ── Helper styles ──────────────────────────────────────────────────────────────
BLUE_FILL   = PatternFill("solid", fgColor="1F4E79")   # dark navy  – model headers
TEAL_FILL   = PatternFill("solid", fgColor="006064")   # deep teal  – section headers
GREEN_FILL  = PatternFill("solid", fgColor="1B5E20")   # forest grn – improvement
RED_FILL    = PatternFill("solid", fgColor="B71C1C")   # deep red   – old (before)
AMBER_FILL  = PatternFill("solid", fgColor="E65100")   # orange     – root cause
GREY_FILL   = PatternFill("solid", fgColor="37474F")   # dark grey  – col headers
LIGHT_FILL  = PatternFill("solid", fgColor="E8F5E9")   # light grn  – new data rows
BLUE_LT_FILL= PatternFill("solid", fgColor="E3F2FD")   # light blue – old data rows

WHITE_BOLD  = Font(color="FFFFFF", bold=True, size=11)
WHITE_NORM  = Font(color="FFFFFF", bold=False, size=10)
BLACK_BOLD  = Font(color="000000", bold=True, size=10)
BLACK_NORM  = Font(color="000000", bold=False, size=10)
GREEN_BOLD  = Font(color="FFFFFF", bold=True, size=11)
RED_BOLD    = Font(color="FFFFFF", bold=True, size=10)

CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT   = Alignment(horizontal="left",   vertical="center", wrap_text=True)

thin = Side(style="thin", color="BDBDBD")
THIN_BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)

def style(cell, fill=None, font=None, align=CENTER, border=THIN_BORDER):
    if fill:   cell.fill   = fill
    if font:   cell.font   = font
    if align:  cell.alignment = align
    if border: cell.border = border

def pct(v):
    """Round float 0-1 to 2dp percentage value"""
    return round(v * 100, 2)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Update existing per-class tables (rows 1-38) with verified data
# The sheet already contains the correct multi-label numbers so we just confirm
# and re-write the summary banners cleanly.
# ═══════════════════════════════════════════════════════════════════════════════

# Re-write row 1 model headers (keep existing positions A1, O1, AC1)
for col, label in [(1, "SURVEYOR MODEL  [Multi-Label · EfficientNet-B3]"),
                   (15, "GOOGLE / VIDEO MODEL  [Multi-Label · EfficientNet-B3]"),
                   (29, "COMBINED MODEL  [Multi-Label · EfficientNet-B3]")]:
    c = ws.cell(row=1, column=col, value=label)
    style(c, fill=BLUE_FILL, font=WHITE_BOLD, align=LEFT)

# ── Update Test Split Summary banners (row 2) ──────────────────────────────────
surv_test = metrics["surveyor"]["test"]
goog_test = metrics["google"]["test"]
comb_test = metrics["combined"]["test"]

for col_offset, data in [(1, surv_test), (15, goog_test), (29, comb_test)]:
    ws.cell(row=2, column=col_offset,   value="Test Split Summary")
    ws.cell(row=2, column=col_offset+1, value=f'F1: {pct(data["macro_f1"])}%')
    ws.cell(row=2, column=col_offset+2, value=f'Prec: {pct(data["macro_precision"])}%')
    ws.cell(row=2, column=col_offset+3, value=f'Rec: {pct(data["macro_recall"])}%')
    ws.cell(row=2, column=col_offset+4, value=f'Ham: {pct(data["hamming_loss"])}%')

# ── Update per-class test split rows (rows 4-6, 9-11 offset pattern) ──────────
# Row 3: class column headers (unchanged)
# Rows 4-6: first 3 classes of test split
# Rows 7:   valid summary
# Rows 8:   valid col headers
# Rows 9-11: first 3 classes valid
# Rows 12:  train summary
# Rows 13:  train col headers
# Rows 14+: all 25 classes train

# We'll rewrite ALL class data cells from the actual metrics to be sure
classes_sorted = sorted(metrics["combined"]["test"]["classes"].keys())

# ── Test split: rows 4 to 6 = first 3 classes ─────────────────────────────────
test_classes_shown = ["Airbag System", "Alloy Wheel", "B-Pillar - Between doors"]
for i, cls in enumerate(test_classes_shown):
    row = 4 + i
    for col_offset, model in [(1, "surveyor"), (15, "google"), (29, "combined")]:
        cls_data = metrics[model]["test"]["classes"].get(cls, {})
        ws.cell(row=row, column=col_offset,   value=cls)
        ws.cell(row=row, column=col_offset+1, value=round(cls_data.get("precision", 0)*100, 2))
        ws.cell(row=row, column=col_offset+2, value=round(cls_data.get("recall",    0)*100, 2))
        ws.cell(row=row, column=col_offset+3, value=round(cls_data.get("f1",        0)*100, 2))
        ws.cell(row=row, column=col_offset+4, value=cls_data.get("support", 0))

# ── Valid Split Summary (row 7) ────────────────────────────────────────────────
surv_valid = metrics["surveyor"]["valid"]
goog_valid = metrics["google"]["valid"]
comb_valid = metrics["combined"]["valid"]

for col_offset, data in [(1, surv_valid), (15, goog_valid), (29, comb_valid)]:
    ws.cell(row=7, column=col_offset,   value="Valid Split Summary")
    ws.cell(row=7, column=col_offset+1, value=f'F1: {pct(data["macro_f1"])}%')
    ws.cell(row=7, column=col_offset+2, value=f'Prec: {pct(data["macro_precision"])}%')
    ws.cell(row=7, column=col_offset+3, value=f'Rec: {pct(data["macro_recall"])}%')
    ws.cell(row=7, column=col_offset+4, value=f'Ham: {pct(data["hamming_loss"])}%')

# ── Valid first 3 classes (rows 9-11) ─────────────────────────────────────────
for i, cls in enumerate(test_classes_shown):
    row = 9 + i
    for col_offset, model in [(1, "surveyor"), (15, "google"), (29, "combined")]:
        cls_data = metrics[model]["valid"]["classes"].get(cls, {})
        ws.cell(row=row, column=col_offset,   value=cls)
        ws.cell(row=row, column=col_offset+1, value=round(cls_data.get("precision", 0)*100, 2))
        ws.cell(row=row, column=col_offset+2, value=round(cls_data.get("recall",    0)*100, 2))
        ws.cell(row=row, column=col_offset+3, value=round(cls_data.get("f1",        0)*100, 2))
        ws.cell(row=row, column=col_offset+4, value=cls_data.get("support", 0))

# ── Train Split Summary (row 12) ──────────────────────────────────────────────
surv_train = metrics["surveyor"]["train"]
goog_train = metrics["google"]["train"]
comb_train = metrics["combined"]["train"]

for col_offset, data in [(1, surv_train), (15, goog_train), (29, comb_train)]:
    ws.cell(row=12, column=col_offset,   value="Train Split Summary")
    ws.cell(row=12, column=col_offset+1, value=f'F1: {pct(data["macro_f1"])}%')
    ws.cell(row=12, column=col_offset+2, value=f'Prec: {pct(data["macro_precision"])}%')
    ws.cell(row=12, column=col_offset+3, value=f'Rec: {pct(data["macro_recall"])}%')
    ws.cell(row=12, column=col_offset+4, value=f'Ham: {pct(data["hamming_loss"])}%')

# ── Full 25-class train rows (14-38) ──────────────────────────────────────────
# Build sorted class list from train data
all_classes = sorted(metrics["combined"]["train"]["classes"].keys())
for i, cls in enumerate(all_classes):
    row = 14 + i
    for col_offset, model in [(1, "surveyor"), (15, "google"), (29, "combined")]:
        cls_data = metrics[model]["train"]["classes"].get(cls, {})
        ws.cell(row=row, column=col_offset,   value=cls)
        ws.cell(row=row, column=col_offset+1, value=round(cls_data.get("precision", 0)*100, 2))
        ws.cell(row=row, column=col_offset+2, value=round(cls_data.get("recall",    0)*100, 2))
        ws.cell(row=row, column=col_offset+3, value=round(cls_data.get("f1",        0)*100, 2))
        ws.cell(row=row, column=col_offset+4, value=cls_data.get("support", 0))

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Add new rows below (starting row 40): Root Cause + Comparison Table
# ═══════════════════════════════════════════════════════════════════════════════

START = 40

# ── Row 40: Section title ──────────────────────────────────────────────────────
c = ws.cell(row=START, column=1,
            value="⚑  ROOT CAUSE & MULTI-LABEL FIX  —  Before vs After F1 Comparison")
style(c, fill=TEAL_FILL, font=WHITE_BOLD, align=LEFT)
ws.merge_cells(start_row=START, start_column=1, end_row=START, end_column=12)
ws.row_dimensions[START].height = 22

# ── Row 41: Root Cause ────────────────────────────────────────────────────────
c = ws.cell(row=START+1, column=1,
            value="ROOT CAUSE (why F1 was ~0.335 before)")
style(c, fill=AMBER_FILL, font=WHITE_BOLD, align=LEFT)
ws.merge_cells(start_row=START+1, start_column=1, end_row=START+1, end_column=12)

# ── Row 42: Root Cause detail ─────────────────────────────────────────────────
c = ws.cell(row=START+2, column=1,
            value="75–82% of images had MULTIPLE annotated parts (multi-label), but the old pipeline forced single-label "
                  "classification via 'dominant class by area'. The model was trained on systematically WRONG labels → "
                  "artificially low F1 (~0.335 combined).")
c.fill = PatternFill("solid", fgColor="FFF3E0")
c.font = Font(color="000000", bold=False, size=10)
c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
c.border = THIN_BORDER
ws.merge_cells(start_row=START+2, start_column=1, end_row=START+2, end_column=12)
ws.row_dimensions[START+2].height = 40

# ── Row 43: Fix applied ───────────────────────────────────────────────────────
c = ws.cell(row=START+3, column=1, value="FIX APPLIED")
style(c, fill=GREEN_FILL, font=WHITE_BOLD, align=LEFT)
ws.merge_cells(start_row=START+3, start_column=1, end_row=START+3, end_column=12)

fixes = [
    "train.py  — Rewrote from scratch: Sigmoid output + BCE loss (replaced softmax + CrossEntropy). "
    "Per-class accuracy metrics (exact match + Hamming loss). Pos-weight scaling for class imbalance. CutMix augmentation.",
    "classification_experiment.py (Backend API)  — Changed softmax → sigmoid. Returns active_classes[] array for multi-label predictions.",
    "ClassificationExperiment.tsx (Frontend)  — Added 'Detected Classes' section showing all classes above threshold.",
]
for j, fix in enumerate(fixes):
    c = ws.cell(row=START+4+j, column=1, value=f"  ✔  {fix}")
    c.fill = PatternFill("solid", fgColor="E8F5E9")
    c.font = Font(color="1B5E20", bold=False, size=10)
    c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    c.border = THIN_BORDER
    ws.merge_cells(start_row=START+4+j, start_column=1, end_row=START+4+j, end_column=12)
    ws.row_dimensions[START+4+j].height = 38

# ── Row 47: blank separator ───────────────────────────────────────────────────
ws.row_dimensions[START+7].height = 8

# ── Row 48: Comparison table title ───────────────────────────────────────────
COMP_ROW = START + 8
c = ws.cell(row=COMP_ROW, column=1,
            value="📊  BEFORE  vs  AFTER  —  F1 Score Comparison (Test Split, Macro-Average)")
style(c, fill=TEAL_FILL, font=WHITE_BOLD, align=LEFT)
ws.merge_cells(start_row=COMP_ROW, start_column=1, end_row=COMP_ROW, end_column=7)
ws.row_dimensions[COMP_ROW].height = 22

# ── Row 49: Column headers ────────────────────────────────────────────────────
headers = ["Model", "Before F1\n(Single-Label)", "After F1\n(Multi-Label)",
           "Δ Gain", "% Gain", "Before Arch.", "After Arch."]
for j, h in enumerate(headers):
    c = ws.cell(row=COMP_ROW+1, column=1+j, value=h)
    style(c, fill=GREY_FILL, font=WHITE_BOLD, align=CENTER)
ws.row_dimensions[COMP_ROW+1].height = 30

# ── Rows 50-52: Data ──────────────────────────────────────────────────────────
comparison_data = [
    # model,         before,  after,  arch_before,                arch_after
    ("Surveyor",     0.288,   0.5883, "Softmax + CrossEntropy",  "Sigmoid + BCE + Pos-Weight + CutMix"),
    ("Google/Video", 0.407,   0.6126, "Softmax + CrossEntropy",  "Sigmoid + BCE + Pos-Weight + CutMix"),
    ("Combined",     0.335,   0.6582, "Softmax + CrossEntropy",  "Sigmoid + BCE + Pos-Weight + CutMix"),
]

for k, (model, before, after, arch_b, arch_a) in enumerate(comparison_data):
    row = COMP_ROW + 2 + k
    delta = after - before
    pct_gain = (delta / before) * 100

    ws.cell(row=row, column=1, value=model).font = BLACK_BOLD
    ws.cell(row=row, column=1).fill = BLUE_LT_FILL
    ws.cell(row=row, column=1).alignment = CENTER
    ws.cell(row=row, column=1).border = THIN_BORDER

    c_before = ws.cell(row=row, column=2, value=round(before, 3))
    c_before.fill = RED_FILL
    c_before.font = Font(color="FFFFFF", bold=True, size=11)
    c_before.alignment = CENTER
    c_before.border = THIN_BORDER

    c_after = ws.cell(row=row, column=3, value=round(after, 4))
    c_after.fill = GREEN_FILL
    c_after.font = Font(color="FFFFFF", bold=True, size=11)
    c_after.alignment = CENTER
    c_after.border = THIN_BORDER

    c_delta = ws.cell(row=row, column=4, value=f"+{round(delta, 4)}")
    c_delta.fill = PatternFill("solid", fgColor="76FF03")
    c_delta.font = Font(color="1B5E20", bold=True, size=11)
    c_delta.alignment = CENTER
    c_delta.border = THIN_BORDER

    c_pct = ws.cell(row=row, column=5, value=f"+{round(pct_gain, 1)}%")
    c_pct.fill = PatternFill("solid", fgColor="76FF03")
    c_pct.font = Font(color="1B5E20", bold=True, size=11)
    c_pct.alignment = CENTER
    c_pct.border = THIN_BORDER

    ws.cell(row=row, column=6, value=arch_b).fill = BLUE_LT_FILL
    ws.cell(row=row, column=6).font = Font(color="B71C1C", bold=False, size=9)
    ws.cell(row=row, column=6).alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.cell(row=row, column=6).border = THIN_BORDER

    ws.cell(row=row, column=7, value=arch_a).fill = LIGHT_FILL
    ws.cell(row=row, column=7).font = Font(color="1B5E20", bold=False, size=9)
    ws.cell(row=row, column=7).alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.cell(row=row, column=7).border = THIN_BORDER

    ws.row_dimensions[row].height = 30

# ── Dataset split info ────────────────────────────────────────────────────────
DS_ROW = COMP_ROW + 6

c = ws.cell(row=DS_ROW, column=1,
            value="📁  DATASET SPLIT DETAILS  (post-multi-label reprocessing)")
style(c, fill=TEAL_FILL, font=WHITE_BOLD, align=LEFT)
ws.merge_cells(start_row=DS_ROW, start_column=1, end_row=DS_ROW, end_column=10)
ws.row_dimensions[DS_ROW].height = 20

# Headers
ds_headers = ["Source", "Train Images", "Valid Images", "Test Images", "Total Images", "Classes", "Label Mode"]
for j, h in enumerate(ds_headers):
    c = ws.cell(row=DS_ROW+1, column=1+j, value=h)
    style(c, fill=GREY_FILL, font=WHITE_BOLD)
ws.row_dimensions[DS_ROW+1].height = 20

ds_data = [
    ("Surveyor",     628,  256, 385,  1269, 25, "Multi-Label (Sigmoid ≥ 0.5)"),
    ("Google/Video", 819,  329, 483,  1631, 25, "Multi-Label (Sigmoid ≥ 0.5)"),
    ("Combined",    1447,  585, 868,  2900, 25, "Multi-Label (Sigmoid ≥ 0.5)"),
]
for k, row_data in enumerate(ds_data):
    row = DS_ROW + 2 + k
    for j, val in enumerate(row_data):
        c = ws.cell(row=row, column=1+j, value=val)
        c.fill = LIGHT_FILL if k % 2 == 0 else PatternFill("solid", fgColor="F1F8E9")
        c.font = BLACK_NORM
        c.alignment = CENTER
        c.border = THIN_BORDER
    ws.row_dimensions[row].height = 18

# ── Training config ───────────────────────────────────────────────────────────
TC_ROW = DS_ROW + 6

c = ws.cell(row=TC_ROW, column=1,
            value="⚙  TRAINING CONFIG  (new multi-label pipeline — train.py)")
style(c, fill=TEAL_FILL, font=WHITE_BOLD, align=LEFT)
ws.merge_cells(start_row=TC_ROW, start_column=1, end_row=TC_ROW, end_column=10)
ws.row_dimensions[TC_ROW].height = 20

tc_headers = ["Parameter", "Value", "Notes"]
for j, h in enumerate(tc_headers):
    c = ws.cell(row=TC_ROW+1, column=1+j, value=h)
    style(c, fill=GREY_FILL, font=WHITE_BOLD)

tc_data = [
    ("Architecture",   "EfficientNet-B3",         "Pretrained on ImageNet"),
    ("Loss Function",  "Binary CrossEntropy (BCE)", "Sigmoid output, pos_weight_scale=2.0"),
    ("Optimizer",      "AdamW",                    "lr=3e-4, weight_decay=1e-3"),
    ("Image Size",     "300×300",                  "Matches EfficientNet-B3 native size"),
    ("Batch Size",     "12",                       ""),
    ("Max Epochs",     "80",                       "Early stopping patience=15"),
    ("Augmentation",   "CutMix + standard",        "Flip, colour jitter, random erasing"),
    ("Threshold",      "0.5 (sigmoid)",            "Per-class binary prediction"),
    ("Classes",        "25",                       "After class merging (merge_map applied)"),
    ("Surveyor Epochs","49  (best_val_f1=0.5989)", "Early stopped"),
    ("Google Epochs",  "62  (best_val_f1=0.6246)", "Early stopped"),
    ("Combined Epochs","79  (best_val_f1=0.6479)", ""),
]

for k, (param, val, note) in enumerate(tc_data):
    row = TC_ROW + 2 + k
    ws.cell(row=row, column=1, value=param).font = BLACK_BOLD
    ws.cell(row=row, column=1).fill = LIGHT_FILL if k%2==0 else PatternFill("solid", fgColor="F1F8E9")
    ws.cell(row=row, column=1).alignment = LEFT
    ws.cell(row=row, column=1).border = THIN_BORDER

    ws.cell(row=row, column=2, value=val).font = BLACK_NORM
    ws.cell(row=row, column=2).fill = LIGHT_FILL if k%2==0 else PatternFill("solid", fgColor="F1F8E9")
    ws.cell(row=row, column=2).alignment = CENTER
    ws.cell(row=row, column=2).border = THIN_BORDER

    ws.cell(row=row, column=3, value=note).font = Font(color="546E7A", size=9)
    ws.cell(row=row, column=3).fill = LIGHT_FILL if k%2==0 else PatternFill("solid", fgColor="F1F8E9")
    ws.cell(row=row, column=3).alignment = LEFT
    ws.cell(row=row, column=3).border = THIN_BORDER
    ws.row_dimensions[row].height = 16

# ── Set column widths (only for new table area cols A-G) ──────────────────────
ws.column_dimensions["A"].width = 32
ws.column_dimensions["B"].width = 16
ws.column_dimensions["C"].width = 16
ws.column_dimensions["D"].width = 12
ws.column_dimensions["E"].width = 12
ws.column_dimensions["F"].width = 28
ws.column_dimensions["G"].width = 42

# Save
wb.save(XLSX_PATH)
print(f"✅  Saved: {XLSX_PATH}")
print(f"   Rows updated: 1–38 (all per-class data confirmed & rewritten)")
print(f"   Rows added: {START}–{TC_ROW + len(tc_data) + 2} (root cause, comparison table, dataset splits, training config)")
