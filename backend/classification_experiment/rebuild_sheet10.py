"""
Rebuild 'CNN classification stats' (Sheet 10) matching Sheet11 layout and styling,
converting all metric decimals (accuracy, precision, recall, f1, dataset percentages)
to percentage format (e.g. 58.8% instead of 0.588).
"""

import json
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from pathlib import Path

BASE       = Path("/home/kartikay/Desktop/car detection")
XLSX_PATH  = BASE / "AI_Insurance_Weekly_Schedule.xlsx"
METRICS    = BASE / "backend/classification_experiment/evaluation/multilabel_metrics.json"
T_SURV     = BASE / "backend/classification_experiment/training_logs/training_surveyor.json"
T_GOOG     = BASE / "backend/classification_experiment/training_logs/training_google.json"
T_COMB     = BASE / "backend/classification_experiment/training_logs/training_combined.json"

# ── Load data ──────────────────────────────────────────────────────────────────
with open(METRICS) as f: metrics = json.load(f)
with open(T_SURV)  as f: surv = json.load(f)
with open(T_GOOG)  as f: goog = json.load(f)
with open(T_COMB)  as f: comb = json.load(f)

wb = openpyxl.load_workbook(XLSX_PATH)
ws = wb["CNN classification stats"]

# ── Wipe existing content cleanly ──────────────────────────────────────────────
sheet_idx = wb.sheetnames.index("CNN classification stats")
wb.remove(wb["CNN classification stats"])
ws = wb.create_sheet("CNN classification stats", sheet_idx)

# ── Colour / style constants ────────────────────────────────────────────────────
SURV_HDR  = "3E48CB";  SURV_LBL  = "F3E8FF"
GOOG_HDR  = "3085DF";  GOOG_LBL  = "DBEAFE"
COMB_HDR  = "16B26D";  COMB_LBL  = "D1FAE5"
ALT_ROW   = "FAFAFA"
DARK_HDR  = "1F2937";  GRAY_LBL  = "F3F4F6"

def mk_fill(hex6):
    return PatternFill("solid", fgColor=hex6)

def mk_font(color="000000", bold=False, size=9):
    return Font(color=color, bold=bold, size=size)

def mk_align(h="center", v="center", wrap=False):
    return Alignment(horizontal=h, vertical=v, wrap_text=wrap)

thin = Side(style="thin", color="D1D5DB")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)

def write(ws, row, col, value, fill=None, font=None, align=None, border=BORDER, num_format=None):
    c = ws.cell(row=row, column=col, value=value)
    if fill:       c.fill  = fill
    if font:       c.font  = font
    if align:      c.alignment = align
    if border:     c.border = border
    if num_format: c.number_format = num_format
    return c

def merge(ws, r1, c1, r2, c2):
    ws.merge_cells(start_row=r1, start_column=c1, end_row=r2, end_column=c2)

MODELS = [
    ("surveyor",  1,  SURV_HDR, SURV_LBL),
    ("google",    7,  GOOG_HDR, GOOG_LBL),
    ("combined",  13, COMB_HDR, COMB_LBL),
]
MODEL_LABELS = {
    "surveyor": "Surveyor Model",
    "google":   "Google/Video Model",
    "combined": "Combined Model",
}

# ── Column widths (matches Sheet11) ───────────────────────────────────────────
for col, w in [("A",28),("B",12),("C",12),("D",12),("E",12),
               ("F",4),
               ("G",28),("H",12),("I",12),("J",12),("K",12),
               ("L",4),
               ("M",28),("N",12),("O",12),("P",12),("Q",12)]:
    ws.column_dimensions[col].width = w

# ═══════════════════════════════════════════════════════════════════════════════
# ROW 1 — Main title
# ═══════════════════════════════════════════════════════════════════════════════
write(ws, 1, 1,
      "CNN-based Vehicle Part Classification Experiment Results (EfficientNet-B3) — Multi-Label Retrain",
      font=mk_font("1F2937", bold=True, size=16),
      align=mk_align("left", wrap=True),
      border=None, fill=None)
merge(ws, 1, 1, 1, 17)
ws.row_dimensions[1].height = 39.75

# ROW 2 — Subtitle
write(ws, 2, 1,
      "Comparative performance metrics of models trained on Surveyor, Google/Video, and Combined datasets across 25 merged classes (Multi-Label Sigmoid Pipeline)",
      font=mk_font("4B5563", bold=False, size=11),
      align=mk_align("left", wrap=True),
      border=None, fill=None)
merge(ws, 2, 1, 2, 17)
ws.row_dimensions[2].height = 19.5

# ROW 3 — empty spacer
ws.row_dimensions[3].height = 8

# ═══════════════════════════════════════════════════════════════════════════════
# ROW 4 — Config section headers
# ═══════════════════════════════════════════════════════════════════════════════
for key, col, hdr_clr, lbl_clr in MODELS:
    lbl = MODEL_LABELS[key]
    write(ws, 4, col,
          f"{lbl} — Configurations",
          fill=mk_fill(hdr_clr),
          font=mk_font("FFFFFF", bold=True, size=10),
          align=mk_align("center"))
    merge(ws, 4, col, 4, col+4)
ws.row_dimensions[4].height = 24

def build_cfg(data_dict):
    return [
        ("Architecture",        "EfficientNet-B3", None),
        ("Loss Function",       "Binary CrossEntropy (BCE)", None),
        ("Label Mode",          "Multi-Label (Sigmoid)", None),
        ("Number of Classes",   25, None),
        ("Image Input Size",    "300x300", None),
        ("Batch Size",          12, None),
        ("Optimizer",           "AdamW", None),
        ("Learning Rate",       0.0003, "0.0000"),
        ("Weight Decay",        0.001, "0.000"),
        ("Pos-Weight Scale",    2.0, "0.0"),
        ("Early Stop Patience", 15, None),
        ("Total Epochs Run",    data_dict["epochs_run"], None),
        ("Best Val F1",         data_dict["best_f1"], "0.0%"),
        ("Training Time (min)", data_dict["total_time_min"], "0.0"),
    ]

configs = [
    ("surveyor",  1,  SURV_LBL, build_cfg(surv)),
    ("google",    7,  GOOG_LBL, build_cfg(goog)),
    ("combined",  13, COMB_LBL, build_cfg(comb)),
]

for _, col, lbl_clr, cfg in configs:
    for i, (label, value, fmt) in enumerate(cfg):
        row = 5 + i
        write(ws, row, col, label,
              fill=mk_fill(lbl_clr),
              font=mk_font("000000", bold=True, size=9),
              align=mk_align("left"))
        merge(ws, row, col, row, col+2)
        write(ws, row, col+3, value,
              font=mk_font("000000", bold=False, size=9),
              align=mk_align("center"),
              num_format=fmt)
        merge(ws, row, col+3, row, col+4)
        ws.row_dimensions[row].height = 18

ws.row_dimensions[19].height = 8

# ═══════════════════════════════════════════════════════════════════════════════
# ROW 20 — Dataset Split Summary headers
# ═══════════════════════════════════════════════════════════════════════════════
for key, col, hdr_clr, lbl_clr in MODELS:
    lbl = MODEL_LABELS[key]
    write(ws, 20, col,
          f"{lbl} — Dataset Split Summary",
          fill=mk_fill(hdr_clr),
          font=mk_font("FFFFFF", bold=True, size=10),
          align=mk_align("center"))
    merge(ws, 20, col, 20, col+4)
ws.row_dimensions[20].height = 24

SPLIT_COLS = ["Split Name", "Images Count", "Percentage %", "Description"]
for key, col, hdr_clr, lbl_clr in MODELS:
    for j, hdr in enumerate(SPLIT_COLS):
        write(ws, 21, col+j, hdr,
              fill=mk_fill(lbl_clr),
              font=mk_font("000000", bold=True, size=9),
              align=mk_align("center"))
    merge(ws, 21, col+3, 21, col+4)
ws.row_dimensions[21].height = 19.5

splits_data = {
    "surveyor": [
        ("Train set",      628,  628/1269,  "Model training optimisation"),
        ("Validation set", 256,  256/1269,  "Hyperparameter validation"),
        ("Test set",       385,  385/1269,  "Unseen comparative evaluation"),
    ],
    "google": [
        ("Train set",      819,  819/1631,  "Model training optimisation"),
        ("Validation set", 329,  329/1631,  "Hyperparameter validation"),
        ("Test set",       483,  483/1631,  "Unseen comparative evaluation"),
    ],
    "combined": [
        ("Train set",      1447, 1447/2900, "Model training optimisation"),
        ("Validation set", 585,  585/2900,  "Hyperparameter validation"),
        ("Test set",       868,  868/2900,  "Unseen comparative evaluation"),
    ],
}

for key, col, hdr_clr, lbl_clr in MODELS:
    for i, (sname, cnt, pct, desc) in enumerate(splits_data[key]):
        row = 22 + i
        write(ws, row, col,   sname, font=mk_font("000000", bold=True, size=9), align=mk_align("left"))
        write(ws, row, col+1, cnt,   font=mk_font("000000", bold=False, size=9), align=mk_align("center"), num_format="#,##0")
        write(ws, row, col+2, pct,   font=mk_font("000000", bold=False, size=9), align=mk_align("center"), num_format="0.0%")
        write(ws, row, col+3, desc,  font=mk_font("000000", bold=False, size=9), align=mk_align("left"))
        merge(ws, row, col+3, row, col+4)
        ws.row_dimensions[row].height = 18

ws.row_dimensions[25].height = 8

# ═══════════════════════════════════════════════════════════════════════════════
# ROW 26 — Overall Metrics section headers
# ═══════════════════════════════════════════════════════════════════════════════
for key, col, hdr_clr, lbl_clr in MODELS:
    lbl = MODEL_LABELS[key]
    write(ws, 26, col,
          f"{lbl} — Overall Metrics",
          fill=mk_fill(hdr_clr),
          font=mk_font("FFFFFF", bold=True, size=10),
          align=mk_align("center"))
    merge(ws, 26, col, 26, col+4)
ws.row_dimensions[26].height = 24

METRIC_COLS = ["Data Split", "Accuracy", "Macro Recall", "Macro Precision", "Macro F1-Score"]
for key, col, hdr_clr, lbl_clr in MODELS:
    for j, hdr in enumerate(METRIC_COLS):
        write(ws, 27, col+j, hdr,
              fill=mk_fill(lbl_clr),
              font=mk_font("000000", bold=True, size=9),
              align=mk_align("center"))
ws.row_dimensions[27].height = 19.5

overall_splits = ["train", "valid", "test"]
split_labels   = ["Train", "Valid", "Test"]
for key, col, hdr_clr, lbl_clr in MODELS:
    for i, (split, slabel) in enumerate(zip(overall_splits, split_labels)):
        row  = 28 + i
        data = metrics[key][split]
        write(ws, row, col,   slabel,                  font=mk_font("000000", bold=True,  size=9), align=mk_align("left"))
        write(ws, row, col+1, data["accuracy"],        font=mk_font("000000", bold=False, size=9), align=mk_align("center"), num_format="0.0%")
        write(ws, row, col+2, data["macro_recall"],    font=mk_font("000000", bold=False, size=9), align=mk_align("center"), num_format="0.0%")
        write(ws, row, col+3, data["macro_precision"], font=mk_font("000000", bold=False, size=9), align=mk_align("center"), num_format="0.0%")
        write(ws, row, col+4, data["macro_f1"],        font=mk_font("000000", bold=False, size=9), align=mk_align("center"), num_format="0.0%")
        ws.row_dimensions[row].height = 18

ws.row_dimensions[31].height = 8

# ═══════════════════════════════════════════════════════════════════════════════
# ROW 32 — BEFORE vs AFTER & ROOT CAUSE SUMMARY (Percentage Formatted)
# ═══════════════════════════════════════════════════════════════════════════════
write(ws, 32, 1,
      "Multi-Label Classification Retrain & Improvement Analysis (Single-Label vs Multi-Label)",
      fill=mk_fill(DARK_HDR),
      font=mk_font("FFFFFF", bold=True, size=10),
      align=mk_align("center"))
merge(ws, 32, 1, 32, 17)
ws.row_dimensions[32].height = 24

write(ws, 33, 1, "Model", fill=mk_fill(GRAY_LBL), font=mk_font("000000", bold=True, size=9), align=mk_align("center"))
write(ws, 33, 2, "Before F1", fill=mk_fill(GRAY_LBL), font=mk_font("000000", bold=True, size=9), align=mk_align("center"))
write(ws, 33, 3, "After F1", fill=mk_fill(GRAY_LBL), font=mk_font("000000", bold=True, size=9), align=mk_align("center"))
write(ws, 33, 4, "Abs. Gain", fill=mk_fill(GRAY_LBL), font=mk_font("000000", bold=True, size=9), align=mk_align("center"))
write(ws, 33, 5, "% Gain", fill=mk_fill(GRAY_LBL), font=mk_font("000000", bold=True, size=9), align=mk_align("center"))
write(ws, 33, 7, "Pipeline Fix & Solution Highlights", fill=mk_fill(GRAY_LBL), font=mk_font("000000", bold=True, size=9), align=mk_align("center"))
merge(ws, 33, 7, 33, 17)
ws.row_dimensions[33].height = 19.5

comp_rows = [
    ("Surveyor", 0.288, 0.5883, 0.3003, "+104%", "train.py: Rewrote from scratch (Sigmoid + BCE Loss + CutMix)"),
    ("Google",   0.407, 0.6126, 0.2056, "+51%",  "classification_experiment.py: Backend API (Softmax → Sigmoid)"),
    ("Combined", 0.335, 0.6582, 0.3232, "+96%",  "ClassificationExperiment.tsx: Frontend multi-label display"),
]

for i, (mname, b_f1, a_f1, gain_abs, gain_pct, fix_note) in enumerate(comp_rows):
    r = 34 + i
    write(ws, r, 1, mname, font=mk_font("000000", bold=True, size=9), align=mk_align("left"))
    write(ws, r, 2, b_f1, font=mk_font("B71C1C", bold=False, size=9), align=mk_align("center"), num_format="0.0%")
    write(ws, r, 3, a_f1, font=mk_font("1B5E20", bold=True, size=9), align=mk_align("center"), num_format="0.0%")
    write(ws, r, 4, gain_abs, font=mk_font("1B5E20", bold=True, size=9), align=mk_align("center"), num_format="+0.0%")
    write(ws, r, 5, gain_pct, font=mk_font("1B5E20", bold=True, size=9), align=mk_align("center"))
    write(ws, r, 7, fix_note, font=mk_font("000000", bold=False, size=9), align=mk_align("left"))
    merge(ws, r, 7, r, 17)
    ws.row_dimensions[r].height = 18

write(ws, 37, 1, "Root Cause (why F1 was ~33.5%): 75-82% of images had multiple annotated parts (multi-label), but old pipeline forced single-label 'dominant class by area' causing wrong training labels.",
      fill=mk_fill("FFF3E0"), font=mk_font("B71C1C", bold=True, size=9), align=mk_align("left", wrap=True))
merge(ws, 37, 1, 37, 17)
ws.row_dimensions[37].height = 22

ws.row_dimensions[38].height = 8

# ═══════════════════════════════════════════════════════════════════════════════
# ROW 39 — Per-class Train Split detailed section headers
# ═══════════════════════════════════════════════════════════════════════════════
for key, col, hdr_clr, lbl_clr in MODELS:
    lbl = MODEL_LABELS[key]
    write(ws, 39, col,
          f"{lbl} — Train Split Detailed Performance",
          fill=mk_fill(hdr_clr),
          font=mk_font("FFFFFF", bold=True, size=10),
          align=mk_align("center"))
    merge(ws, 39, col, 39, col+4)
ws.row_dimensions[39].height = 24

CLASS_COLS = ["Class Name", "Precision", "Recall", "F1-Score", "Support"]
for key, col, hdr_clr, lbl_clr in MODELS:
    for j, hdr in enumerate(CLASS_COLS):
        write(ws, 40, col+j, hdr,
              fill=mk_fill(lbl_clr),
              font=mk_font("000000", bold=True, size=9),
              align=mk_align("center"))
ws.row_dimensions[40].height = 19.5

all_classes = sorted(metrics["combined"]["train"]["classes"].keys())
for i, cls in enumerate(all_classes):
    row      = 41 + i
    alt_fill = mk_fill(ALT_ROW) if i % 2 == 1 else None
    for key, col, hdr_clr, lbl_clr in MODELS:
        cd = metrics[key]["train"]["classes"].get(cls, {})
        write(ws, row, col,   cls,                      fill=alt_fill, font=mk_font(size=9), align=mk_align("left"))
        write(ws, row, col+1, cd.get("precision", 0),  fill=alt_fill, font=mk_font(size=9), align=mk_align("center"), num_format="0.0%")
        write(ws, row, col+2, cd.get("recall", 0),     fill=alt_fill, font=mk_font(size=9), align=mk_align("center"), num_format="0.0%")
        write(ws, row, col+3, cd.get("f1", 0),         fill=alt_fill, font=mk_font(size=9), align=mk_align("center"), num_format="0.0%")
        write(ws, row, col+4, cd.get("support", 0),    fill=alt_fill, font=mk_font(size=9), align=mk_align("center"), num_format="#,##0")
    ws.row_dimensions[row].height = 16.5

SP1 = 41 + len(all_classes)
ws.row_dimensions[SP1].height = 8

# ── Valid split section ───────────────────────────────────────────────────────
for key, col, hdr_clr, lbl_clr in MODELS:
    lbl = MODEL_LABELS[key]
    write(ws, SP1+1, col,
          f"{lbl} — Valid Split Detailed Performance",
          fill=mk_fill(hdr_clr),
          font=mk_font("FFFFFF", bold=True, size=10),
          align=mk_align("center"))
    merge(ws, SP1+1, col, SP1+1, col+4)
ws.row_dimensions[SP1+1].height = 24

for key, col, hdr_clr, lbl_clr in MODELS:
    for j, hdr in enumerate(CLASS_COLS):
        write(ws, SP1+2, col+j, hdr,
              fill=mk_fill(lbl_clr),
              font=mk_font("000000", bold=True, size=9),
              align=mk_align("center"))
ws.row_dimensions[SP1+2].height = 19.5

for i, cls in enumerate(all_classes):
    row      = SP1 + 3 + i
    alt_fill = mk_fill(ALT_ROW) if i % 2 == 1 else None
    for key, col, hdr_clr, lbl_clr in MODELS:
        cd = metrics[key]["valid"]["classes"].get(cls, {})
        write(ws, row, col,   cls,                      fill=alt_fill, font=mk_font(size=9), align=mk_align("left"))
        write(ws, row, col+1, cd.get("precision",0),   fill=alt_fill, font=mk_font(size=9), align=mk_align("center"), num_format="0.0%")
        write(ws, row, col+2, cd.get("recall",0),      fill=alt_fill, font=mk_font(size=9), align=mk_align("center"), num_format="0.0%")
        write(ws, row, col+3, cd.get("f1",0),          fill=alt_fill, font=mk_font(size=9), align=mk_align("center"), num_format="0.0%")
        write(ws, row, col+4, cd.get("support",0),     fill=alt_fill, font=mk_font(size=9), align=mk_align("center"), num_format="#,##0")
    ws.row_dimensions[row].height = 16.5

SP2 = SP1 + 3 + len(all_classes)
ws.row_dimensions[SP2].height = 8

# ── Test split section ────────────────────────────────────────────────────────
for key, col, hdr_clr, lbl_clr in MODELS:
    lbl = MODEL_LABELS[key]
    write(ws, SP2+1, col,
          f"{lbl} — Test Split Detailed Performance",
          fill=mk_fill(hdr_clr),
          font=mk_font("FFFFFF", bold=True, size=10),
          align=mk_align("center"))
    merge(ws, SP2+1, col, SP2+1, col+4)
ws.row_dimensions[SP2+1].height = 24

for key, col, hdr_clr, lbl_clr in MODELS:
    for j, hdr in enumerate(CLASS_COLS):
        write(ws, SP2+2, col+j, hdr,
              fill=mk_fill(lbl_clr),
              font=mk_font("000000", bold=True, size=9),
              align=mk_align("center"))
ws.row_dimensions[SP2+2].height = 19.5

for i, cls in enumerate(all_classes):
    row      = SP2 + 3 + i
    alt_fill = mk_fill(ALT_ROW) if i % 2 == 1 else None
    for key, col, hdr_clr, lbl_clr in MODELS:
        cd = metrics[key]["test"]["classes"].get(cls, {})
        write(ws, row, col,   cls,                      fill=alt_fill, font=mk_font(size=9), align=mk_align("left"))
        write(ws, row, col+1, cd.get("precision",0),   fill=alt_fill, font=mk_font(size=9), align=mk_align("center"), num_format="0.0%")
        write(ws, row, col+2, cd.get("recall",0),      fill=alt_fill, font=mk_font(size=9), align=mk_align("center"), num_format="0.0%")
        write(ws, row, col+3, cd.get("f1",0),          fill=alt_fill, font=mk_font(size=9), align=mk_align("center"), num_format="0.0%")
        write(ws, row, col+4, cd.get("support",0),     fill=alt_fill, font=mk_font(size=9), align=mk_align("center"), num_format="#,##0")
    ws.row_dimensions[row].height = 16.5

wb.save(XLSX_PATH)
print("✅  Saved: AI_Insurance_Weekly_Schedule.xlsx (All metric cells updated to percentage format e.g. 52.0%)")
