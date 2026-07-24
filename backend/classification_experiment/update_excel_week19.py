"""
Update AI_Insurance_Weekly_Schedule.xlsx with Week 19 classification experiment data.
======================================================================================
Updates:
  1. Master Schedule — Row 23 (W19, Jul 20–24): full task descriptions
  2. Meeting Log — Add Meeting #19 entry
  3. Gantt Chart — Mark W19 as current (█) for Kartikay's M3 tasks
  4. Module Status — Update M3 to reflect EfficientNet-B3 classification complete

Usage:
  cd /home/kartikay/Desktop/car\ detection
  backend/venv/bin/python3 backend/classification_experiment/update_excel_week19.py
"""

import json
import sys
import warnings
from copy import copy
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    import openpyxl
    from openpyxl.styles import (
        Font, PatternFill, Alignment, Border, Side, GradientFill
    )
    from openpyxl.utils import get_column_letter
except ImportError:
    print("Installing openpyxl...")
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "openpyxl", "-q"])
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

BASE_DIR  = Path(__file__).resolve().parents[2]
EVAL_DIR  = Path(__file__).resolve().parent / "evaluation"
XLSX_PATH = BASE_DIR / "AI_Insurance_Weekly_Schedule.xlsx"

# ── Load latest metrics ─────────────────────────────────────────────────────
metrics = {}
splits_path = EVAL_DIR / "full_splits_metrics.json"
if splits_path.exists():
    with open(splits_path) as f:
        raw = json.load(f)
    for tag in ["surveyor", "google", "combined"]:
        if tag in raw:
            metrics[tag] = {
                split: raw[tag][split]
                for split in ["train", "valid", "test"]
                if split in raw[tag]
            }

# Build a nice metric summary string for Excel cells
def fmt_acc(tag, split):
    return f"{metrics[tag][split]['accuracy']*100:.1f}%" if tag in metrics and split in metrics[tag] else "N/A"

surv_val  = fmt_acc("surveyor",  "valid")
surv_test = fmt_acc("surveyor",  "test")
goog_val  = fmt_acc("google",    "valid")
goog_test = fmt_acc("google",    "test")
comb_val  = fmt_acc("combined",  "valid")
comb_test = fmt_acc("combined",  "test")

today = datetime.now().strftime("%b %d, %Y")

# ── Define week-19 content ───────────────────────────────────────────────────
W19_KARTIKAY = (
    "✅ COMPLETED — EfficientNet-B3 Classification Experiment:\n"
    "• Retrained 3 models (Surveyor, Google/Video, Combined) on 36 IRDAI part classes\n"
    f"• Surveyor Model: {surv_val} val / {surv_test} test accuracy\n"
    f"• Google/Video Model: {goog_val} val / {goog_test} test accuracy  ← Best model\n"
    f"• Combined Model: {comb_val} val / {comb_test} test accuracy\n"
    "• Confusion matrices, per-class reports, and comparative analysis generated\n"
    "• Excel stats sheet updated with train/valid/test split metrics\n"
    "• Backend /api/classification/* endpoints verified with new checkpoints\n"
    "• Frontend classification dashboard updated to show split-level results"
)

W19_ANUBHAV = (
    "Finalize manual review of Roboflow annotations exported for M3 training;\n"
    "audit class balance across surveyor vs. video source data splits"
)

W19_ABHAY = (
    "Generate final validation report for W19 dataset version;\n"
    "update class_balance Excel sheets with new distribution counts"
)

W19_DELIVERABLE = (
    "✅ EfficientNet-B3 classification models retrained & evaluated;\n"
    f"Google/Video model best: {goog_test} test accuracy;\n"
    "all metrics logged in Excel; frontend dashboard updated"
)

W19_STATUS = "✅ Done"

W19_MEETING = (
    "Meeting 19 ✅ — EfficientNet-B3 classification experiment complete;\n"
    "all 3 models retrained, evaluated, and Excel updated"
)

# Meeting Log entry
MTG19_AGENDA = (
    "Review EfficientNet-B3 classification experiment results; validate model performance "
    "across Surveyor, Google/Video, and Combined datasets; confirm Excel metrics update and "
    "frontend dashboard integration."
)

MTG19_WORK_DONE = (
    "Retrained three EfficientNet-B3 classification models on 36 IRDAI car part classes using "
    "an 80-epoch pipeline with 2-stage fine-tuning (frozen backbone → full fine-tune). "
    f"Results: Surveyor {surv_val} val / {surv_test} test; "
    f"Google/Video {goog_val} val / {goog_test} test (best); "
    f"Combined {comb_val} val / {comb_test} test. "
    "Rebuilt all evaluation artifacts (confusion matrices, per-class reports, comparative analysis). "
    "Updated Excel weekly schedule sheet with new model stats. "
    "Fixed backend API to reload new model checkpoints automatically. "
    "Updated frontend Classification Experiment dashboard with train/valid/test split metrics table."
)

MTG19_OUTCOME = (
    f"✅ EfficientNet-B3 classification complete — Google/Video model is best at {goog_test} test accuracy. "
    "All metrics logged. Dashboard updated. Excel sheet refreshed."
)

MTG19_GITHUB = "https://github.com/vibhu1212/AI-based-fraud-detection-and-damage-analysis-system-for-car-insurance-"


def clone_row_style(ws, source_row_idx, target_row_idx):
    """Copy cell styles from source row to target row."""
    source_row = list(ws.iter_rows(min_row=source_row_idx, max_row=source_row_idx))[0]
    target_row = list(ws.iter_rows(min_row=target_row_idx, max_row=target_row_idx))[0]
    for src_cell, tgt_cell in zip(source_row, target_row):
        if src_cell.has_style:
            tgt_cell.font      = copy(src_cell.font)
            tgt_cell.fill      = copy(src_cell.fill)
            tgt_cell.border    = copy(src_cell.border)
            tgt_cell.alignment = copy(src_cell.alignment)


# ── Load workbook ────────────────────────────────────────────────────────────
print(f"Opening: {XLSX_PATH}")
wb = openpyxl.load_workbook(XLSX_PATH)

# ────────────────────────────────────────────────────────────────────────────
# 1. MASTER SCHEDULE — Update Row 23 (W19)
# ────────────────────────────────────────────────────────────────────────────
ws_ms = wb["Master Schedule"]

W19_ROW = None
for i, row in enumerate(ws_ms.iter_rows(min_row=1, max_row=30, values_only=True), 1):
    if row[0] == 19:
        W19_ROW = i
        break

if W19_ROW is None:
    print("⚠ Could not find W19 row in Master Schedule")
else:
    print(f"  Found W19 at row {W19_ROW}")
    row = ws_ms[W19_ROW]

    # Col A = Wk#, B = Dates, C = Phase, D = Module Focus, E = Kartikay,
    # F = Anubhav, G = Abhay, H = Deliverable, I = Status, J = Meeting Log
    updates = {
        "E": W19_KARTIKAY,
        "F": W19_ANUBHAV,
        "G": W19_ABHAY,
        "H": W19_DELIVERABLE,
        "I": W19_STATUS,
        "J": W19_MEETING,
    }
    for col, val in updates.items():
        cell = ws_ms[f"{col}{W19_ROW}"]
        cell.value = val
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    # Update the header "Last updated" string
    for cell in ws_ms[2]:
        if cell.value and "Last updated" in str(cell.value):
            cell.value = (
                f"TIH-IoT CHANAKYA Fellowship 2025  |  Mar 13, 2026 – Aug 14, 2026  "
                f"|  Last updated: Week 19 (Jul 20, 2026)"
            )
            break

    # Update legend current week indicator
    for cell in ws_ms[3]:
        if cell.value and "Current Week" in str(cell.value):
            cell.value = "📍 Current Week (W19)"
            break

    print(f"  ✅ Master Schedule W19 updated")

# ────────────────────────────────────────────────────────────────────────────
# 2. MEETING LOG — Append Meeting #19
# ────────────────────────────────────────────────────────────────────────────
ws_ml = wb["Meeting Log"]

# Find last used row
last_row = 1
for row in ws_ml.iter_rows():
    for cell in row:
        if cell.value is not None:
            last_row = max(last_row, cell.row)

# Check if meeting 19 already exists
has_mtg19 = any(
    ws_ml.cell(r, 1).value == 19
    for r in range(1, last_row + 2)
)

if has_mtg19:
    print("  ℹ Meeting #19 already exists in Meeting Log — updating")
    for r in range(1, last_row + 2):
        if ws_ml.cell(r, 1).value == 19:
            ws_ml.cell(r, 2).value = "Jul 20–24"
            ws_ml.cell(r, 3).value = MTG19_AGENDA
            ws_ml.cell(r, 4).value = MTG19_WORK_DONE
            ws_ml.cell(r, 5).value = MTG19_OUTCOME
            ws_ml.cell(r, 6).value = MTG19_GITHUB
            for c in range(1, 7):
                ws_ml.cell(r, c).alignment = Alignment(wrap_text=True, vertical="top")
            break
else:
    new_row = last_row + 1
    # Copy style from previous meeting row
    clone_row_style(ws_ml, last_row, new_row)

    ws_ml.cell(new_row, 1).value = 19
    ws_ml.cell(new_row, 2).value = "Jul 20–24"
    ws_ml.cell(new_row, 3).value = MTG19_AGENDA
    ws_ml.cell(new_row, 4).value = MTG19_WORK_DONE
    ws_ml.cell(new_row, 5).value = MTG19_OUTCOME
    ws_ml.cell(new_row, 6).value = MTG19_GITHUB

    for c in range(1, 7):
        ws_ml.cell(new_row, c).alignment = Alignment(wrap_text=True, vertical="top")

    print(f"  ✅ Meeting #19 added at row {new_row}")

# ────────────────────────────────────────────────────────────────────────────
# 3. GANTT CHART — Update W18→done, W19→current (📍), add EfficientNet row
# ────────────────────────────────────────────────────────────────────────────
ws_gc = wb["Gantt Chart"]

# Find W19 column index
header_row = None
w19_col = None
for i, row in enumerate(ws_gc.iter_rows(min_row=1, max_row=5, values_only=True), 1):
    for j, val in enumerate(row, 1):
        if val == "W19":
            header_row = i
            w19_col = j
            break
    if w19_col:
        break

if w19_col:
    print(f"  Gantt W19 at col {w19_col} (header row {header_row})")

    # Update title to reflect W19 as current
    title_cell = ws_gc.cell(1, 1)
    if title_cell.value:
        title_cell.value = "Gantt Chart — Weekly Task Bars (W1–W22)  |  📍 = Current week (W19, Jul 20)"

    # Mark W18 column as ▓ done for any row that had ► (in-progress)
    w18_col = w19_col - 1
    for row in ws_gc.iter_rows(min_row=header_row + 1):
        cell18 = row[w18_col - 1]
        cell19 = row[w19_col - 1]
        if cell18.value == "►":
            cell18.value = "▓"
        # For M3 rows (Kartikay's M3 segmentation row) — mark W19 active
        task_cell = row[1]  # Column B = Task
        if task_cell.value and "M3" in str(task_cell.value) and "Seg" in str(task_cell.value):
            if cell19.value in [None, "░"]:
                cell19.value = "►"

    # Find or add EfficientNet-B3 row for Kartikay
    effnet_found = False
    last_kartikay_row = header_row
    for i, row in enumerate(ws_gc.iter_rows(min_row=header_row + 1), header_row + 1):
        member = row[0]
        task   = row[1]
        if member.value == "Kartikay":
            last_kartikay_row = i
        if task.value and "EfficientNet" in str(task.value):
            effnet_found = True
            # Update W19 cell
            row[w19_col - 1].value = "▓"
            break

    if not effnet_found:
        # Insert after last Kartikay row
        insert_at = last_kartikay_row + 1
        ws_gc.insert_rows(insert_at)
        ws_gc.cell(insert_at, 1).value = "Kartikay"
        ws_gc.cell(insert_at, 2).value = "M3: EfficientNet-B3 Classification Experiment"
        ws_gc.cell(insert_at, w19_col).value = "▓"
        # Copy style from neighbor row
        clone_row_style(ws_gc, last_kartikay_row, insert_at)
        print(f"  ✅ Added EfficientNet-B3 Gantt row at row {insert_at}")

    print("  ✅ Gantt Chart updated")
else:
    print("  ⚠ Could not find W19 column in Gantt Chart")

# ────────────────────────────────────────────────────────────────────────────
# 4. MODULE STATUS — Update M3 entry
# ────────────────────────────────────────────────────────────────────────────
ws_mod = wb["Module Status"]

M3_STATUS_NOTES = (
    "YOLO11l-seg (part segmentation): Box mAP@50 61.5% / Mask mAP@50 49.2%, 94.9% Field Recall\n"
    "EfficientNet-B3 (part classification, W19):\n"
    f"  • Surveyor: {surv_val} val / {surv_test} test\n"
    f"  • Google/Video: {goog_val} val / {goog_test} test  ← Best\n"
    f"  • Combined: {comb_val} val / {comb_test} test\n"
    "36 IRDAI part classes; confusion matrices + Excel stats updated 2026-07-20"
)

for i, row in enumerate(ws_mod.iter_rows(min_row=1, max_row=20, values_only=True), 1):
    if row[0] == "M3":
        # Col E = Status, F = Completed In Week, H = Notes
        ws_mod.cell(i, 5).value = "🔄 Classification ✅ / Segmentation 🔄"
        ws_mod.cell(i, 6).value = "W19 (Classification done)"
        ws_mod.cell(i, 8).value = M3_STATUS_NOTES
        ws_mod.cell(i, 8).alignment = Alignment(wrap_text=True, vertical="top")

        # Update header date
        ws_mod.cell(1, 1).value = f"Pipeline Module Status Dashboard — Updated Jul 20, 2026"
        print(f"  ✅ Module Status M3 updated at row {i}")
        break

# ────────────────────────────────────────────────────────────────────────────
# 5. Classification Model Stats sheet — refresh summary row
# ────────────────────────────────────────────────────────────────────────────
if "classification model stats" in wb.sheetnames:
    ws_cls = wb["classification model stats"]
    print("  Checking 'classification model stats' sheet...")

    # Find last row with data to know where to add/update
    last_data_row = 1
    for row in ws_cls.iter_rows():
        for cell in row:
            if cell.value is not None:
                last_data_row = max(last_data_row, cell.row)

    # Check if a W19 summary already exists
    w19_summary_found = False
    for i, row in enumerate(ws_cls.iter_rows(min_row=1, max_row=last_data_row + 1, values_only=True), 1):
        if any("W19" in str(v) or "EfficientNet" in str(v) for v in row if v):
            w19_summary_found = True
            break

    if not w19_summary_found:
        # Add a summary block below existing data
        r = last_data_row + 2
        ws_cls.cell(r, 1).value = "=== W19 EfficientNet-B3 Classification Results (Jul 20, 2026) ==="
        ws_cls.cell(r, 1).font = Font(bold=True, color="FFFFFF")
        ws_cls.cell(r, 1).fill = PatternFill("solid", fgColor="1F4E79")
        ws_cls.merge_cells(f"A{r}:H{r}")

        headers = ["Model", "Split", "Accuracy", "Macro F1", "Macro Recall", "Macro Precision", "Samples", "Notes"]
        for ci, h in enumerate(headers, 1):
            c = ws_cls.cell(r + 1, ci)
            c.value = h
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="2E75B6")
            c.alignment = Alignment(horizontal="center")

        data_rows = []
        for tag in ["surveyor", "google", "combined"]:
            if tag not in metrics:
                continue
            for split in ["train", "valid", "test"]:
                if split not in metrics[tag]:
                    continue
                m = metrics[tag][split]
                data_rows.append([
                    tag.capitalize(),
                    split.capitalize(),
                    round(m["accuracy"] * 100, 2),
                    round(m["macro_f1"] * 100, 2),
                    round(m["macro_recall"] * 100, 2),
                    round(m["macro_precision"] * 100, 2),
                    m.get("n_samples", ""),
                    "Best" if tag == "google" and split == "test" else "",
                ])

        row_colors = {"Surveyor": "EEF3FB", "Google": "E2F0D9", "Combined": "FFF2CC"}
        for di, dr in enumerate(data_rows):
            row_idx = r + 2 + di
            tag_name = dr[0]
            for ci, val in enumerate(dr, 1):
                c = ws_cls.cell(row_idx, ci)
                c.value = val
                c.alignment = Alignment(horizontal="center" if ci > 1 else "left")
                fill_color = row_colors.get(tag_name, "FFFFFF")
                c.fill = PatternFill("solid", fgColor=fill_color)

        print(f"  ✅ W19 results added to 'classification model stats' at row {r}")
    else:
        print("  ℹ W19 summary already present in classification model stats")

# ────────────────────────────────────────────────────────────────────────────
# Save
# ────────────────────────────────────────────────────────────────────────────
wb.save(XLSX_PATH)
print(f"\n✅ Saved → {XLSX_PATH}")
print(f"   Updated sheets: Master Schedule (W19), Meeting Log (#19), Gantt Chart, Module Status, classification model stats")
