import os
import json
from pathlib import Path
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# Paths
BASE_DIR  = Path(__file__).resolve().parents[4]
EXP_DIR   = BASE_DIR / "backend" / "classification_experiment"
LOG_DIR   = EXP_DIR / "training_logs"
EVAL_DIR  = EXP_DIR / "evaluation"
SCHEDULE_XLSX = BASE_DIR / "AI_Insurance_Weekly_Schedule.xlsx"

# Color Themes
THEMES = {
    "surveyor": {
        "primary": "7C3AED",  # Purple
        "light": "F3E8FF",    # Light Purple
        "name": "Surveyor Model"
    },
    "google": {
        "primary": "3B82F6",  # Blue
        "light": "DBEAFE",    # Light Blue
        "name": "Google/Video Model"
    },
    "combined": {
        "primary": "10B981",  # Green
        "light": "D1FAE5",    # Light Green
        "name": "Combined Model"
    }
}

WHITE = "FFFFFF"
GRAY_TEXT = "374151"
BORDER_COLOR = "D1D5DB"

def thin_border():
    s = Side(style="thin", color=BORDER_COLOR)
    return Border(left=s, right=s, top=s, bottom=s)

def header_fill(hex_color):
    return PatternFill("solid", fgColor=hex_color)

def cell(ws, r, c, val, bg=None, bold=False, align="center", fmt=None, size=9, fg=None):
    cell_obj = ws.cell(row=r, column=c, value=val)
    if bg:
        cell_obj.fill = PatternFill("solid", fgColor=bg)
    color = fg if fg else ("000000" if bg != "7C3AED" and bg != "3B82F6" and bg != "10B981" else WHITE)
    cell_obj.font = Font(bold=bold, size=size, color=color)
    cell_obj.alignment = Alignment(horizontal=align, vertical="center", wrap_text=True)
    cell_obj.border = thin_border()
    if fmt:
        cell_obj.number_format = fmt
    return cell_obj

def main():
    # Load weekly schedule
    if not SCHEDULE_XLSX.exists():
        print(f"Error: {SCHEDULE_XLSX} not found.")
        return

    wb = openpyxl.load_workbook(SCHEDULE_XLSX)
    sheet_name = "CNN classification stats"
    
    # Delete sheet if exists to refresh it completely
    if sheet_name in wb.sheetnames:
        del wb[sheet_name]
    
    ws = wb.create_sheet(title=sheet_name)
    ws.views.sheetView[0].showGridLines = True

    # Title block
    ws.merge_cells("A1:Q1")
    title_cell = ws.cell(1, 1, "CNN-based Vehicle Part Classification Experiment Results (EfficientNet-B3)")
    title_cell.font = Font(size=16, bold=True, color="1F2937")
    title_cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 40

    ws.merge_cells("A2:Q2")
    sub_cell = ws.cell(2, 1, "Comparative performance metrics of models trained on Surveyor, Google/Video, and Combined datasets across 36 classes")
    sub_cell.font = Font(size=11, italic=True, color="4B5563")
    sub_cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[2].height = 20

    # Load data
    with open(EVAL_DIR / "full_splits_metrics.json") as f:
        metrics = json.load(f)

    # Load training configs
    configs = {}
    for tag in ["surveyor", "google", "combined"]:
        p = LOG_DIR / f"training_{tag}.json"
        if p.exists():
            with open(p) as f:
                configs[tag] = json.load(f)
        else:
            configs[tag] = {}

    # Get class list
    classes = sorted(list(metrics["surveyor"]["train"]["classes"].keys()))

    # Column configuration
    col_offsets = {
        "surveyor": 1,  # A
        "google": 7,    # G
        "combined": 13  # M
    }

    # Setup column widths
    for offset in col_offsets.values():
        ws.column_dimensions[get_column_letter(offset)].width = 28      # Class Name / Key
        ws.column_dimensions[get_column_letter(offset+1)].width = 12    # Precision / Train
        ws.column_dimensions[get_column_letter(offset+2)].width = 12    # Recall / Val
        ws.column_dimensions[get_column_letter(offset+3)].width = 12    # F1 / Test
        ws.column_dimensions[get_column_letter(offset+4)].width = 12    # Support / Delta
    
    # Spacer columns
    ws.column_dimensions["F"].width = 4
    ws.column_dimensions["L"].width = 4

    for tag in ["surveyor", "google", "combined"]:
        start_c = col_offsets[tag]
        theme = THEMES[tag]
        cfg = configs.get(tag, {})
        tag_metrics = metrics[tag]

        # ─────────────────────────────────────────────
        # TABLE 1: Model & Hyperparameters
        # ─────────────────────────────────────────────
        ws.merge_cells(start_row=4, start_column=start_c, end_row=4, end_column=start_c+4)
        c_title = cell(ws, 4, start_c, f"{theme['name']} - Configurations", bg=theme["primary"], bold=True, size=10)
        ws.row_dimensions[4].height = 24

        h_params = [
            ("Architecture", cfg.get("architecture", "EfficientNet-B3")),
            ("Number of Classes", cfg.get("num_classes", len(classes))),
            ("Image Input Size", f"{cfg.get('img_size', 300)}x{cfg.get('img_size', 300)}"),
            ("Batch Size", cfg.get("batch_size", 16)),
            ("Optimizer", cfg.get("optimizer", "AdamW")),
            ("Learning Rate", cfg.get("learning_rate", 5e-5)),
            ("Weight Decay", cfg.get("weight_decay", 1e-4)),
            ("Early Stop Patience", cfg.get("early_stopping_patience", 20)),
            ("Total Epochs Run", cfg.get("epochs_run", 80)),
            ("Best Epoch Val Acc", cfg.get("best_val_acc", 0.0)),
            ("Training Time (min)", round(cfg.get("total_training_seconds", 0.0) / 60, 1))
        ]

        for i, (k, v) in enumerate(h_params):
            r = 5 + i
            ws.merge_cells(start_row=r, start_column=start_c, end_row=r, end_column=start_c+2)
            cell(ws, r, start_c, k, bold=True, align="left", bg=theme["light"])
            ws.cell(r, start_c+1).border = thin_border()
            ws.cell(r, start_c+2).border = thin_border()
            
            ws.merge_cells(start_row=r, start_column=start_c+3, end_row=r, end_column=start_c+4)
            fmt = "0.00%" if k == "Best Epoch Val Acc" else ("0.00E+00" if k == "Learning Rate" else None)
            cell(ws, r, start_c+3, v, align="center", fmt=fmt)
            ws.cell(r, start_c+4).border = thin_border()
            ws.row_dimensions[r].height = 18

        # ─────────────────────────────────────────────
        # TABLE 2: Dataset Split Summary
        # ─────────────────────────────────────────────
        start_r = 17
        ws.merge_cells(start_row=start_r, start_column=start_c, end_row=start_r, end_column=start_c+4)
        cell(ws, start_r, start_c, f"{theme['name']} - Dataset Split Summary", bg=theme["primary"], bold=True, size=10)
        ws.row_dimensions[start_r].height = 24

        cell(ws, start_r+1, start_c, "Split Name", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+1, "Images Count", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+2, "Percentage %", bg=theme["light"], bold=True)
        ws.merge_cells(start_row=start_r+1, start_column=start_c+3, end_row=start_r+1, end_column=start_c+4)
        cell(ws, start_r+1, start_c+3, "Description", bg=theme["light"], bold=True)
        ws.cell(start_r+1, start_c+4).border = thin_border()
        ws.row_dimensions[start_r+1].height = 20

        counts = {
            "Train set": tag_metrics["train"]["classes"],
            "Validation set": tag_metrics["valid"]["classes"],
            "Test set": tag_metrics["test"]["classes"]
        }
        total_imgs = sum(sum(cls["support"] for cls in split_d.values()) for split_d in counts.values())

        for idx, (split_name, split_d) in enumerate(counts.items()):
            r = start_r + 2 + idx
            split_count = sum(cls["support"] for cls in split_d.values())
            pct_val = split_count / total_imgs if total_imgs > 0 else 0.0
            desc = "Model training optimization" if idx == 0 else ("Hyperparameter validation" if idx == 1 else "Unseen comparative evaluation")
            
            cell(ws, r, start_c, split_name, align="left", bold=True)
            cell(ws, r, start_c+1, split_count, fmt="#,##0")
            cell(ws, r, start_c+2, pct_val, fmt="0.00%")
            ws.merge_cells(start_row=r, start_column=start_c+3, end_row=r, end_column=start_c+4)
            cell(ws, r, start_c+3, desc, align="left")
            ws.cell(r, start_c+4).border = thin_border()
            ws.row_dimensions[r].height = 18

        # ─────────────────────────────────────────────
        # TABLE 3: Overall Performance Metrics
        # ─────────────────────────────────────────────
        start_r = 23
        ws.merge_cells(start_row=start_r, start_column=start_c, end_row=start_r, end_column=start_c+4)
        cell(ws, start_r, start_c, f"{theme['name']} - Overall Metrics", bg=theme["primary"], bold=True, size=10)
        ws.row_dimensions[start_r].height = 24

        cell(ws, start_r+1, start_c, "Data Split", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+1, "Accuracy", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+2, "Macro Recall", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+3, "Macro Precision", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+4, "Macro F1-Score", bg=theme["light"], bold=True)
        ws.row_dimensions[start_r+1].height = 20

        splits = ["train", "valid", "test"]
        for idx, split in enumerate(splits):
            r = start_r + 2 + idx
            sp_data = tag_metrics[split]
            cell(ws, r, start_c, split.capitalize(), align="left", bold=True)
            cell(ws, r, start_c+1, sp_data["accuracy"], fmt="0.00%")
            cell(ws, r, start_c+2, sp_data["macro_recall"], fmt="0.00%")
            cell(ws, r, start_c+3, sp_data["macro_precision"], fmt="0.00%")
            cell(ws, r, start_c+4, sp_data["macro_f1"], fmt="0.00%")
            ws.row_dimensions[r].height = 18

        # ─────────────────────────────────────────────
        # TABLE 4: Class-Level Train Split Performance
        # ─────────────────────────────────────────────
        start_r = 29
        ws.merge_cells(start_row=start_r, start_column=start_c, end_row=start_r, end_column=start_c+4)
        cell(ws, start_r, start_c, f"{theme['name']} - Train Split Detailed Performance", bg=theme["primary"], bold=True, size=10)
        ws.row_dimensions[start_r].height = 24

        cell(ws, start_r+1, start_c, "Class Name", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+1, "Precision %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+2, "Recall %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+3, "F1-Score %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+4, "Support", bg=theme["light"], bold=True)
        ws.row_dimensions[start_r+1].height = 20

        for idx, cls_name in enumerate(classes):
            r = start_r + 2 + idx
            cls_data = tag_metrics["train"]["classes"][cls_name]
            bg_alt = "FAFAFA" if idx % 2 == 1 else None
            cell(ws, r, start_c, cls_name, align="left", bg=bg_alt)
            cell(ws, r, start_c+1, cls_data["precision"], fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+2, cls_data["recall"], fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+3, cls_data["f1"], fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+4, cls_data["support"], fmt="#,##0", bg=bg_alt)
            ws.row_dimensions[r].height = 17

        # ─────────────────────────────────────────────
        # TABLE 5: Class-Level Val Split Performance
        # ─────────────────────────────────────────────
        start_r = 69
        ws.merge_cells(start_row=start_r, start_column=start_c, end_row=start_r, end_column=start_c+4)
        cell(ws, start_r, start_c, f"{theme['name']} - Val Split Detailed Performance", bg=theme["primary"], bold=True, size=10)
        ws.row_dimensions[start_r].height = 24

        cell(ws, start_r+1, start_c, "Class Name", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+1, "Precision %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+2, "Recall %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+3, "F1-Score %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+4, "Support", bg=theme["light"], bold=True)
        ws.row_dimensions[start_r+1].height = 20

        for idx, cls_name in enumerate(classes):
            r = start_r + 2 + idx
            cls_data = tag_metrics["valid"]["classes"][cls_name]
            bg_alt = "FAFAFA" if idx % 2 == 1 else None
            cell(ws, r, start_c, cls_name, align="left", bg=bg_alt)
            cell(ws, r, start_c+1, cls_data["precision"], fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+2, cls_data["recall"], fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+3, cls_data["f1"], fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+4, cls_data["support"], fmt="#,##0", bg=bg_alt)
            ws.row_dimensions[r].height = 17

        # ─────────────────────────────────────────────
        # TABLE 6: Class-Level Test Split Performance
        # ─────────────────────────────────────────────
        start_r = 109
        ws.merge_cells(start_row=start_r, start_column=start_c, end_row=start_r, end_column=start_c+4)
        cell(ws, start_r, start_c, f"{theme['name']} - Test Split Detailed Performance", bg=theme["primary"], bold=True, size=10)
        ws.row_dimensions[start_r].height = 24

        cell(ws, start_r+1, start_c, "Class Name", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+1, "Precision %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+2, "Recall %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+3, "F1-Score %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+4, "Support", bg=theme["light"], bold=True)
        ws.row_dimensions[start_r+1].height = 20

        for idx, cls_name in enumerate(classes):
            r = start_r + 2 + idx
            cls_data = tag_metrics["test"]["classes"][cls_name]
            bg_alt = "FAFAFA" if idx % 2 == 1 else None
            cell(ws, r, start_c, cls_name, align="left", bg=bg_alt)
            cell(ws, r, start_c+1, cls_data["precision"], fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+2, cls_data["recall"], fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+3, cls_data["f1"], fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+4, cls_data["support"], fmt="#,##0", bg=bg_alt)
            ws.row_dimensions[r].height = 17

        # ─────────────────────────────────────────────
        # TABLE 7: Class-Level F1 Score Comparison (Train vs Val vs Test)
        # ─────────────────────────────────────────────
        start_r = 149
        ws.merge_cells(start_row=start_r, start_column=start_c, end_row=start_r, end_column=start_c+4)
        cell(ws, start_r, start_c, f"{theme['name']} - F1 Comparison & Generalization", bg=theme["primary"], bold=True, size=10)
        ws.row_dimensions[start_r].height = 24

        cell(ws, start_r+1, start_c, "Class Name", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+1, "Train F1 %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+2, "Val F1 %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+3, "Test F1 %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+4, "Overfit Delta", bg=theme["light"], bold=True)
        ws.row_dimensions[start_r+1].height = 20

        for idx, cls_name in enumerate(classes):
            r = start_r + 2 + idx
            train_f1 = tag_metrics["train"]["classes"][cls_name]["f1"]
            val_f1 = tag_metrics["valid"]["classes"][cls_name]["f1"]
            test_f1 = tag_metrics["test"]["classes"][cls_name]["f1"]
            delta = train_f1 - test_f1
            bg_alt = "FAFAFA" if idx % 2 == 1 else None
            cell(ws, r, start_c, cls_name, align="left", bg=bg_alt)
            cell(ws, r, start_c+1, train_f1, fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+2, val_f1, fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+3, test_f1, fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+4, delta, fmt="0.00%", bg=bg_alt)
            ws.row_dimensions[r].height = 17

        # ─────────────────────────────────────────────
        # TABLE 8: Class-Level Recall Comparison (Train vs Val vs Test)
        # ─────────────────────────────────────────────
        start_r = 189
        ws.merge_cells(start_row=start_r, start_column=start_c, end_row=start_r, end_column=start_c+4)
        cell(ws, start_r, start_c, f"{theme['name']} - Recall Generalization", bg=theme["primary"], bold=True, size=10)
        ws.row_dimensions[start_r].height = 24

        cell(ws, start_r+1, start_c, "Class Name", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+1, "Train Rec %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+2, "Val Rec %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+3, "Test Rec %", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+4, "Gap %", bg=theme["light"], bold=True)
        ws.row_dimensions[start_r+1].height = 20

        for idx, cls_name in enumerate(classes):
            r = start_r + 2 + idx
            train_rec = tag_metrics["train"]["classes"][cls_name]["recall"]
            val_rec = tag_metrics["valid"]["classes"][cls_name]["recall"]
            test_rec = tag_metrics["test"]["classes"][cls_name]["recall"]
            gap = train_rec - test_rec
            bg_alt = "FAFAFA" if idx % 2 == 1 else None
            cell(ws, r, start_c, cls_name, align="left", bg=bg_alt)
            cell(ws, r, start_c+1, train_rec, fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+2, val_rec, fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+3, test_rec, fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+4, gap, fmt="0.00%", bg=bg_alt)
            ws.row_dimensions[r].height = 17

        # ─────────────────────────────────────────────
        # TABLE 9: Top 5 Difficult Classes
        # ─────────────────────────────────────────────
        start_r = 229
        ws.merge_cells(start_row=start_r, start_column=start_c, end_row=start_r, end_column=start_c+4)
        cell(ws, start_r, start_c, f"{theme['name']} - Top 5 Challenging Classes", bg=theme["primary"], bold=True, size=10)
        ws.row_dimensions[start_r].height = 24

        cell(ws, start_r+1, start_c, "Class Name", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+1, "Test Support", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+2, "Test F1-Score", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+3, "Train F1-Score", bg=theme["light"], bold=True)
        cell(ws, start_r+1, start_c+4, "Val F1-Score", bg=theme["light"], bold=True)
        ws.row_dimensions[start_r+1].height = 20

        # Sort classes by test F1 score (ascending), filter to those with support > 0 on test set
        non_zero_classes = [c for c in classes if tag_metrics["test"]["classes"][c]["support"] > 0]
        sorted_challenging = sorted(non_zero_classes, key=lambda c: tag_metrics["test"]["classes"][c]["f1"])[:5]

        # In case we have fewer than 5 non-zero support classes, pad with classes sorted by test F1 overall
        if len(sorted_challenging) < 5:
            remaining = [c for c in classes if c not in sorted_challenging]
            sorted_challenging += sorted(remaining, key=lambda c: tag_metrics["test"]["classes"][c]["f1"])[:5 - len(sorted_challenging)]

        for idx, cls_name in enumerate(sorted_challenging):
            r = start_r + 2 + idx
            cls_test = tag_metrics["test"]["classes"][cls_name]
            cls_train = tag_metrics["train"]["classes"][cls_name]
            cls_val = tag_metrics["valid"]["classes"][cls_name]
            bg_alt = "FAFAFA" if idx % 2 == 1 else None
            cell(ws, r, start_c, cls_name, align="left", bg=bg_alt)
            cell(ws, r, start_c+1, cls_test["support"], fmt="#,##0", bg=bg_alt)
            cell(ws, r, start_c+2, cls_test["f1"], fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+3, cls_train["f1"], fmt="0.00%", bg=bg_alt)
            cell(ws, r, start_c+4, cls_val["f1"], fmt="0.00%", bg=bg_alt)
            ws.row_dimensions[r].height = 18

    # Save weekly schedule workbook
    wb.save(SCHEDULE_XLSX)
    print(f"Weekly Schedule successfully updated at: {SCHEDULE_XLSX}")

if __name__ == "__main__":
    main()
