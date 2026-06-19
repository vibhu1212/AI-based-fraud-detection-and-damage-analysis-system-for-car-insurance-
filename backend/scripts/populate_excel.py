import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

def populate_and_style_excel():
    excel_path = "AI_Insurance_Weekly_Schedule.xlsx"
    print(f"Loading workbook: {excel_path}")
    wb = openpyxl.load_workbook(excel_path)
    
    # Get or create the 5th sheet
    sheet_name = "classification model stats"
    if sheet_name not in wb.sheetnames:
        print(f"Sheet {sheet_name} not found! Creating it...")
        sheet = wb.create_sheet(title=sheet_name)
    else:
        sheet = wb[sheet_name]
    
    # Clear any previous content to avoid overlapping columns
    sheet.delete_rows(1, sheet.max_row + 10)
    
    print("Populating headers and data...")
    
    # Define headers
    headers = [
        "types of classification model", 
        "Primary Architecture",
        "Number of classes", 
        "Training Images",
        "Validation Images",
        "F1 score (Val Split)",           # Image-level validation
        "Recall (Val Split)",             # Image-level validation
        "mAP@50 / Accuracy (Val)",        # Strict metric
        "Mask-Level F1 (Val)",            # Strict mask overlap
        "Mask-Level Recall (Val)",        # Strict mask recall
        "QuickShare Recall (Image)",      # Empirical test recall
        "QuickShare F1 (Image)",          # Empirical test F1
        "Model Weight Path"
    ]
    for col_idx, header in enumerate(headers, 1):
        sheet.cell(row=1, column=col_idx, value=header)
        
    # Data values
    # Row 2: Vehicle detection (M2)
    sheet.cell(row=2, column=1, value="Vehicle detection")
    sheet.cell(row=2, column=2, value="YOLO26n-cls")
    sheet.cell(row=2, column=3, value=6)                # Number of classes
    sheet.cell(row=2, column=4, value=2116)             # Training images
    sheet.cell(row=2, column=5, value=576)              # Validation images
    sheet.cell(row=2, column=6, value=0.981)            # F1 score (Val Split)
    sheet.cell(row=2, column=7, value=0.981)            # Recall (Val Split)
    sheet.cell(row=2, column=8, value=0.981)            # Accuracy (Val Split)
    sheet.cell(row=2, column=9, value="N/A")            # Mask F1
    sheet.cell(row=2, column=10, value="N/A")           # Mask Recall
    sheet.cell(row=2, column=11, value="66.7% (100% Car)") # QuickShare Recall
    sheet.cell(row=2, column=12, value="53.3% (100% Car)") # QuickShare F1
    sheet.cell(row=2, column=13, value="backend/models/yolo26n_finetuned.pt")
    
    # Row 3: Part segmentation (M3)
    sheet.cell(row=3, column=1, value="Part segmentation")
    sheet.cell(row=3, column=2, value="YOLO26m-seg")
    sheet.cell(row=3, column=3, value=18)               # Number of classes
    sheet.cell(row=3, column=4, value=320)              # Training images
    sheet.cell(row=3, column=5, value=80)               # Validation images
    sheet.cell(row=3, column=6, value=1.000)            # F1 score (Val Split - Image)
    sheet.cell(row=3, column=7, value=1.000)            # Recall (Val Split - Image)
    sheet.cell(row=3, column=8, value=0.672)            # mAP@50
    sheet.cell(row=3, column=9, value=0.676)            # Mask-Level F1 (Val Split)
    sheet.cell(row=3, column=10, value=0.813)           # Mask-Level Recall (Val Split)
    sheet.cell(row=3, column=11, value=0.788)           # QuickShare Recall
    sheet.cell(row=3, column=12, value=0.881)           # QuickShare F1
    sheet.cell(row=3, column=13, value="backend/models/yolo26m_parts_seg.pt")
    
    # Row 4: Damage Detection (M4)
    sheet.cell(row=4, column=1, value="Damage Detection")
    sheet.cell(row=4, column=2, value="YOLO11l-seg")
    sheet.cell(row=4, column=3, value=7)                # Number of classes
    sheet.cell(row=4, column=4, value=14898)            # Training images
    sheet.cell(row=4, column=5, value=4258)             # Validation images
    sheet.cell(row=4, column=6, value=0.980)            # F1 score (Val/QS - Image)
    sheet.cell(row=4, column=7, value=0.960)            # Recall (Val/QS - Image)
    sheet.cell(row=4, column=8, value=0.318)            # mAP@50
    sheet.cell(row=4, column=9, value=0.391)            # Mask-Level F1 (Val Split)
    sheet.cell(row=4, column=10, value=0.327)           # Mask-Level Recall (Val Split)
    sheet.cell(row=4, column=11, value=0.960)           # QuickShare Recall
    sheet.cell(row=4, column=12, value=0.980)           # QuickShare F1
    sheet.cell(row=4, column=13, value="backend/runs/damage_seg/yolo11l_damage_seg_local/weights/best.pt")
    
    print("Styling cells...")
    
    # Define styles to match "Master Schedule" and "Module Status" theme
    header_font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F3864", end_color="1F3864", fill_type="solid")
    
    data_font_bold = Font(name="Calibri", size=11, bold=True, color="000000")
    data_font = Font(name="Calibri", size=11, bold=False, color="000000")
    
    # Thin borders
    thin_border_side = Side(border_style="thin", color="D3D3D3")
    border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
    
    # Alignments
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    center_align = Alignment(horizontal="center", vertical="center")
    left_align = Alignment(horizontal="left", vertical="center")
    
    # Format Header Row (Row 1)
    sheet.row_dimensions[1].height = 28
    for col_idx in range(1, 14):
        cell = sheet.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_align
        cell.border = border
        
    # Format Data Rows (Rows 2, 3, 4)
    row_heights = {2: 22, 3: 22, 4: 22}
    for row_idx, height in row_heights.items():
        sheet.row_dimensions[row_idx].height = height
        
        # Column A (Model Type)
        cell_a = sheet.cell(row=row_idx, column=1)
        cell_a.font = data_font_bold
        cell_a.alignment = left_align
        cell_a.border = border
        
        # Column B (Architecture)
        cell_b = sheet.cell(row=row_idx, column=2)
        cell_b.font = data_font
        cell_b.alignment = center_align
        cell_b.border = border
        
        # Numeric Columns: Integers (C, D, E)
        for col_idx in [3, 4, 5]:
            cell = sheet.cell(row=row_idx, column=col_idx)
            cell.font = data_font
            cell.alignment = center_align
            cell.border = border
            cell.number_format = "#,##0"
            
        # Numeric/Text Columns (F, G, H, I, J, K, L)
        for col_idx in [6, 7, 8, 9, 10, 11, 12]:
            cell = sheet.cell(row=row_idx, column=col_idx)
            cell.font = data_font
            cell.alignment = center_align
            cell.border = border
            val = cell.value
            if isinstance(val, (int, float)):
                cell.number_format = "0.0%"
            
        # Model Weight Path (M)
        cell_m = sheet.cell(row=row_idx, column=13)
        cell_m.font = data_font
        cell_m.alignment = left_align
        cell_m.border = border
            
    # Adjust column widths to prevent clipping
    for col_idx in range(1, 14):
        col_letter = get_column_letter(col_idx)
        max_len = 0
        for r in range(1, 5):
            val = str(sheet.cell(row=r, column=col_idx).value or "")
            if len(val) > max_len:
                max_len = len(val)
        # Add padding and set width
        sheet.column_dimensions[col_letter].width = max(max_len + 4, 15)
        
    print("Saving workbook...")
    wb.save(excel_path)
    print("Workbook saved successfully!")

if __name__ == "__main__":
    populate_and_style_excel()
