import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from copy import copy

def clone_cell_style(src_cell, dest_cell):
    if src_cell.font:
        dest_cell.font = copy(src_cell.font)
    if src_cell.fill:
        dest_cell.fill = copy(src_cell.fill)
    if src_cell.border:
        dest_cell.border = copy(src_cell.border)
    if src_cell.alignment:
        dest_cell.alignment = copy(src_cell.alignment)
    if src_cell.number_format:
        dest_cell.number_format = copy(src_cell.number_format)

def main():
    wb = openpyxl.load_workbook('AI_Insurance_Weekly_Schedule.xlsx')
    
    # -------------------------------------------------------------
    # 1. UPDATE MEETING LOG SHEET
    # -------------------------------------------------------------
    print("Updating 'Meeting Log' sheet...")
    ws_log = wb['Meeting Log']
    
    # Update title
    ws_log['A1'].value = "Weekly Meeting Log — AI Insurance Survey Agent (Meetings 1–17, Source: Team WhatsApp/Logs)"
    
    # Next rows to write are 18 and 19
    m16_data = [
        16, 
        'Jun 29–Jul 3', 
        'To review the comprehensive dataset database documentation, evaluate the tracking logs for our surveyor and video data sources, and check the parallel model training setup used to verify data reliability.',
        'We increased our dataset velocity by manually annotating 750 additional images and collecting 2,000 new raw images from local garage surveyors to expand our training variance. Updated labelling analytics on excel and Finally, we initiated parallel YOLOv11 training cycles across our two distinct data sources to directly compare model efficiency, logging all real-time classification metrics and progress updates directly into Excel.',
        '✅ Parallel YOLOv11 training cycles running; 750 additional images annotated; 2,000 raw surveyor images collected; Excel analytics updated.',
        'https://github.com/vibhu1212/AI-based-fraud-detection-and-damage-analysis-system-for-car-insurance-'
    ]
    
    m17_data = [
        17, 
        'Jul 6–10', 
        'To review the current weekly annotation progress, check the dataset readiness for our next model training loop, and evaluate the upcoming transition toward an automated labeling pipeline with manual correction checks.',
        'We manually labeled 1,000 more images this week to prepare the dataset for our next training run. This will let us start auto-labeling new images by next week, which we will review and correct manually , while updating all of our weekly annotation progress directly in Excel.',
        '✅ 1,000 more images manually labeled; dataset ready for training; auto-labeling (MAL) pipeline designed; Excel progress logs updated.',
        'https://github.com/vibhu1212/AI-based-fraud-detection-and-damage-analysis-system-for-car-insurance-'
    ]
    
    # Write Meeting 16 (Row 18)
    for col_idx, val in enumerate(m16_data, 1):
        cell = ws_log.cell(row=18, column=col_idx, value=val)
        # Clone style from Row 17 (Meeting 15)
        src_cell = ws_log.cell(row=17, column=col_idx)
        clone_cell_style(src_cell, cell)
        
    # Write Meeting 17 (Row 19)
    for col_idx, val in enumerate(m17_data, 1):
        cell = ws_log.cell(row=19, column=col_idx, value=val)
        # Clone style from Row 17 (Meeting 15)
        src_cell = ws_log.cell(row=17, column=col_idx)
        clone_cell_style(src_cell, cell)

    # -------------------------------------------------------------
    # 2. UPDATE MASTER SCHEDULE SHEET
    # -------------------------------------------------------------
    print("Updating 'Master Schedule' sheet...")
    ws_sched = wb['Master Schedule']
    
    # Row 18: W14, Jun 15-19 -> Change "W14\n📍 TODAY" to 14
    ws_sched.cell(row=18, column=1, value=14)
    
    # Custom fills for status
    fill_done = PatternFill(start_color="FFABEBC6", end_color="FFABEBC6", fill_type="solid")
    fill_in_progress = PatternFill(start_color="FFFAD7A0", end_color="FFFAD7A0", fill_type="solid")
    fill_pending = PatternFill(start_color="FFF2F3F4", end_color="FFF2F3F4", fill_type="solid")
    
    # Update rows 20 to 26
    # Columns:
    # 1: Week
    # 2: Dates
    # 3: Phase
    # 4: Target Module / Focus
    # 5: Anubhav (Model/Training)
    # 6: Vibhu (Data/Annotation)
    # 7: Kartikay (DB/DataPrep)
    # 8: Milestones & Deliverables
    # 9: Status
    # 10: Comments
    
    updates = {
        20: {
            4: 'M3 Playground & Parallel Training',
            5: 'Initiate parallel YOLOv11 training cycles across Surveyor vs Video/Combined data sources; compare model efficiency and log real-time classification metrics in Excel',
            6: 'Manually annotate 750 additional images to expand variance and increase dataset velocity',
            7: 'Collect 2,000 new raw images from local garage surveyors; update labeling analytics and metrics in Excel',
            8: '✅ Parallel YOLOv11 training initiated; 750 images annotated; 2,000 raw images collected',
            9: '✅ Done',
            10: 'Meeting 16 ✅ — Parallel YOLOv11 training & 2,750 images expanded'
        },
        21: {
            4: 'M3 Dataset Expansion & MAL Pipeline Design',
            5: 'Evaluate dataset readiness for next model training loop; design automated labeling pipeline using trained YOLO models',
            6: 'Manually label 1,000 additional images to prepare for the next training run; update weekly annotation progress in Excel',
            7: 'Organize newly annotated images; set up raw image ingestion scripts for automated labeling transition',
            8: '✅ 1,000 images labeled; automated labeling pipeline designed; Excel tracking updated',
            9: '✅ Done',
            10: 'Meeting 17 ✅ — 1,000 images labeled & MAL pipeline prepared'
        },
        22: {
            1: 'W18\n📍 TODAY',
            4: 'M3 Model-Assisted Labeling & Roboflow Upload',
            5: 'Run automated Model-Assisted Labeling (MAL) pipeline on all 2,099 unlabeled images using the best YOLO11l Combined model',
            6: 'Perform manual review and correction of the auto-labeled dataset on Roboflow; verify segmentation boundaries',
            7: 'Build and execute the resumable multi-threaded upload script to Roboflow; verify zero out-of-bounds coordinates; update progress logging',
            8: '🔄 2,099 images auto-labeled, validated, and uploaded to Roboflow; manual review in progress',
            9: '🔄 In Progress',
            10: 'Meeting 18 🔄 — MAL pipeline executed, 2,099 images uploaded to Roboflow'
        },
        23: {
            4: 'M3 Retraining & Performance Optimization',
            5: 'Integrate manually corrected auto-labeled data; retrain M3 part segmentation models (Surveyor, Video, Combined) with optimized augmentations',
            6: 'Finalize manual review of Roboflow annotations; export versioned dataset splits; audit class balance',
            7: 'Generate final validation report; update Excel metrics (class_balance sheets); package trained model weights',
            8: '⏳ M3 part segmentation retrained on expanded dataset; final class balance and training metrics logged in Excel',
            9: '⏳ Pending',
            10: 'Phase 3 (M3 Retraining) final week'
        },
        24: {
            4: 'M4 Damage Detection Model Training & Fine-Tuning',
            5: 'Train M4 damage detection models (Mask R-CNN + Custom UNet) on labeled dataset; monitor loss/mAP',
            6: 'Annotate edge-case/uncertain predictions; support M4 model evaluation',
            7: 'Create train/val/test splits for damage dataset; prepare evaluation data',
            8: '⏳ M4 models trained and evaluated',
            9: '⏳ Pending',
            10: 'Phase 3 (M4 Training) begins'
        },
        25: {
            4: 'M5 Depth Estimation, M6 Pricing Engine, & M7 Report Generator',
            5: 'Train depth estimation models (M5); fine-tune InternVL2/LLaVA-1.6 for report generation (M7)',
            6: 'Compile depreciation tables and OEM parts catalog; verify pricing engine logic (M6)',
            7: 'Set up local lookup database for M6 pricing; implement citation verifier for M7 reports',
            8: '⏳ M5 depth estimation, M6 pricing engine, and M7 report generator integrated',
            9: '⏳ Pending',
            10: 'Integration of M5, M6, and M7 modules'
        },
        26: {
            3: 'Phase 4\nPackaging & Handover',
            4: 'Packaging, Docs, Demo, & Handover',
            5: 'Optimize end-to-end pipeline latency; package models via BentoML; write technical docs',
            6: 'Write dataset cards; document annotation ontology and process; handover checklist',
            7: 'Create deployment guide; prepare Docker Compose environment; live system demo',
            8: '🏁 Project Complete — Full handover to TIH-IoT',
            9: '⏳ Pending',
            10: 'Fellowship end — Aug 14, 2026'
        }
    }
    
    for row_idx, col_vals in updates.items():
        for col_idx, val in col_vals.items():
            cell = ws_sched.cell(row=row_idx, column=col_idx, value=val)
            # Update fill color for Status column (9)
            if col_idx == 9:
                if val == '✅ Done':
                    cell.fill = fill_done
                elif val == '🔄 In Progress':
                    cell.fill = fill_in_progress
                elif val == '⏳ Pending':
                    cell.fill = fill_pending
                    
    # -------------------------------------------------------------
    # 3. UPDATE MODULE STATUS SHEET
    # -------------------------------------------------------------
    print("Updating 'Module Status' sheet...")
    ws_mod = wb['Module Status']
    
    # M3 Part Segmentation (Row 6):
    ws_mod.cell(row=6, column=5, value='🔄 In Progress').fill = fill_in_progress
    ws_mod.cell(row=6, column=6, value='W19 (Est.)')
    
    # M4 Damage Analysis (Row 7):
    ws_mod.cell(row=7, column=5, value='⏳ Pending').fill = fill_pending
    ws_mod.cell(row=7, column=6, value='W20 (Est.)')
    
    # M5 (Row 8): Completed in week
    ws_mod.cell(row=8, column=6, value='W21 (Est.)')
    
    # M6 (Row 9): Completed in week
    ws_mod.cell(row=9, column=6, value='W21 (Est.)')
    
    # M7 (Row 10): Completed in week
    ws_mod.cell(row=10, column=6, value='W21 (Est.)')

    # -------------------------------------------------------------
    # 4. UPDATE GANTT CHART SHEET
    # -------------------------------------------------------------
    print("Updating 'Gantt Chart' sheet...")
    ws_gantt = wb['Gantt Chart']
    
    # Row 1: Header/Title
    ws_gantt['A1'].value = "Gantt Chart — Weekly Task Bars (W1–W22)  |  📍 = Current week (W18, Jul 13)"
    
    # Reference cells for styles
    ref_completed = ws_gantt.cell(row=3, column=3) # '▓'
    ref_current = ws_gantt.cell(row=7, column=16)   # '►'
    ref_scheduled = ws_gantt.cell(row=7, column=13) # '░'
    ref_empty = ws_gantt.cell(row=7, column=18)     # None
    
    # Gantt Chart updates for columns W11 to W22 (Excel cols 13 to 24)
    # Mapping row numbers to active task definitions
    # Week mappings (W11=13, W12=14, ..., W22=24)
    gantt_updates = {
        6: { # M3 SegFormer-B5 Part Segmentation
            17: '▓', 18: '▓', 19: '►', 20: '░'
        },
        7: { # M4: Dual-Model Training (RCNN+UNet)
            21: '░'
        },
        8: { # M4: Cross-Training Distillation
            21: '░'
        },
        9: { # M5: Depth UNet + 3DGS Benchmark
            22: '░'
        },
        10: { # M7: VLM Fine-tune + GRAD-CAM
            22: '░'
        },
        11: { # GPU Research / Compute Migration
            15: '▓', 16: '▓'
        },
        12: { # Pipeline Optimization
            23: '░'
        },
        13: { # Research Paper + Docs
            23: '░'
        },
        20: { # M4 Damage Annotation Sprint (1500+)
            17: '▓', 18: '▓'
        },
        21: { # Hard Samples Annotation
            19: '►', 20: '░'
        },
        22: { # Local Database Lookup Build
            22: '░'
        },
        23: { # Integration Testing Support
            23: '░'
        },
        24: { # Dataset Card + Pipeline Docs
            23: '░'
        },
        29: { # Dataset Audit + Metrics
            15: '▓'
        },
        30: { # Severity Classification (M4 support)
            17: '▓', 18: '▓'
        },
        31: { # Multi-view Image Sets (M5 prep)
            22: '░'
        },
        32: { # IRDAI/OEM Pricing Data (M6)
            22: '░'
        },
        33: { # Dataset Version Lock + Test Set Isolation
            20: '░'
        },
        34: { # Deployment + Demo Environment
            23: '░'
        }
    }
    
    # Apply Gantt updates for W11 to W22
    for r in range(3, 35):
        for c in range(13, 25): # Columns 13 to 24 (W11 to W22)
            cell = ws_gantt.cell(row=r, column=c)
            # Check if this row has an update for this column
            target_val = None
            if r in gantt_updates and c in gantt_updates[r]:
                target_val = gantt_updates[r][c]
                
            cell.value = target_val
            # Apply styling
            if target_val == '▓':
                clone_cell_style(ref_completed, cell)
            elif target_val == '►':
                clone_cell_style(ref_current, cell)
            elif target_val == '░':
                clone_cell_style(ref_scheduled, cell)
            else:
                clone_cell_style(ref_empty, cell)
                
    wb.save('AI_Insurance_Weekly_Schedule.xlsx')
    print("AI_Insurance_Weekly_Schedule.xlsx updated successfully!")

if __name__ == '__main__':
    main()
