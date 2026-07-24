#!/usr/bin/env python3
"""
Generate Multi-Model Side-by-Side Visual Comparative Contact Sheets for M5 3D Depth Estimation.
Assembles 8-column visual grid comparisons for sample test damage images.
"""

import os
import glob
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = BASE_DIR / "output" / "m5_depth_benchmark"
COLOR_DIR = OUTPUT_DIR / "colored_visualizations"
CONTACT_SHEETS_DIR = OUTPUT_DIR / "comparative_contact_sheets"
CONTACT_SHEETS_DIR.mkdir(parents=True, exist_ok=True)

TEST_IMAGES = [
    "IMG-20260127-WA0001",
    "IMG-20260127-WA0006",
    "IMG-20260127-WA0013",
    "IMG-20260127-WA0026",
    "IMG-20260127-WA0043"
]

MODELS = [
    ("Original Image", "orig"),
    ("DAv2 Small", "DepthAnythingV2_Small"),
    ("DAv2 Base", "DepthAnythingV2_Base"),
    ("DAv2 Large", "DepthAnythingV2_Large"),
    ("DAv2 Metric (Winner)", "DepthAnythingV2_Metric_Outdoor"),
    ("MiDaS DPT", "MiDaS_DPT_Hybrid"),
    ("Shape-from-Shading", "Classical_ShapeFromShading"),
    ("Epipolar Stereo", "Classical_EpipolarStereo")
]

def main():
    print("[VisGen] Assembling high-resolution side-by-side comparative contact sheets...")
    
    for img_name in TEST_IMAGES:
        orig_path = glob.glob(f"datasets/QuickShare_2603162320/{img_name}.*")
        if not orig_path:
            continue
        orig_img_bgr = cv2.imread(orig_path[0])
        orig_img_rgb = cv2.cvtColor(orig_img_bgr, cv2.COLOR_BGR2RGB)
        
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.flatten()
        
        for idx, (title, model_key) in enumerate(MODELS):
            ax = axes[idx]
            if model_key == "orig":
                ax.imshow(orig_img_rgb)
                ax.set_title("Input Damage Image", fontsize=11, fontweight="bold", color="#1a252f")
            else:
                vis_path = COLOR_DIR / f"{img_name}_{model_key}_depth.png"
                if vis_path.exists():
                    vis_bgr = cv2.imread(str(vis_path))
                    vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
                    ax.imshow(vis_rgb)
                    
                    # Highlight winner
                    header_color = "#27ae60" if "Winner" in title else "#2c3e50"
                    ax.set_title(title, fontsize=11, fontweight="bold", color=header_color)
                else:
                    ax.text(0.5, 0.5, "N/A", ha='center', va='center', fontsize=14)
                    ax.set_title(title, fontsize=11, fontweight="bold")
                    
            ax.axis("off")
            
        plt.suptitle(f"M5 3D Depth Estimation Side-by-Side Model Comparison — {img_name}", fontsize=14, fontweight="bold", y=0.98)
        plt.tight_layout()
        
        out_path = CONTACT_SHEETS_DIR / f"{img_name}_models_comparison_grid.png"
        plt.savefig(out_path, dpi=250, bbox_inches="tight")
        plt.close()
        print(f"✓ Saved contact sheet: {out_path}")
        
    # Also generate a consolidated 5-row x 8-col master comparative summary figure
    print("[VisGen] Creating master 5-claim comparative matrix visual...")
    fig, axes = plt.subplots(len(TEST_IMAGES), len(MODELS), figsize=(24, 15))
    
    for row_idx, img_name in enumerate(TEST_IMAGES):
        orig_path = glob.glob(f"datasets/QuickShare_2603162320/{img_name}.*")
        if not orig_path:
            continue
        orig_img_bgr = cv2.imread(orig_path[0])
        orig_img_rgb = cv2.cvtColor(orig_img_bgr, cv2.COLOR_BGR2RGB)
        
        for col_idx, (title, model_key) in enumerate(MODELS):
            ax = axes[row_idx, col_idx]
            if model_key == "orig":
                ax.imshow(orig_img_rgb)
                if row_idx == 0:
                    ax.set_title("Input Image", fontsize=10, fontweight="bold")
            else:
                vis_path = COLOR_DIR / f"{img_name}_{model_key}_depth.png"
                if vis_path.exists():
                    vis_bgr = cv2.imread(str(vis_path))
                    vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
                    ax.imshow(vis_rgb)
                else:
                    ax.text(0.5, 0.5, "N/A", ha='center', va='center')
                if row_idx == 0:
                    ax.set_title(title, fontsize=10, fontweight="bold")
            
            if col_idx == 0:
                ax.set_ylabel(f"Claim #{row_idx+1}\n{img_name[:12]}", fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle("Master Visual Grid: M5 3D Depth Estimation Models across 5 Sample Damage Claims", fontsize=16, fontweight="bold")
    plt.tight_layout()
    master_path = CONTACT_SHEETS_DIR / "master_5_claims_models_matrix.png"
    plt.savefig(master_path, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved master grid matrix: {master_path}")

if __name__ == "__main__":
    main()
