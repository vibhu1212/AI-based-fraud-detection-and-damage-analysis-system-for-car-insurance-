#!/usr/bin/env python3
"""
Plot Benchmark Results for Module 5: 3D Damage Depth Estimation
Generates comparative figures for Latency, VRAM Usage, and Model Efficiency.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "output" / "m5_depth_benchmark"
JSON_PATH = OUTPUT_DIR / "benchmark_results.json"

def main():
    if not JSON_PATH.exists():
        print(f"Error: {JSON_PATH} does not exist.")
        return

    with open(JSON_PATH, "r") as f:
        data = json.load(f)

    models = []
    latencies = []
    vrams = []
    confidences = []
    is_metrics = []

    for name, metrics in data.items():
        if metrics.get("status") == "failed":
            continue
        models.append(name.replace("DepthAnythingV2_", "DAv2-").replace("Classical_", "CV-"))
        latencies.append(metrics.get("avg_inference_time_ms", 0.0))
        vrams.append(metrics.get("avg_vram_mb", 0.0))
        confidences.append(metrics.get("avg_confidence", 0.0) * 100.0)
        is_metrics.append(metrics.get("is_metric", False))

    plt.style.use("seaborn-v0_8-darkgrid" if "seaborn-v0_8-darkgrid" in plt.style.available else "default")
    
    # 1. Latency & VRAM Dual Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = ["#2ecc71" if is_m else "#3498db" for is_m in is_metrics]
    
    # Latency Bar Plot
    bars1 = ax1.bar(models, latencies, color=colors, edgecolor="black", alpha=0.85)
    ax1.set_ylabel("Inference Latency (ms)", fontsize=11, fontweight="bold")
    ax1.set_title("M5 Candidate Model Latency (Lower is Better)", fontsize=12, fontweight="bold")
    ax1.tick_params(axis='x', rotation=30)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 10, f"{yval:.1f} ms", ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # VRAM Bar Plot
    bars2 = ax2.bar(models, vrams, color="#e74c3c", edgecolor="black", alpha=0.85)
    ax2.set_ylabel("Peak VRAM Usage (MB)", fontsize=11, fontweight="bold")
    ax2.set_title("M5 Candidate Model VRAM Footprint", fontsize=12, fontweight="bold")
    ax2.tick_params(axis='x', rotation=30)
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 20, f"{yval:.1f} MB", ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plot_path1 = OUTPUT_DIR / "m5_latency_vram_benchmark.png"
    plt.savefig(plot_path1, dpi=300)
    plt.close()
    print(f"Saved benchmark figure to {plot_path1}")

    # 2. Latency vs Confidence Trade-off Scatter Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, model in enumerate(models):
        marker = "o" if is_metrics[i] else "s"
        color = "#2ecc71" if is_metrics[i] else "#e67e22"
        ax.scatter(latencies[i], confidences[i], s=vrams[i]*0.8, color=color, alpha=0.7, edgecolors="black", linewidth=1.5)
        ax.annotate(model, (latencies[i]+15, confidences[i]), fontsize=10, fontweight="bold")

    ax.set_xlabel("Inference Latency (ms)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Structural Severity Confidence (%)", fontsize=11, fontweight="bold")
    ax.set_title("M5 Trade-off: Latency vs Confidence (Bubble Size = VRAM)", fontsize=12, fontweight="bold")
    
    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Metric Depth Model', markerfacecolor='#2ecc71', markersize=10),
        Line2D([0], [0], marker='s', color='w', label='Relative Depth Model', markerfacecolor='#e67e22', markersize=10)
    ]
    ax.legend(handles=legend_elements, loc="lower right")

    plt.tight_layout()
    plot_path2 = OUTPUT_DIR / "m5_depth_model_tradeoff.png"
    plt.savefig(plot_path2, dpi=300)
    plt.close()
    print(f"Saved tradeoff figure to {plot_path2}")

if __name__ == "__main__":
    main()
