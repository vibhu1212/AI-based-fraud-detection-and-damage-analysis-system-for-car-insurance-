"""
Evaluate the M1 fraud detector on a directory of images.

Default dataset:
  datasets/QuickShare_2603162320

Outputs:
  output/m1_evaluation/<run_name>/report.json
  output/m1_evaluation/<run_name>/summary.csv
"""
import argparse
import csv
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.services.fraud_detector import FraudDetector


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate M1 fraud detector on a folder of images.")
    parser.add_argument(
        "--input-dir",
        default=str(REPO_ROOT / "datasets" / "QuickShare_2603162320"),
        help="Directory containing input images.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "output" / "m1_evaluation"),
        help="Directory to write evaluation artifacts.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of images to evaluate.")
    parser.add_argument("--glob", default="*.jpg", help="Glob pattern for input images.")
    parser.add_argument("--label", default="no_obvious_digital_tampering", help="Default visual label for this run.")
    parser.add_argument("--run-name", default="", help="Optional subdirectory name for this evaluation run.")
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_root = Path(args.output_dir)
    run_name = args.run_name or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    output_dir = output_root / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(input_dir.glob(args.glob))
    if args.limit > 0:
        image_paths = image_paths[:args.limit]

    if not image_paths:
        raise SystemExit(f"No images found in {input_dir} matching {args.glob}")

    detector = FraudDetector()
    rows = []

    for image_path in image_paths:
        data = image_path.read_bytes()
        image = cv2.imread(str(image_path))
        if image is None:
            rows.append({
                "file": image_path.name,
                "status": "error",
                "error": "Could not decode image",
            })
            continue

        result = detector.analyze(image, data)
        rows.append({
            "file": image_path.name,
            "status": "ok",
            "visual_label": args.label,
            "prediction": result["fraud_type"],
            "fraud_score": result["fraud_score"],
            "method": result["method"],
            "evidence_quality": result["evidence_quality"],
            "ela_score": result["decision_factors"]["ela_score"],
            "metadata_risk": result["decision_factors"]["metadata_risk"],
            "anomalies": result["exif_anomalies"],
            "warnings": result["exif_warnings"],
        })

    ok_rows = [row for row in rows if row["status"] == "ok"]
    summary = {
        "run_name": run_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "images_evaluated": len(rows),
        "successful": len(ok_rows),
        "errors": len(rows) - len(ok_rows),
        "pred_none": sum(row["prediction"] == "none" for row in ok_rows),
        "pred_suspicious": sum(row["prediction"] == "suspicious" for row in ok_rows),
        "pred_high": sum(row["prediction"] == "high_probability_tampering" for row in ok_rows),
        "mean_score": round(statistics.mean(row["fraud_score"] for row in ok_rows), 3) if ok_rows else None,
        "median_score": round(statistics.median(row["fraud_score"] for row in ok_rows), 3) if ok_rows else None,
        "max_score": max(ok_rows, key=lambda row: row["fraud_score"]) if ok_rows else None,
    }

    with open(output_dir / "report.json", "w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "rows": rows}, handle, indent=2)

    with open(output_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "file", "status", "visual_label", "prediction", "fraud_score",
                "method", "evidence_quality", "ela_score", "metadata_risk",
                "anomalies", "warnings", "error",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **row,
                "anomalies": "|".join(row.get("anomalies", [])),
                "warnings": "|".join(row.get("warnings", [])),
            })

    print(json.dumps(summary, indent=2))
    print(output_dir)


if __name__ == "__main__":
    main()
