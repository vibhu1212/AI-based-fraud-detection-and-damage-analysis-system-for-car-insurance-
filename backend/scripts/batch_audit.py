"""
Comprehensive batch audit of the AI pipeline against all QuickShare images.
Phase 4 of the deep technical audit requested by the user.

Runs M0 (QualityGate), M2 (VehicleClassifier), M3 (PartSegmenter),
M4 (DamageAnalyzer), M6 (CostEstimator) on every image in QuickShare.

Produces:
  - output/batch_audit/<image>_result.json  (per-image)
  - output/batch_audit/batch_summary.csv    (aggregate)
  - Printed statistics to stdout
"""
import sys
import json
import csv
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

# ── path setup ───────────────────────────────────────────────────────────────
BACKEND    = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND))

QUICKSHARE = Path(__file__).parent.parent.parent / "datasets" / "QuickShare_2603162320"
OUTPUT_DIR = Path(__file__).parent.parent.parent / "output" / "batch_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── service imports ──────────────────────────────────────────────────────────
from app.services.quality_gate_enhanced     import EnhancedQualityGateValidator
from app.services.vehicle_classifier        import VehicleClassifier
from app.services.part_segmenter            import PartSegmenter
from app.services.damage_analyzer_enhanced  import DamageAnalyzerEnhanced
from app.services.cost_estimator_v3         import CostEstimatorV3


def image_stats(img: np.ndarray) -> dict:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur  = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    h, w = img.shape[:2]
    return {
        "width": w, "height": h,
        "blur": round(blur, 1),
        "brightness": round(float(np.mean(gray)), 1),
    }


def run_pipeline(img_path: Path, gate, classifier, segmenter, analyzer, estimator):
    img = cv2.imread(str(img_path))
    if img is None:
        return {"filename": img_path.name, "error": "Cannot read image"}

    t0 = time.time()
    result = {"filename": img_path.name, "image_stats": image_stats(img)}

    # ── M0: Quality Gate ─────────────────────────────────────────────────────
    try:
        qg = gate.validate_photo(img)
        result["M0_quality"] = {
            "passed":          qg.get("passed", True),
            "blur_score":      round(qg.get("blur_score", 0), 1),
            "exposure_score":  round(qg.get("exposure_score", 0), 1),
            "failure_reasons": qg.get("failure_reasons", []),
        }
    except Exception as e:
        result["M0_quality"] = {"passed": True, "error": str(e)}

    # ── M2: Vehicle Classifier ───────────────────────────────────────────────
    vehicle_type = "CAR"
    try:
        vc = classifier.classify(str(img_path))
        if vc:
            vehicle_type = vc.get("vehicle_type", "CAR")
            result["M2_vehicle"] = {
                "type":       vehicle_type,
                "confidence": round(vc.get("confidence", 0), 3),
                "make":       vc.get("make", "unknown"),
                "model":      vc.get("model", ""),
            }
        else:
            result["M2_vehicle"] = {"type": "CAR", "confidence": 0.0, "note": "No detection"}
    except Exception as e:
        result["M2_vehicle"] = {"type": "CAR", "error": str(e)}

    # ── M3: Part Segmenter ───────────────────────────────────────────────────
    parts = []
    try:
        seg_out = segmenter.segment(img)
        # segment() may return a dict or a list depending on version
        if isinstance(seg_out, dict):
            parts = seg_out.get("parts", [])
        else:
            parts = seg_out or []
        result["M3_parts"] = {
            "count": len(parts),
            "view":  parts[0].get("view", "?") if parts else "?",
            "names": [p["name"] for p in parts[:10]],
        }
    except Exception as e:
        result["M3_parts"] = {"count": 0, "error": str(e)}

    # ── M4: Damage Analysis ──────────────────────────────────────────────────
    damages, severity = [], {}
    try:
        damage_out = analyzer.analyze(img, parts)
        damages  = damage_out.get("damages", [])
        severity = damage_out.get("severity", {})
        result["M4_damage"] = {
            "damage_count":   len(damages),
            "severity_level": severity.get("severity_level", "none"),
            "severity_score": round(severity.get("severity_score", 0), 3),
            "damage_types":   list({d.get("damage_type", "?") for d in damages}),
            "parts_hit":      list({d.get("part", "?") for d in damages}),
            "avg_confidence": round(
                sum(d.get("confidence", 0) for d in damages) / max(len(damages), 1), 3
            ),
            "model_used":     damage_out.get("model_used", "unknown"),
            "damages_detail": [
                {
                    "type": d.get("damage_type"),
                    "part": d.get("part"),
                    "conf": round(d.get("confidence", 0), 3),
                    "area_pct": round(d.get("area_percentage", 0), 2),
                }
                for d in damages[:6]
            ],
        }
    except Exception as e:
        result["M4_damage"] = {"damage_count": 0, "severity_level": "none",
                                "severity_score": 0, "error": str(e)}

    # ── M6: Cost Estimation ──────────────────────────────────────────────────
    try:
        cost_out = estimator.estimate_with_severity(vehicle_type, damages, severity)
        result["M6_cost"] = {
            "total_cost":          round(cost_out.get("adjusted_total",
                                                       cost_out.get("total_cost", 0)), 2),
            "severity_markup_pct": cost_out.get("severity_markup_percent", 0),
            "confidence_level":    cost_out.get("confidence_level", "?"),
            "damage_count":        cost_out.get("damage_count", 0),
        }
    except Exception as e:
        result["M6_cost"] = {"total_cost": 0, "error": str(e)}

    result["processing_ms"] = round((time.time() - t0) * 1000, 1)
    return result


def main():
    images = sorted(QUICKSHARE.glob("*.jpg"))
    if not images:
        print(f"[ERROR] No images found in {QUICKSHARE}")
        sys.exit(1)

    print(f"Found {len(images)} images. Initialising services …")
    t_init = time.time()

    gate       = EnhancedQualityGateValidator()
    classifier = VehicleClassifier()
    segmenter  = PartSegmenter()
    analyzer   = DamageAnalyzerEnhanced()
    estimator  = CostEstimatorV3()

    print(f"Services ready in {time.time() - t_init:.1f}s\n")

    all_results = []
    zero_det_names = []

    for i, img_path in enumerate(images, 1):
        print(f"[{i:02d}/{len(images)}] {img_path.name} …", end=" ", flush=True)
        try:
            res = run_pipeline(img_path, gate, classifier, segmenter, analyzer, estimator)
            all_results.append(res)

            d    = res.get("M4_damage", {})
            c    = res.get("M6_cost",   {})
            view = res.get("M3_parts",  {}).get("view", "?")
            sev  = d.get("severity_level", "?")
            dmg  = d.get("damage_count",   0)
            cost = c.get("total_cost",     0)
            ms   = res.get("processing_ms", 0)
            model= d.get("model_used", "?")

            print(f"view={view} dmg={dmg} sev={sev} cost=₹{cost:,.0f} model={model} ({ms:.0f}ms)")

            if dmg == 0:
                zero_det_names.append(img_path.name)

            out_file = OUTPUT_DIR / f"{img_path.stem}_result.json"
            with open(out_file, "w") as f:
                json.dump(res, f, indent=2, default=str)

        except Exception as e:
            print(f"FAILED: {e}")
            traceback.print_exc()
            all_results.append({"filename": img_path.name, "error": str(e)})

    # ── CSV summary ───────────────────────────────────────────────────────────
    csv_path = OUTPUT_DIR / "batch_summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename", "view", "quality_pass", "vehicle_type",
            "damage_count", "severity_level", "severity_score",
            "damage_types", "parts_hit", "total_cost_inr",
            "avg_confidence", "model_used", "processing_ms", "errors"
        ])
        for r in all_results:
            writer.writerow([
                r.get("filename", ""),
                r.get("M3_parts", {}).get("view", "?"),
                r.get("M0_quality", {}).get("passed", "?"),
                r.get("M2_vehicle", {}).get("type", "?"),
                r.get("M4_damage", {}).get("damage_count", 0),
                r.get("M4_damage", {}).get("severity_level", "?"),
                r.get("M4_damage", {}).get("severity_score", 0),
                "|".join(r.get("M4_damage", {}).get("damage_types", [])),
                "|".join(r.get("M4_damage", {}).get("parts_hit", [])),
                r.get("M6_cost", {}).get("total_cost", 0),
                r.get("M4_damage", {}).get("avg_confidence", 0),
                r.get("M4_damage", {}).get("model_used", "?"),
                r.get("processing_ms", 0),
                r.get("error", "") or r.get("M4_damage", {}).get("error", ""),
            ])

    # ── Print summary stats ───────────────────────────────────────────────────
    ok = [r for r in all_results if "error" not in r]
    print(f"\n{'='*65}")
    print(f"BATCH COMPLETE  {len(all_results)} images | {len(ok)} succeeded | {len(all_results)-len(ok)} failed")
    print(f"{'='*65}")

    if ok:
        total_dmg  = sum(r.get("M4_damage", {}).get("damage_count", 0) for r in ok)
        zero_cnt   = sum(1 for r in ok if r.get("M4_damage", {}).get("damage_count", 0) == 0)
        costs      = [r.get("M6_cost", {}).get("total_cost", 0) for r in ok]
        non_zero_costs = [c for c in costs if c > 0]

        sev_dist: dict = {}
        for r in ok:
            s = r.get("M4_damage", {}).get("severity_level", "none")
            sev_dist[s] = sev_dist.get(s, 0) + 1

        view_dist: dict = {}
        for r in ok:
            v = r.get("M3_parts", {}).get("view", "?")
            view_dist[v] = view_dist.get(v, 0) + 1

        model_dist: dict = {}
        for r in ok:
            m = r.get("M4_damage", {}).get("model_used", "?")
            model_dist[m] = model_dist.get(m, 0) + 1

        print(f"Total damages detected        : {total_dmg}")
        print(f"Images with ZERO detection    : {zero_cnt}/{len(ok)}  ({100*zero_cnt/max(len(ok),1):.0f}%)")
        print(f"Avg cost (all images)         : ₹{sum(costs)/max(len(costs),1):,.0f}")
        print(f"Avg cost (damaged only)       : ₹{sum(non_zero_costs)/max(len(non_zero_costs),1):,.0f}")
        print(f"Severity distribution         : {sev_dist}")
        print(f"View direction distribution   : {view_dist}")
        print(f"Model used distribution       : {model_dist}")
        print(f"\nZero-detection images:")
        for n in zero_det_names:
            print(f"  ✗ {n}")

    print(f"\nResults → {OUTPUT_DIR}")
    print(f"CSV     → {csv_path}")


if __name__ == "__main__":
    main()
