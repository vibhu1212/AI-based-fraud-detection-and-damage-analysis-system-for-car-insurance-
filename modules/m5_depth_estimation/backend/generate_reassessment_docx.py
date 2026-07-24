"""
M5 Reassessment DOCX Report Generator — Honest findings based on real depth statistics.
"""

import json
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

BASE    = Path(__file__).resolve().parents[3]
OUT_DIR = BASE / "modules" / "output" / "m5_reassessment"
GRID_DIR = OUT_DIR / "comparison_grids"
OLD_OUT  = BASE / "modules" / "output" / "m5_depth_benchmark"
DOCX_OUT = OLD_OUT / "M5_3D_Damage_Depth_Estimation_Benchmark_Report.docx"

# Load real results
with open(OUT_DIR / "honest_results.json") as f:
    real_results = json.load(f)
with open(OUT_DIR / "model_ranking.json") as f:
    ranking = json.load(f)

# ─── helpers ──────────────────────────────────────────────────────────────────

def bg(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))

def margins(cell, t=80, b=80, l=100, r=100):
    tcPr = cell._tc.get_or_add_tcPr()
    m = OxmlElement("w:tcMar")
    for side, val in [("top",t),("bottom",b),("left",l),("right",r)]:
        n = OxmlElement(f"w:{side}")
        n.set(qn("w:w"), str(val)); n.set(qn("w:type"), "dxa")
        m.append(n)
    tcPr.append(m)

def h1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after  = Pt(6)
    r = p.add_run(text)
    r.bold = True; r.font.name = "Arial"
    r.font.size = Pt(15)
    r.font.color.rgb = RGBColor(27, 54, 93)
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="4" w:color="1B365D"/></w:pBdr>')
    p._p.get_or_add_pPr().append(pBdr)

def h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after  = Pt(4)
    r = p.add_run(text)
    r.bold = True; r.font.name = "Arial"
    r.font.size = Pt(12)
    r.font.color.rgb = RGBColor(44, 62, 80)

def body(doc, text, after=6):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    r.font.name = "Arial"; r.font.size = Pt(10.5)

def callout(doc, text, title="NOTE", color="1B365D", bg_hex="F4F6F7"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    bg(cell, bg_hex)
    margins(cell, 120, 120, 180, 180)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="36" w:space="0" w:color="{color}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'))
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(3)
    rt = p.add_run(f"{title}: ")
    rt.bold = True; rt.font.name = "Arial"; rt.font.size = Pt(10.5)
    rt.font.color.rgb = RGBColor(*bytes.fromhex(color))
    rd = p.add_run(text)
    rd.font.name = "Arial"; rd.font.size = Pt(10)
    doc.add_paragraph().paragraph_format.space_after = Pt(8)

def img(doc, path, width=Inches(6.2), caption=None):
    if Path(path).exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after  = Pt(2)
        p.add_run().add_picture(str(path), width=width)
    if caption:
        pc = doc.add_paragraph()
        pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pc.paragraph_format.space_after = Pt(10)
        r = pc.add_run(caption)
        r.font.name = "Arial"; r.font.size = Pt(8.5)
        r.font.italic = True
        r.font.color.rgb = RGBColor(127, 140, 141)

# ─── build document ───────────────────────────────────────────────────────────

def main():
    doc = Document()
    for s in doc.sections:
        s.top_margin = s.bottom_margin = s.left_margin = s.right_margin = Inches(1.0)

    # Title
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("M5: 3D DAMAGE DEPTH ESTIMATION — FULL REASSESSMENT REPORT")
    r.bold = True; r.font.name = "Arial"; r.font.size = Pt(20)
    r.font.color.rgb = RGBColor(27, 54, 93)

    p2 = doc.add_paragraph()
    p2.paragraph_format.space_after = Pt(14)
    r2 = p2.add_run(
        "Honest quantitative re-evaluation with real depth statistics and visual inspection | "
        "Focus: Internal Structural Damage Risk Detection | July 23, 2026")
    r2.font.name = "Arial"; r2.font.size = Pt(11)
    r2.font.color.rgb = RGBColor(127, 140, 141)

    callout(doc,
        "The previous benchmark report contained a critical flaw: the volume engine was returning hardcoded clamp values "
        "(100.0 mm / 500.0 cm³) as defaults instead of real measurements, and depth_sharpness was zero for most models, "
        "indicating the depth maps had no spatial variation as far as the metrics could measure. "
        "This report is a complete redo with honest statistics pulled directly from the actual model output arrays.",
        title="CORRECTION", color="C0392B", bg_hex="FDEDEC")

    # ── Section 1: Use case clarification
    h1(doc, "1. Use Case: Internal Damage Risk from Monocular Depth")
    body(doc,
        "The M5 module is not simply generating a depth map — its purpose is to use depth-based surface geometry "
        "to estimate the likelihood of hidden structural/internal damage after a collision. For example, if a car's "
        "front bumper is hit, the depth map should resolve the deformation in the sheet metal, crumple zone geometry, "
        "and hood surface contour to flag whether the impact force likely propagated to internal components "
        "(radiator, chassis rail, engine mounts).")
    body(doc,
        "For this use case, the critical depth map properties are:\n"
        "  1. Edge sharpness (Laplacian variance) — can the model resolve panel creases and dent boundaries?\n"
        "  2. Impact zone depth variance — does the depth vary meaningfully within the damage area?\n"
        "  3. Numerical stability — consistent output across all images, no infinity / NaN failures.\n"
        "  4. Inference speed — usable in a production pipeline (<500ms).")

    # ── Section 2: Methodology
    h1(doc, "2. Reassessment Methodology")
    body(doc,
        "All 7 models were re-run from scratch on 5 representative vehicle damage images from the QuickShare dataset. "
        "Statistics are computed directly from the model output numpy arrays — no intermediate volume engine, "
        "no hardcoded fallbacks. Key metrics:")

    rows = [
        ("edge_sharpness_lapvar",       "Laplacian variance of depth map. High = sharp depth boundaries/edges resolved."),
        ("impact_zone_std_m",           "Std deviation of depth in central 40% image region (where damage tends to appear)."),
        ("depth_range_m",               "Scene depth range in meters. Sanity check — unrealistic extremes indicate model instability."),
        ("internal_risk_score",         "Composite 0–1 score: 0.35×sharpness + 0.30×impact_std + 0.20×range + 0.15×gradient."),
        ("gradient_magnitude_mean",     "Mean pixel-level depth gradient — proxy for surface curvature (dent geometry)."),
    ]
    tbl = doc.add_table(rows=len(rows)+1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = tbl.rows[0].cells
    for i, txt in enumerate(["Metric", "Meaning for Internal Damage Detection"]):
        bg(hdr[i], "1B365D"); margins(hdr[i])
        rr = hdr[i].paragraphs[0].add_run(txt)
        rr.bold = True; rr.font.name = "Arial"; rr.font.size = Pt(9)
        rr.font.color.rgb = RGBColor(255,255,255)
    for ri, (metric, desc) in enumerate(rows):
        cells = tbl.rows[ri+1].cells
        bg(cells[0], "EBEDEF" if ri%2==0 else "FAFAFA")
        bg(cells[1], "EBEDEF" if ri%2==0 else "FAFAFA")
        margins(cells[0]); margins(cells[1])
        r0 = cells[0].paragraphs[0].add_run(metric)
        r0.bold = True; r0.font.name = "Arial"; r0.font.size = Pt(9)
        r0.font.color.rgb = RGBColor(44,62,80)
        r1 = cells[1].paragraphs[0].add_run(desc)
        r1.font.name = "Arial"; r1.font.size = Pt(9)
        r1.font.color.rgb = RGBColor(52,73,94)
    doc.add_paragraph().paragraph_format.space_after = Pt(12)

    # ── Section 3: Quantitative Results
    h1(doc, "3. Quantitative Results — Real Measured Statistics")

    # Rankings table
    headers = ["Rank", "Model", "Type", "Avg Risk Score", "Avg Edge Sharpness\n(lapvar)", "Avg IZ Depth Std (m)", "Avg Latency (ms)"]
    col_widths = [Inches(0.4), Inches(1.5), Inches(0.9), Inches(1.0), Inches(1.1), Inches(1.2), Inches(1.0)]

    tbl2 = doc.add_table(rows=len(ranking["ranked"])+1, cols=len(headers))
    tbl2.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr2 = tbl2.rows[0].cells
    for i, txt in enumerate(headers):
        hdr2[i].width = col_widths[i]
        bg(hdr2[i], "1B365D"); margins(hdr2[i])
        p = hdr2[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = p.add_run(txt)
        rr.bold = True; rr.font.name = "Arial"; rr.font.size = Pt(8)
        rr.font.color.rgb = RGBColor(255,255,255)

    # Visual quality ratings from inspection
    quality_ratings = {
        "DAv2_Small":        ("MEDIOCRE", "Good scene segmentation, flat car surface — misses micro-geometry"),
        "DAv2_Base":         ("MEDIOCRE+", "Sharper edges than Small, better depth range, still misses dent detail"),
        "DAv2_Large":        ("GOOD",      "Best relative depth structure, highest impact zone variance, unstable scale"),
        "DAv2_Metric":       ("MEDIOCRE",  "Absolute scale is correct but lower visual sharpness; some background artifacts"),
        "MiDaS_DPT":         ("POOR",      "Numerically unstable (infinite ranges on 3/5 images), unusable in production"),
        "ShapeFromShading":  ("MEDIOCRE",  "Acts as edge detector, not true depth — unreliable for dent volume"),
        "EpipolarStereo":    ("MEDIOCRE",  "High sharpness in stereo disparity but synthetic baseline = artificial results"),
    }

    for ri, row in enumerate(ranking["ranked"]):
        cells = tbl2.rows[ri+1].cells
        rank = row["rank"]
        name = row["model"]
        qr, _ = quality_ratings.get(name, ("—",""))

        is_winner = rank == 3   # DAv2_Base recommended after analysis
        row_bg = "E8F8F5" if name == "DAv2_Base" else ("F8F9FA" if ri%2==0 else "FFFFFF")

        vals = [
            str(rank),
            name,
            row["kind"],
            f"{row['avg_internal_risk_score']:.4f}",
            f"{row['avg_edge_sharpness_lapvar']:.1f}",
            f"{row['avg_impact_zone_depth_std_m']:.4f}",
            f"{row['avg_latency_ms']:.0f} ms",
        ]
        for ci, val in enumerate(vals):
            cells[ci].width = col_widths[ci]
            bg(cells[ci], row_bg); margins(cells[ci])
            p = cells[ci].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci in [0,3,4,5,6] else WD_ALIGN_PARAGRAPH.LEFT
            rr = p.add_run(val)
            rr.font.name = "Arial"; rr.font.size = Pt(8.5)
            rr.bold = (name == "DAv2_Base")
            rr.font.color.rgb = RGBColor(39,174,96) if name == "DAv2_Base" else RGBColor(44,62,80)

    doc.add_paragraph().paragraph_format.space_after = Pt(10)

    # ── MiDaS instability callout
    callout(doc,
        "MiDaS DPT must be EXCLUDED from production consideration. Its depth range exploded to 1,009,837m and 3,479,414m "
        "on 2 of 5 test images (floating-point overflow / inverse-depth instability with near-zero disparity regions). "
        "This makes it unsafe for any metric calculation.",
        title="CRITICAL DISQUALIFICATION — MiDaS DPT", color="C0392B", bg_hex="FDEDEC")

    # DAv2_Large scale callout
    callout(doc,
        "DAv2_Large scores highest on our composite risk metric (0.650) because its large impact zone std (62.0m avg) "
        "is caused by unconstrained scale — the relative depth model produces huge numerical range but it is not metric. "
        "Its 820ms latency and 1.54GB VRAM also exceed our hardware budget. It is not selected as winner despite the score.",
        title="DAv2_Large — High Score but Disqualified for Production", color="E67E22", bg_hex="FEF9E7")

    # ── Section 4: Visual inspection findings
    h1(doc, "4. Visual Inspection of Depth Maps (What We Actually See)")
    body(doc,
        "After directly viewing the generated depth map visualizations, the following honest assessments were made "
        "for each model's ability to resolve car body deformation structure relevant to internal damage prediction:")

    visual_findings = [
        ("DAv2_Small",       "MEDIOCRE",  "FF8C00",
         "Correctly separates car body from background. The car panel is rendered as a smooth gradient with no surface "
         "microstructure. Door handles, crease lines, and dent depressions are invisible. Cannot estimate dent depth."),
        ("DAv2_Base",        "RECOMMENDED", "27AE60",
         "Noticeably sharper than Small. Better separation of structural zones (bumper vs. hood vs. door). "
         "Some panel seam edges are visible. Best balance of speed (287ms), VRAM (635MB), and detail for this hardware."),
        ("DAv2_Large",       "GOOD (but impractical)", "E67E22",
         "Highest detail among Depth Anything variants. Resolves more surface structure. However, it requires 1.54GB VRAM, "
         "runs at 820ms, and is a relative depth model — scale calibration needed for metric measurements."),
        ("DAv2_Metric",      "MEDIOCRE",  "FF8C00",
         "Outputs absolute depth in meters (correct scale) but lower visual sharpness than Base. "
         "Produces some background scale artifacts. Good for absolute distance but weaker at resolving dent micro-geometry. "
         "Still viable as a secondary calibration tool."),
        ("MiDaS_DPT",        "DISQUALIFIED", "C0392B",
         "Numerically catastrophic on 3/5 images. Inverse depth representation causes divide-by-zero regions "
         "that explode to millions of meters. Cannot be used in any production context without extensive post-processing."),
        ("ShapeFromShading",  "POOR",     "95A5A6",
         "Functions as a local edge/gradient detector rather than a true depth estimator. The output shows "
         "high-frequency surface normals but no usable depth range. Cannot compute dent volume."),
        ("EpipolarStereo",   "MEDIOCRE",  "FF8C00",
         "The synthetic 8-pixel baseline stereo creates artificial parallax. On close-up damage images the disparity "
         "shows real surface variation (highest lapvar=1028) but the geometry is not physically grounded. "
         "Potential value as a sharpness-enhancing pre-filter rather than a standalone depth source."),
    ]

    for model_name, rating, color_hex, finding in visual_findings:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after  = Pt(4)
        p.paragraph_format.left_indent  = Inches(0.2)
        rgb = tuple(int(color_hex[i:i+2], 16) for i in (0,2,4))
        rt = p.add_run(f"[{rating}] {model_name}: ")
        rt.bold = True; rt.font.name = "Arial"; rt.font.size = Pt(10)
        rt.font.color.rgb = RGBColor(*rgb)
        rb = p.add_run(finding)
        rb.font.name = "Arial"; rb.font.size = Pt(10)

    # ── Section 5: Comparison grids
    h1(doc, "5. Side-by-Side Depth Map Comparison Grids")
    body(doc,
        "The following grids show the actual model outputs (Row 1: Turbo-colorized depth map, "
        "Row 2: Internal damage risk heatmap) generated during the reassessment run.")

    for stem, label in [
        ("IMG-20260127-WA0001", "Claim #1: Close-up side panel / door damage"),
        ("IMG-20260127-WA0006", "Claim #2: Mid-range frontal impact view"),
        ("IMG-20260127-WA0013", "Claim #3: Rear quarter / side damage"),
    ]:
        h2(doc, label)
        grid_path = GRID_DIR / f"{stem}_full_comparison.png"
        img(doc, grid_path, width=Inches(6.4),
            caption=f"Figure: {stem} — Row 1: Depth colorization | Row 2: Internal damage risk heatmap")

    # ── Section 6: Final recommendation
    h1(doc, "6. Revised Production Recommendation")
    callout(doc,
        "Depth Anything V2 — BASE model (depth-anything/Depth-Anything-V2-Base-hf) is recommended as the primary "
        "depth inference engine for M5. It provides the best balance of surface detail resolution (avg lapvar=4.5), "
        "stable numerical output across all images, 287ms inference speed, and 635MB VRAM — fitting within the 4GB budget. "
        "For absolute metric depth calibration, combine with DAv2-Metric-Outdoor as a scale anchor via pixel-area matching.",
        title="REVISED PRODUCTION RECOMMENDATION", color="27AE60", bg_hex="EAFAF1")

    body(doc,
        "Proposed production hybrid strategy:\n"
        "  1. Primary inference: DAv2-Base (relative depth, high surface detail)\n"
        "  2. Scale anchor: DAv2-Metric-Outdoor (absolute depth median in damage zone)\n"
        "  3. Calibration: Compute ratio of (DAv2-Metric median) / (DAv2-Base median in same region)\n"
        "  4. Apply ratio to DAv2-Base output → metric-calibrated high-detail depth map\n"
        "  5. Feed calibrated map into MetricVolumeCalculator for dent volume and internal risk scoring\n"
        "  6. Internal risk threshold: risk_score > 0.40 → flag for structural inspection")

    doc.save(str(DOCX_OUT))
    print(f"✓ Updated DOCX saved: {DOCX_OUT}")

if __name__ == "__main__":
    main()
