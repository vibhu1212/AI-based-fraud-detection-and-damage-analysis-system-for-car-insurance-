"""Data-contract and configuration tests.

These pin down the class lists and tunable constants that the paper and the
downstream modules (M4 damage, M6 cost, M7 report) depend on, so that a future
retrain cannot silently change them.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

# Legacy owned-data class aliases retained by the M4 service. The active interim
# demo checkpoint exposes its separate six-class taxonomy from checkpoint.names.
EXPECTED_DAMAGE_CLASSES = [
    "broken-part",
    "dent",
    "light-damage",
    "major-damage",
    "paint-damage",
    "scratch",
    "windscreen-damage",
    "surface-damage",
]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_m4_legacy_damage_aliases_are_unique(repo_root):
    from app.services.damage_analyzer_enhanced import DAMAGE_CLASSES

    assert list(DAMAGE_CLASSES) == EXPECTED_DAMAGE_CLASSES
    assert len(DAMAGE_CLASSES) == 8


def test_coco_converter_agrees_with_m4_class_list(repo_root):
    """The legacy converter's source taxonomy stays explicit and stable."""
    src = _read(repo_root / "backend/scripts/convert_coco_to_yolo_seg.py")
    # This converter writes the original seven-class dataset view. The service
    # also retains surface-damage as a legacy alias; the interim demo uses its
    # checkpoint-native six-class names and does not consume this converter.
    for name in EXPECTED_DAMAGE_CLASSES[:7]:
        assert name in src, f"convert_coco_to_yolo_seg.py does not emit {name}"
    assert "nc: 7" in src


def test_m3_unified_class_list_has_40_entries(repo_root):
    """O4 of the paper: 40 IRDAI-aligned part classes. Read the literal with
    ``ast`` so the test does not execute the training script.

    Scope note (T-01, 2026-10-02): this pins the *legacy* builder
    ``prepare_m3_datasets.py`` and the paper's O4 wording as they stand today.
    The dataset actually trained on is built by ``prepare_m3_roboflow.py``,
    whose label space is the 35 part classes — see
    ``test_m3_dataset_contract.py``. Paper wording is revised in a later pass,
    after v3 training completes.
    """
    src = _read(repo_root / "backend/scripts/prepare_m3_datasets.py")
    tree = ast.parse(src)
    unified = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "UNIFIED_CLASSES":
                    unified = ast.literal_eval(node.value)
    assert unified is not None, "UNIFIED_CLASSES not found"
    assert len(unified) == 40, f"expected 40 IRDAI part classes, got {len(unified)}"
    assert len(set(unified)) == 40, "duplicate class names in UNIFIED_CLASSES"
    # The five damage labels that live inside the part taxonomy must survive
    # harmonisation (owner rule: IRDAI classes are never dropped).
    for damage_label in ["Damage Crack", "Damage Dent", "Damage Missing", "Damage Scratch", "Damage Shatter"]:
        assert damage_label in unified, f"{damage_label} must not be removed"


def test_m0_masking_thresholds_match_documented_values(repo_root):
    from app.services import pii_masker

    assert pii_masker.FACE_CONFIDENCE == pytest.approx(0.20)
    assert pii_masker.PLATE_CONFIDENCE == pytest.approx(0.08)
    assert pii_masker.DAMAGE_CONFIDENCE == pytest.approx(0.25)
    assert pii_masker.PLATE_IMGSZ == 1280
    assert tuple(pii_masker.BLUR_KERNEL) == (99, 99)
    assert pii_masker.DAMAGE_OVERLAP_THRESHOLD == pytest.approx(0.25)


def test_fraud_heuristic_formula_constants(repo_root):
    """Sec. 4.6 of the paper: score = 0.05 + 0.45*ela + 0.50*metadata_risk."""
    src = _read(repo_root / "modules/m1_fraud/service.py")
    assert "0.05 + (0.45 * ela_score)" in src
    assert "0.50 * metadata_risk" in src


def test_cost_database_loads_and_carries_documented_gst(repo_root):
    db = json.loads(_read(repo_root / "data/repair_costs_inr.json"))
    assert db["metadata"]["gst_rate_parts"] == 28
    assert db["metadata"]["gst_rate_labor"] == 18
    assert db["metadata"]["currency"] == "INR"
    assert "damage_costs" in db and "irda_depreciation_schedule" in db


def test_cost_engine_base_costs_exist(repo_root):
    """The literals the costing section quotes must at least exist in code."""
    src = _read(repo_root / "modules/m6_cost/service.py")
    for line in ['"dent":         8000', '"scratch":      5000', '"crack":       12000',
                 '"shatter":     22000', '"deformation": 25000']:
        assert line in src, f"missing base cost literal {line}"


def test_m3_model_path_is_configurable(repo_root):
    from app.config import settings

    assert getattr(settings, "M3_MODEL_PATH", None), "M3 model path must be configurable"


def test_quickshare_sample_gallery_still_present(repo_root):
    """Validate the optional gallery when separately installed or provisioned."""
    sample_dir = repo_root / "datasets/QuickShare_2603162320"
    if not sample_dir.is_dir():
        pytest.skip("optional QuickShare gallery is not present in a source-only checkout")
    images = list(sample_dir.glob("*.jpg"))
    assert len(images) >= 90, f"expected ~99 sample images, found {len(images)}"
