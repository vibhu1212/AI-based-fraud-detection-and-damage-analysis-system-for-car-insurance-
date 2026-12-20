"""M4 retraining integration tests (Phase 11).

Covers the two changes this programme makes to the M4 loader, plus the dataset
contract they rely on:

  * **A-05** — class ids must be resolved through the checkpoint's own
    ``names``, never positionally through ``DAMAGE_CLASSES``. The new dataset's
    order differs from the module's, so positional mapping silently renames
    detections (``Crumpled`` at export index 1 would be read as ``dent``).
  * **checkpoint precedence** — the explicitly named interim demo alias is
    preferred while the corrected owned-data dataset is being prepared.
  * **dataset separation** — the interim model's native class names are
    exposed from its checkpoint, while the prepared training dataset retains
    its own declared taxonomy until that dataset is corrected and selected.

Run: ``cd backend && python -m pytest tests/test_m4_retrain_integration.py -q``
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
PREPARED = BACKEND_DIR / "datasets" / "prepared" / "m4_damage_seg"
RAW_AUDIT = BACKEND_DIR / "datasets" / "m4_audit" / "audit_report.json"

from app.services import damage_analyzer_enhanced as svc  # noqa: E402


# ── A-05: class resolution by name ──────────────────────────────────────────
class _FakeMasks:
    data = None
    xy = None


class _FakeResult:
    """Just enough of an ultralytics Results object for ``_seg_class_name``."""

    def __init__(self, names):
        self.names = names


def _analyzer():
    return svc.DamageAnalyzerEnhanced.__new__(svc.DamageAnalyzerEnhanced)


ROBOFLOW_EXPORT_ORDER = [
    "Broken Part", "Crumpled", "Dent", "Light Damage",
    "Paint Damage", "Scratch", "Windscreen Damage",
]


def test_seg_class_name_uses_checkpoint_names_not_position():
    """Index 1 of the *export* is Crumpled -> must become major-damage, not dent."""
    an = _analyzer()
    res = _FakeResult({i: n for i, n in enumerate(ROBOFLOW_EXPORT_ORDER)})
    assert an._seg_class_name(res, 1) == "major-damage"
    assert an._seg_class_name(res, 2) == "dent"          # export index 2 = Dent
    # ...whereas positional mapping (the old bug) would have said:
    assert svc.DAMAGE_CLASSES[1] == "dent"               # legacy answer, wrong


def test_seg_class_name_matches_module_order_checkpoint():
    """A checkpoint whose names already equal the module order resolves identically."""
    an = _analyzer()
    res = _FakeResult({i: n for i, n in enumerate(svc.DAMAGE_CLASSES)})
    for i, name in enumerate(svc.DAMAGE_CLASSES):
        assert an._seg_class_name(res, i) == name


def test_seg_class_name_tolerates_slug_variants():
    an = _analyzer()
    res = _FakeResult({0: "Major Damage", 1: "broken_part", 2: "PAINT DAMAGE"})
    assert an._seg_class_name(res, 0) == "major-damage"
    assert an._seg_class_name(res, 1) == "broken-part"
    assert an._seg_class_name(res, 2) == "paint-damage"


def test_seg_class_name_never_guesses_unknown_label():
    """An unknown name must be skipped (None), never mapped to a positional class."""
    an = _analyzer()
    res = _FakeResult({0: "Front Bumper Cover"})
    assert an._seg_class_name(res, 0) is None


def test_seg_class_name_out_of_range_without_names():
    an = _analyzer()
    res = _FakeResult(None)
    assert an._seg_class_name(res, 99) is None


def test_seg_class_name_skips_id_when_checkpoint_names_are_missing():
    """Never guess a damage class from a checkpoint's numeric class index."""
    an = _analyzer()
    res = _FakeResult(None)
    assert an._seg_class_name(res, 0) is None


def test_interim_demo_uses_checkpoint_native_six_class_names():
    an = _analyzer()
    an._loaded_model_path = str(svc._M4_INTERIM_DEMO_PATH)
    labels = ["crack", "dent", "glass shatter", "lamp broken", "scratch", "tire flat"]
    res = _FakeResult({i: n for i, n in enumerate(labels)})
    assert [an._seg_class_name(res, i) for i in range(len(labels))] == labels


def test_interim_demo_checkpoint_is_current_m4_default(tmp_path, monkeypatch):
    demo = tmp_path / "m4_demo.pt"
    owned = tmp_path / "owned_best.pt"
    monkeypatch.setattr(svc, "_M4_INTERIM_DEMO_PATH", demo)
    monkeypatch.setattr(svc, "_RETRAIN_BEST_PATH", owned)
    monkeypatch.setattr(svc, "_LEGACY_CYCLE2_BEST_PATH", tmp_path / "legacy.pt")
    monkeypatch.setattr(svc, "_LOCAL_TRAINING_BEST_PATH", tmp_path / "local.pt")

    owned.write_bytes(b"o" * 200_000)
    assert svc._active_training_path() == owned

    demo.write_bytes(b"d" * 200_000)
    assert svc._active_training_path() == demo


def test_missing_models_return_no_heuristic_damage_predictions(monkeypatch):
    an = _analyzer()
    an._load_models = lambda: None
    an._seg_model = None
    an._det_model = None
    an._model_type = None
    an._loaded_model_path = None
    an.min_confidence = 0.15
    monkeypatch.setattr(an, "_analyze_heuristic", lambda _image: pytest.fail("heuristic predictions must not be fabricated"))
    result = an.analyze(np.zeros((64, 64, 3), dtype=np.uint8))
    assert result["damages"] == []
    assert result["model_used"] == "unavailable"
    assert result["model_profile"] == "unavailable"


# ── checkpoint precedence ───────────────────────────────────────────────────
def test_interim_checkpoint_precedes_owned_and_legacy_candidates(tmp_path, monkeypatch):
    demo = tmp_path / "m4_interim_demo.pt"
    owned = tmp_path / "owned_best.pt"
    legacy = tmp_path / "legacy_best.pt"
    monkeypatch.setattr(svc, "_M4_INTERIM_DEMO_PATH", demo)
    monkeypatch.setattr(svc, "_RETRAIN_BEST_PATH", owned)
    monkeypatch.setattr(svc, "_LEGACY_CYCLE2_BEST_PATH", legacy)
    monkeypatch.setattr(svc, "_LOCAL_TRAINING_BEST_PATH", tmp_path / "local.pt")

    owned.write_bytes(b"o" * 200_000)
    legacy.write_bytes(b"l" * 200_000)
    assert svc._active_training_path() == owned

    # An incomplete placeholder is not eligible as the active demo checkpoint.
    demo.write_bytes(b"stub")
    assert svc._active_training_path() == owned

    demo.write_bytes(b"d" * 200_000)
    assert svc._active_training_path() == demo


def test_interim_alias_exists_and_owned_candidate_is_separate():
    """The active alias is present; owned-data weights remain a separate profile."""
    if not svc._M4_INTERIM_DEMO_PATH.is_file():
        pytest.skip("M4 weights are external to a source-only checkout; install them from an authorized source")
    assert svc._M4_INTERIM_DEMO_PATH.is_file()
    assert svc._M4_INTERIM_DEMO_PATH.stat().st_size > 100_000
    assert "_LOCAL_TRAINING_BEST_PATH" in vars(svc)
    assert "_RETRAIN_BEST_PATH" in vars(svc)
    assert svc._RETRAIN_BEST_PATH != svc._M4_INTERIM_DEMO_PATH


# ── dataset / contract agreement ────────────────────────────────────────────
def test_prepared_data_yaml_has_unique_declared_classes():
    if not (PREPARED / "data.yaml").exists():
        pytest.skip("prepared M4 dataset not present")
    import yaml

    names = yaml.safe_load((PREPARED / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    assert names and all(isinstance(name, str) and name.strip() for name in names)
    assert len(names) == len(set(names)), "prepared data.yaml contains duplicate classes"


def test_manifest_records_the_crumpled_mapping():
    if not (PREPARED / "manifest.json").exists():
        pytest.skip("prepared M4 dataset not present")
    man = json.loads((PREPARED / "manifest.json").read_text())
    fwd = man["class_mapping"]["forward"]
    rev = man["class_mapping"]["reverse"]
    assert fwd["Crumpled"] == "major-damage"          # decision D-01
    assert rev["major-damage"] == "Crumpled"
    # nothing else is renamed semantically
    assert fwd["Broken Part"] == "broken-part"
    assert fwd["Paint Damage"] == "paint-damage"
    assert man["class_mapping"]["policy"].startswith("by NAME")


def test_split_is_frozen_and_covered():
    if not (PREPARED / "manifest.json").exists():
        pytest.skip("prepared M4 dataset not present")
    man = json.loads((PREPARED / "manifest.json").read_text())
    assert man["split"]["seed"] == 42
    assert man["split"]["ratios"] == {"train": 0.64, "val": 0.16, "test": 0.20}
    assert all(man["split"]["class_coverage_complete"].values()), (
        "every class must be present in train, val and test"
    )
    counts = man["split"]["counts"]
    assert sum(v["images"] for v in counts.values()) == 1526
    # negatives (valid empty labels) are preserved, never dropped
    assert man["counts"]["negative_images_total"] == 123


def test_mask_source_is_recorded_as_rectangle_bbox():
    if not (PREPARED / "manifest.json").exists():
        pytest.skip("prepared M4 dataset not present")
    man = json.loads((PREPARED / "manifest.json").read_text())
    assert man["masks"]["source"] == "bbox"
    assert "D-03" in man["masks"]["derivation"]
    assert "0 polygons" in man["masks"]["ground_truth"]


def test_raw_export_is_untouched_and_bbox_only():
    """The read-only original must still be bbox-only and unwritable by us."""
    if not RAW_AUDIT.exists():
        pytest.skip("audit report not present")
    rep = json.loads(RAW_AUDIT.read_text())
    assert rep["raw_readonly"] is True
    assert rep["counts"] == {"images": 1526, "labels": 1526}
    assert rep["orphans"]["n_images_without_label"] == 0
    assert rep["image_integrity"]["n_corrupt"] == 0
    assert rep["labels"]["malformed_lines"] == 0
    probe = rep.get("labels", {})
    assert probe["n_empty_label_files"] == 123
    assert rep["class_contract"]["orders_identical"] is False, (
        "if the orders ever become identical, A-05's name-based mapping is "
        "still correct but this test's premise has changed — update it consciously"
    )


def test_baseline_eval_jsons_exist_and_agree_with_phase5():
    """The frozen baseline numbers must be on disk exactly as quoted in
    M4_BASELINE_REPORT.md, otherwise the report and reality have diverged."""
    test_json = BACKEND_DIR / "runs" / "damage_seg" / "eval_baseline_v0_test.json"
    val_json = BACKEND_DIR / "runs" / "damage_seg" / "eval_baseline_v0_val.json"
    if not (test_json.exists() and val_json.exists()):
        pytest.skip("baseline evaluation not run yet")
    t = json.loads(test_json.read_text())
    v = json.loads(val_json.read_text())
    assert t["split"] == "test" and v["split"] == "val"
    assert t["images"] == 306 and v["images"] == 244
    assert t["class_order_match"] is True
    assert t["box"]["map50"] == pytest.approx(0.007079, abs=1e-4)
    assert v["box"]["map50"] == pytest.approx(0.007417, abs=1e-4)
    assert "D-03" in t["ground_truth"]["kind"]
