import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "modules" / "m0_quality" / "pii_masker.py"
SPEC = importlib.util.spec_from_file_location("m0_pii_masker_under_test", MODULE_PATH)
pii_masker = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(pii_masker)


def test_ocr_initialization_preserves_host_cache_environment(monkeypatch):
    expected = {
        "HOME": "/institution/home",
        "PADDLE_HOME": "/institution/cache/paddle",
        "MPLCONFIGDIR": "/institution/cache/matplotlib",
    }
    for key, value in expected.items():
        monkeypatch.setenv(key, value)

    class FakePaddleOCR:
        def __init__(self, **_kwargs):
            pass

    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=FakePaddleOCR))
    monkeypatch.setattr(pii_masker, "_ocr_reader", None)

    assert isinstance(pii_masker._load_ocr_reader(), FakePaddleOCR)
    assert {key: os.environ.get(key) for key in expected} == expected


@pytest.mark.parametrize(
    ("ocr_reader", "expected_flag", "expected_mode"),
    [
        (object(), True, "ocr_with_confidence_fallback"),
        (None, False, "character_structure_and_detector_confidence"),
    ],
)
def test_redaction_reports_actual_plate_validation_path(
    monkeypatch, ocr_reader, expected_flag, expected_mode
):
    monkeypatch.setattr(pii_masker, "detect_damage_regions", lambda image: [])
    monkeypatch.setattr(
        pii_masker,
        "detect_and_blur_faces",
        lambda image, damage: (image, [], 0, 0, []),
    )
    monkeypatch.setattr(
        pii_masker,
        "detect_and_blur_plates",
        lambda image, damage, original_image=None: (image, [], 0, 0, []),
    )
    monkeypatch.setattr(pii_masker, "_load_ocr_reader", lambda: ocr_reader)
    monkeypatch.setattr(pii_masker, "_load_face_model", lambda: object())
    monkeypatch.setattr(pii_masker, "_load_plate_model", lambda: object())

    image = np.zeros((32, 32, 3), dtype=np.uint8)
    redacted, metadata = pii_masker.redact(image)

    assert np.array_equal(redacted, image)
    assert metadata["ocr_validated"] is expected_flag
    assert metadata["plate_validation_mode"] == expected_mode
    assert metadata["pii_redaction_status"] == "detectors_available_unvalidated"
    assert metadata["pii_redaction_coverage_verified"] is False


def test_redaction_reports_missing_detector_without_claiming_complete_coverage(monkeypatch):
    monkeypatch.setattr(pii_masker, "detect_damage_regions", lambda image: [])
    monkeypatch.setattr(
        pii_masker,
        "detect_and_blur_faces",
        lambda image, damage: (image, [], 0, 0, []),
    )
    monkeypatch.setattr(
        pii_masker,
        "detect_and_blur_plates",
        lambda image, damage, original_image=None: (image, [], 0, 0, []),
    )
    monkeypatch.setattr(pii_masker, "_load_ocr_reader", lambda: None)
    monkeypatch.setattr(pii_masker, "_load_face_model", lambda: None)
    monkeypatch.setattr(pii_masker, "_load_plate_model", lambda: object())

    _, metadata = pii_masker.redact(np.zeros((32, 32, 3), dtype=np.uint8))

    assert metadata["pii_redaction_status"] == "incomplete_missing_detector"
    assert metadata["face_detector_available"] is False
    assert metadata["plate_detector_available"] is True
    assert metadata["pii_redaction_coverage_verified"] is False


def test_detected_face_is_blurred_even_when_damage_box_overlaps(monkeypatch):
    face_box = SimpleNamespace(
        xyxy=np.array([[40, 40, 80, 80]], dtype=np.float32),
        conf=np.array([0.95], dtype=np.float32),
    )
    model = lambda *_args, **_kwargs: [SimpleNamespace(boxes=[face_box])]
    monkeypatch.setattr(pii_masker, "_load_face_model", lambda: model)
    image = np.full((128, 128, 3), 120, dtype=np.uint8)
    image[40:80, 40:80] = np.arange(40 * 40 * 3, dtype=np.uint8).reshape(40, 40, 3)
    original = image.copy()

    redacted, faces, blurred, skipped, details = pii_masker.detect_and_blur_faces(
        image, damage_boxes=[(35, 35, 55, 55)]
    )

    assert len(faces) == 1
    assert blurred == 1
    assert skipped == 0
    assert details[0]["status"] == "blurred"
    assert not np.array_equal(redacted[40:80, 40:80], original[40:80, 40:80])


def test_validated_plate_is_blurred_even_when_damage_box_overlaps(monkeypatch):
    plate_box = SimpleNamespace(
        xyxy=np.array([[30, 45, 90, 65]], dtype=np.float32),
        conf=np.array([0.95], dtype=np.float32),
    )
    model = lambda *_args, **_kwargs: [SimpleNamespace(boxes=[plate_box])]
    monkeypatch.setattr(pii_masker, "_load_plate_model", lambda: model)
    monkeypatch.setattr(pii_masker, "_validate_plate_with_ocr", lambda *_args, **_kwargs: True)
    image = np.full((128, 128, 3), 100, dtype=np.uint8)
    image[45:65, 30:90] = np.arange(20 * 60 * 3, dtype=np.uint8).reshape(20, 60, 3)
    original = image.copy()

    redacted, plates, blurred, skipped, details = pii_masker.detect_and_blur_plates(
        image, damage_boxes=[(25, 40, 70, 30)]
    )

    assert len(plates) == 1
    assert blurred == 1
    assert skipped == 0
    assert details[0]["status"] == "blurred"
    assert not np.array_equal(redacted[45:65, 30:90], original[45:65, 30:90])
