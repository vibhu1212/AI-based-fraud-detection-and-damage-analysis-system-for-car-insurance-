"""Portable model registry and offline distribution checks."""
from __future__ import annotations

import hashlib
import importlib.util
import zipfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "setup_models_under_test", REPO_ROOT / "scripts" / "setup_models.py"
)
assert SPEC and SPEC.loader
setup_models = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup_models)


def test_required_models_have_safe_paths_and_integrity_metadata():
    registry_models = setup_models.load_registry()
    assert all(model["required"] for model in registry_models), "setup must not advertise unavailable optional checkpoints"
    required = [model for model in registry_models if model["required"]]
    assert {model["filename"] for model in required} == {
        "ngiml_casia2_effnet.pt",
        "yolo11n_face.pt",
        "yolo11m_plates.pt",
        "yolo26n_finetuned.pt",
        "yolo11l_parts_combined_v3.pt",
        "cardd_yolo11x_seg.pt",
    }
    for model in required:
        path = Path(model["filename"])
        assert not path.is_absolute() and ".." not in path.parts
        assert model["expected_path"] == f"backend/models/{model['filename']}"
        assert model["size_bytes"] > 0
        assert len(model["sha256"]) == 64
        assert model["download_url"] is None
        assert model["redistribution_authorized"] is True


def test_offline_bundle_installs_and_verifies_required_model(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_models, "ROOT", tmp_path)
    payload = b"small deterministic model payload"
    model = {
        "module": "Mtest",
        "filename": "tiny.pt",
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "required": True,
        "aliases": [],
    }
    bundle = tmp_path / "bundle.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("tiny.pt", payload)

    assert setup_models.install_zip(bundle, [model]) == []
    assert setup_models.valid_model(tmp_path / "backend/models/tiny.pt", model) == (True, "verified")


def test_offline_bundle_rejects_corrupt_and_ambiguous_models(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_models, "ROOT", tmp_path)
    payload = b"expected model"
    model = {
        "module": "Mtest",
        "filename": "tiny.pt",
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "required": True,
        "aliases": [],
    }
    corrupt = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(corrupt, "w") as archive:
        archive.writestr("tiny.pt", b"wrong")
    errors = setup_models.install_zip(corrupt, [model])
    assert errors and "bundle file size mismatch" in errors[0]
    assert not (tmp_path / "backend/models/tiny.pt").exists()

    duplicate = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(duplicate, "w") as archive:
        archive.writestr("tiny.pt", payload)
        archive.writestr("tiny.pt", payload)
    assert setup_models.install_zip(duplicate, [model]) == ["tiny.pt: duplicate ZIP root member"]


def test_existing_verified_model_is_not_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(setup_models, "ROOT", tmp_path)
    payload = b"keep these model bytes"
    model = {
        "module": "Mtest",
        "filename": "tiny.pt",
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "required": True,
        "aliases": [],
    }
    destination = tmp_path / "backend/models/tiny.pt"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(payload)
    bundle = tmp_path / "bad-replacement.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("tiny.pt", b"bad replacement")

    assert setup_models.install_zip(bundle, [model]) == []
    assert destination.read_bytes() == payload
