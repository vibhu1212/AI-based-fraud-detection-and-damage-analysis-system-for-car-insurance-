"""Repository hygiene tests.

Guards the Phase 1 cleanup: nothing in the production tree may keep pointing
at paths that were removed, and the things that must never be deleted are
still present.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

# Only production source roots are scanned. ``docs`` (the change record),
# ``backend/tests`` (these tests assert absence on purpose), and generated
# trees are skipped.
SCAN_ROOTS = ["backend/app", "modules", "frontend/src", "api", "pipeline", "scripts"]
SCAN_SUFFIXES = {".py", ".ts", ".tsx", ".js", ".json", ".sh", ".bat", ".yaml", ".yml"}
# Repo-root level files worth scanning (start.sh, start.bat, README.md, ...).
SCAN_ROOT_FILES = ["start.sh", "start.bat", "README.md", "ARCHITECTURE.md"]

# Directories skipped when hunting dangling symlinks (third-party / regen).
EXCLUDE_DIRS = {".git", "node_modules", "venv", "__pycache__", "hf_cache", ".pytest_cache"}

# Obsolete development directories that must not be reintroduced by source.
REMOVED_PATHS = [
    "classification_experiment",
    "ClassificationExperiment",
    "yolo11l-seg-finetuned",
    "run_retraining_pipeline.sh",
    "backend/datasets/",
    "backend/scripts/train_",
    "M4/datasets/",
]

# Runtime source/configuration that must survive cleanup. Data and trained
# weights are external install assets and are validated against the registry
# when present; a source-only clone must still be testable without private data.
MUST_EXIST = [
    "backend/app/main.py",
    "backend/requirements.txt",
    "backend/tests/conftest.py",
    "frontend/package-lock.json",
    "model_registry.json",
    "scripts/setup_models.py",
    "scripts/bootstrap.py",
    "scripts/diagnose.py",
    "modules/m0_quality/service.py",
    "modules/m1_fraud/service.py",
    "modules/m2_vehicle/service.py",
    "modules/m3_segmentation/service.py",
    "modules/m4_damage/service.py",
    "modules/m5_depth/service.py",
    "modules/m6_cost/service.py",
    "modules/m7_report/service.py",
]


def _iter_scannable(root: Path):
    for rel in SCAN_ROOTS:
        base = root / rel
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_file() and path.suffix in SCAN_SUFFIXES:
                yield path
    for name in SCAN_ROOT_FILES:
        path = root / name
        if path.is_file():
            yield path


def test_no_source_file_references_removed_paths(repo_root):
    offenders = []
    for path in _iter_scannable(repo_root):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for needle in REMOVED_PATHS:
            if needle in text:
                offenders.append(f"{path.relative_to(repo_root)} -> {needle}")
    assert not offenders, "removed paths still referenced:\n" + "\n".join(offenders)


@pytest.mark.parametrize("rel", MUST_EXIST)
def test_production_assets_survived_cleanup(repo_root, rel):
    assert (repo_root / rel).exists(), f"production asset missing after cleanup: {rel}"


def test_present_model_assets_match_registry(repo_root):
    """If weights are supplied (e.g. by LFS), their contents must match the registry."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("setup_models", repo_root / "scripts" / "setup_models.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for model in module.load_registry():
        model_path = repo_root / "backend" / "models" / model["filename"]
        if model_path.is_file():
            # Source-only CI intentionally checks out with LFS smudge disabled;
            # Git's small pointer file is not a model payload to validate here.
            if model_path.read_bytes()[:128].startswith(b"version https://git-lfs.github.com/spec/v1"):
                continue
            ok, reason = module.valid_model(model_path, model)
            assert ok, f"{model_path.relative_to(repo_root)}: {reason}"
        for alias_name in model.get("aliases", []):
            alias = model_path.parent / alias_name
            if alias.is_file():
                ok, reason = module.valid_model(alias, model)
                assert ok, f"{alias.relative_to(repo_root)}: {reason}"


def test_no_dangling_symlinks(repo_root):
    dangling = [
        str(p.relative_to(repo_root))
        for p in repo_root.rglob("*")
        if p.is_symlink() and not p.exists()
        and not (EXCLUDE_DIRS & set(p.parts))
    ]
    assert not dangling, "dangling symlinks:\n" + "\n".join(dangling)


def test_runtime_service_adapters_are_windows_portable(repo_root):
    import json

    manifest = json.loads((repo_root / "runtime_service_adapters.json").read_text("utf-8"))
    assert manifest, "runtime adapter manifest must not be empty"
    for public_path, canonical_path in manifest.items():
        public_file = repo_root / public_path
        canonical_file = repo_root / canonical_path
        assert public_file.is_file() and not public_file.is_symlink(), public_path
        assert canonical_file.is_file(), canonical_path
        assert "alias_module(" in public_file.read_text("utf-8"), public_path
        assert canonical_path.removesuffix(".py").replace("/", ".") in public_file.read_text("utf-8"), public_path


def test_production_cleanup_manifest_exists_and_is_non_empty(repo_root):
    manifest = repo_root / "docs/system_audit/CLEANUP_MANIFEST_2026-12-21.txt"
    assert manifest.is_file()
    lines = manifest.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 150, "manifest should list every deleted path"


def test_training_and_dataset_tools_are_not_in_production_index(repo_root):
    for pathspec in ("backend/scripts", "backend/datasets", "M4/datasets"):
        out = subprocess.run(
            ["git", "ls-files", "--", pathspec],
            cwd=repo_root, capture_output=True, text=True, timeout=30,
        )
        assert out.returncode == 0, out.stderr
        assert not out.stdout.strip(), f"development content is still tracked under {pathspec}"


def test_git_tracked_files_still_parse(repo_root):
    """Sanity: git still resolves (repo not corrupted by the cleanup)."""
    out = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo_root, capture_output=True, text=True, timeout=30,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip()


def test_known_secret_locations_are_documented(repo_root):
    """Credential history remains explicitly tracked in the handover audit."""
    register = (repo_root / "docs/system_audit/SECURITY_AUDIT_2026-12-20.md").read_text(encoding="utf-8")
    assert "kaggle.json" in register
    assert "OpenRouter" in register
