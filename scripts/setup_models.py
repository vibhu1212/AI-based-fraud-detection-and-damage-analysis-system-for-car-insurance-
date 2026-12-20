#!/usr/bin/env python3
"""Verify or install the pinned InsurAI model files.

The registry intentionally refuses to invent download locations. A model is
downloadable only after its durable, institution-controlled URL and license
have been recorded in ``model_registry.json``. For offline handover, pass a
ZIP bundle containing the registered files at its root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "model_registry.json"
CHUNK = 1024 * 1024


def digest(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while data := stream.read(CHUNK):
            size += len(data)
            hasher.update(data)
    return size, hasher.hexdigest()


def load_registry() -> list[dict]:
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("models"), list):
        raise ValueError(f"Unsupported registry schema: {REGISTRY}")
    names: set[str] = set()
    for model in data["models"]:
        name = model["filename"]
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 1:
            raise ValueError(f"Unsafe model filename in registry: {name!r}")
        if name in names:
            raise ValueError(f"Duplicate model filename in registry: {name}")
        names.add(name)
        if model.get("required") and not model.get("sha256"):
            raise ValueError(f"Required model has no SHA-256: {name}")
    return data["models"]


def valid_model(path: Path, expected: dict) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    size, checksum = digest(path)
    if size != expected["size_bytes"]:
        return False, f"size mismatch ({size} != {expected['size_bytes']})"
    if checksum.lower() != expected["sha256"].lower():
        return False, "SHA-256 mismatch"
    return True, "verified"


def install_zip(bundle: Path, models: list[dict]) -> list[str]:
    errors: list[str] = []
    with zipfile.ZipFile(bundle) as archive, tempfile.TemporaryDirectory(prefix="insurai-models-") as temp:
        temp_dir = Path(temp)
        entries: dict[str, zipfile.ZipInfo] = {}
        duplicate_root_names: set[str] = set()
        for info in archive.infolist():
            member = PurePosixPath(info.filename)
            # Only a single unambiguous root member is accepted for each
            # model. Nested members are ignored by the documented ZIP layout.
            if info.is_dir() or len(member.parts) != 1:
                continue
            if member.name in entries:
                duplicate_root_names.add(member.name)
            else:
                entries[member.name] = info
        for model in models:
            destination = ROOT / "backend" / "models" / model["filename"]
            ok, status = valid_model(destination, model)
            if ok:
                continue
            if model["filename"] in duplicate_root_names:
                errors.append(f"{model['filename']}: duplicate ZIP root member")
                continue
            entry = entries.get(model["filename"])
            if entry is None:
                if model["required"]:
                    errors.append(f"{model['filename']}: absent from offline bundle")
                continue
            staged = temp_dir / model["filename"]
            with archive.open(entry) as source, staged.open("wb") as target:
                shutil.copyfileobj(source, target, length=CHUNK)
            ok, reason = valid_model(staged, model)
            if not ok:
                errors.append(f"{model['filename']}: bundle file {reason}")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, destination)
    return errors


def download_missing(models: list[dict]) -> list[str]:
    errors: list[str] = []
    for model in models:
        destination = ROOT / "backend" / "models" / model["filename"]
        ok, _ = valid_model(destination, model)
        if ok:
            continue
        url = model.get("download_url")
        if not url:
            if model["required"]:
                errors.append(f"{model['filename']}: no authorized durable download URL")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "InsurAI-model-setup/1"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as target:
                shutil.copyfileobj(response, target, length=CHUNK)
            ok, reason = valid_model(partial, model)
            if not ok:
                errors.append(f"{model['filename']}: downloaded file {reason}")
                partial.unlink(missing_ok=True)
                continue
            os.replace(partial, destination)
        except Exception as exc:  # network and filesystem errors should be reported, not hidden
            errors.append(f"{model['filename']}: download failed ({type(exc).__name__}: {exc})")
            partial.unlink(missing_ok=True)
    return errors


def materialize_aliases(models: list[dict]) -> list[str]:
    errors: list[str] = []
    model_dir = ROOT / "backend" / "models"
    for model in models:
        source = model_dir / model["filename"]
        if not source.is_file():
            continue
        for alias_name in model.get("aliases", []):
            alias = model_dir / alias_name
            if alias.exists() and alias.resolve() == source.resolve():
                continue
            if alias.exists() or alias.is_symlink():
                alias.unlink()
            try:
                os.link(source, alias)
            except OSError:
                try:
                    shutil.copyfile(source, alias)
                except OSError as exc:
                    errors.append(f"{alias_name}: could not create alias ({type(exc).__name__}: {exc})")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-bundle", type=Path, help="ZIP containing registered model files at its root")
    parser.add_argument("--audit-only", action="store_true", help="verify current files without installing")
    args = parser.parse_args()
    models = load_registry()
    errors: list[str] = []
    if args.offline_bundle:
        if not args.offline_bundle.is_file():
            parser.error(f"offline bundle does not exist: {args.offline_bundle}")
        errors.extend(install_zip(args.offline_bundle, models))
    elif not args.audit_only:
        errors.extend(download_missing(models))

    if not args.audit_only:
        errors.extend(materialize_aliases(models))

    missing = []
    for model in models:
        path = ROOT / "backend" / "models" / model["filename"]
        ok, status = valid_model(path, model)
        label = "OK" if ok else "MISSING/INVALID" if model["required"] else "OPTIONAL"
        detail = status if ok or model["required"] else f"not installed ({status})"
        print(f"{label} {model['module']:>3} {model['filename']}: {detail}")
        if model["required"] and not ok:
            missing.append(model["filename"])
        for alias_name in model.get("aliases", []):
            alias_ok, alias_status = valid_model(path.parent / alias_name, model)
            alias_label = "OK" if alias_ok else "MISSING/INVALID" if model["required"] else "OPTIONAL"
            alias_detail = alias_status if alias_ok or model["required"] else f"not installed ({alias_status})"
            print(f"{alias_label} {model['module']:>3} alias {alias_name}: {alias_detail}")
            if model["required"] and not alias_ok:
                missing.append(alias_name)
    if errors:
        print("\nSetup blockers:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
    if missing:
        print("\nRequired models are not ready. Use an authorized source or offline bundle.", file=sys.stderr)
    return 1 if errors or missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
