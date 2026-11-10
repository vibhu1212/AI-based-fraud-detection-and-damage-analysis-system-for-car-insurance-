#!/usr/bin/env python3
"""
Phase 3 — verify Roboflow credentials/identifiers, then download the M4
damage-segmentation dataset **without ever printing a secret**.

Commands
--------
``verify``
    Authenticates each candidate key from ``backend/.env.m4`` (or the process
    environment) through the *official* ``roboflow`` SDK (``Roboflow.auth()``),
    resolves workspace + project, and prints: project **type** (instance
    segmentation vs object detection — this is what makes an export
    segmentation-compatible), the class list, every version with its image
    count and splits, and the export formats each version offers. Keys are
    shown only as ``****<last4>``.

``generate``
    The target project has **zero versions** (verified via API: the project
    reports ``versions: 0``), so nothing is exportable yet. This runs the
    official ``POST /{ws}/{project}/generate`` call once, baking in
    **no Roboflow-side augmentation** and only ``auto-orient`` preprocessing —
    deliberately *no* Roboflow resize, because baked-in resampling destroys the
    small scratch/dent detail M4 must learn (letterboxing happens later in
    Ultralytics instead). Refuses to run if a version already exists unless
    ``--force`` is given, so it can never silently stack versions.

``download``
    Downloads ONE version in a verified segmentation-capable format:
      * the raw archive is fetched via the SDK's own export-link endpoint
        (``roboflow.adapters.rfapi.get_version_export``) and **kept** at
        ``backend/datasets/m4_roboflow_raw/<name>.zip`` — the SDK's built-in
        ``Version.download()`` deletes the zip after extracting, so we keep it
        ourselves to satisfy "preserve the original dataset";
      * ``ZipFile.testzip()`` proves archive integrity before extraction;
      * extraction goes to ``backend/datasets/m4_roboflow_raw/<name>/`` which
        must not already exist (no silent overwrite — the SDK's
        ``overwrite=False`` path would otherwise *skip* and return a Dataset
        object for an empty directory);
      * completeness is verified three ways: entry count in the zip vs files
        on disk, image↔label pairing, and totals vs the API's own
        ``version.images`` / ``version.splits``;
      * a ``download_manifest.json`` (counts, sha256 of the archive, API
        metadata, any problems) is written next to the data;
      * the extracted tree is then ``chmod``-read-only so no later script can
        quietly mutate the original — training always works on a *copy*.

Fallback: ``--use-sdk`` calls ``Version.download()`` itself if the direct
link flow fails.

Credentials come from ``backend/.env.m4`` (git-ignored, verified with
``git check-ignore``) or the process environment — never from a literal here.

Usage
-----
    backend/venv/bin/python backend/scripts/roboflow_m4.py verify
    backend/venv/bin/python backend/scripts/roboflow_m4.py download --version 3
    backend/venv/bin/python backend/scripts/roboflow_m4.py download --version 3 --format yolov8pytorch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / "backend" / ".env.m4"
RAW_DIR = ROOT / "backend" / "datasets" / "m4_roboflow_raw"

# Export identifiers that produce YOLO *polygon* labels trainable by Ultralytics
# ``task=segment``, in preference order. ``verify`` reports which of these the
# target version actually offers; we never guess.
SEG_FORMAT_PREFERENCE = [
    "yolov8pytorch",   # Ultralytics layout: train|valid|test/{images,labels} + data.yaml
    "yolov8",
    "yolov11pytorch",
    "yolov11",
    "coco-segmentation",
]

IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ── credentials ─────────────────────────────────────────────────────────────
def load_env() -> dict[str, str]:
    """Merge ``backend/.env.m4`` over the process environment (process wins)."""
    values: dict[str, str] = {}
    if ENV_FILE.exists():
        try:
            from dotenv import dotenv_values

            values = {k: v for k, v in dotenv_values(ENV_FILE).items() if v}
        except Exception:
            for line in ENV_FILE.read_text().splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k, _, v = line.partition("=")
                    values[k.strip()] = v.strip()
    for k in ("ROBOFLOW_API_KEY", "ROBOFLOW_API_KEY_ALT", "ROBOFLOW_WORKSPACE",
              "ROBOFLOW_PROJECT", "ROBOFLOW_VERSION"):
        if os.environ.get(k):
            values[k] = os.environ[k]
    return values


def mask(key: str) -> str:
    """Never print a key — only ``****last4`` plus its length."""
    return "(empty)" if not key else f"****{key[-4:]} (len={len(key)})"


def pick_key(cfg: dict[str, str]):
    """Return ``(rf, key, masked)`` for the first candidate that authenticates."""
    import roboflow

    print(f"official SDK: roboflow {roboflow.__version__}")
    for name in ("ROBOFLOW_API_KEY", "ROBOFLOW_API_KEY_ALT"):
        key = cfg.get(name, "")
        if not key:
            print(f"  {name}: not set — skipped")
            continue
        print(f"  {name}: candidate {mask(key)} … ", end="", flush=True)
        try:
            rf = roboflow.Roboflow(api_key=key)
            rf.auth()                      # raises RuntimeError on a bad key
            if getattr(rf, "universe", False) or getattr(rf, "onboarding", False):
                print("REJECTED (demo/onboarding key)")
                continue
            ws = getattr(rf, "current_workspace", None)
            print(f"ACCEPTED (workspace={ws})")
            return rf, key, mask(key)
        except Exception as exc:           # noqa: BLE001 — auth failure just moves on
            print(f"REJECTED ({type(exc).__name__}: {str(exc)[:90]})")
    sys.exit("[ERROR] neither key authenticated — check backend/.env.m4")


# ── verify ──────────────────────────────────────────────────────────────────
def cmd_verify(cfg: dict[str, str]) -> int:
    rf, key, masked = pick_key(cfg)
    ws_slug = cfg.get("ROBOFLOW_WORKSPACE", "")
    pr_slug = cfg.get("ROBOFLOW_PROJECT", "")
    print(f"\nauthenticated as {masked}")
    print(f"workspace: {ws_slug}\nproject:   {pr_slug}")

    try:
        ws = rf.workspace(ws_slug)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] workspace '{ws_slug}' not reachable: {exc}")
        return 1

    projects = list(ws.projects())        # returns "<workspace>/<project>" IDs
    print(f"\nprojects in workspace ({len(projects)}):")
    for p in projects:
        print(f"   - {p}")
    # IDs are fully qualified ("ws/project"); match on the slug too
    if not any(p == pr_slug or p.endswith("/" + pr_slug) for p in projects):
        print(f"[FAIL] project '{pr_slug}' not in this workspace")
        return 1

    project = ws.project(pr_slug)
    ptype = getattr(project, "type", "?")
    print(f"\nproject type: {ptype}")
    if "segmentation" not in str(ptype):
        print("  WARNING: this project is NOT typed as segmentation — polygons may "
              "be absent; check the label files after download (Phase 4 does this).")

    print("classes (index: name) as reported by Roboflow:")
    classes = getattr(project, "classes", {}) or {}
    if isinstance(classes, dict):
        items = sorted(classes.items(),
                       key=lambda kv: kv[1].get("index", 0) if isinstance(kv[1], dict) else 0)
        for i, (name, meta) in enumerate(items):
            idx = meta.get("index", i) if isinstance(meta, dict) else i
            print(f"   {idx}: {name}")
    else:
        for i, name in enumerate(classes):
            print(f"   {i}: {name}")

    versions = project.versions()
    print(f"\nversions ({len(versions)}):")
    for v in versions[:10]:
        splits = getattr(v, "splits", {}) or {}
        print(f"   - v{v.version}  images={getattr(v, 'images', '?')}  splits={splits}  "
              f"created={getattr(v, 'created', '?')}")
    if not versions:
        print("\n[FAIL] the project has NO versions — nothing is exportable yet.")
        print("       Run the official generation step first:")
        print(f"  backend/venv/bin/python {Path(__file__).relative_to(ROOT)} generate")
        return 1

    newest = versions[0]
    exports = sorted(getattr(newest, "exports", []) or [])
    print(f"\nexport formats offered for v{newest.version}:")
    for e in exports:
        mark = "   <- segmentation-capable (preferred)" if e in SEG_FORMAT_PREFERENCE else ""
        print(f"   - {e}{mark}")
    preferred = next((f for f in SEG_FORMAT_PREFERENCE if f in exports), None)
    if not preferred:
        print(f"[FAIL] no known segmentation-capable export among {exports}")
        return 1
    print(f"\nchosen export format: {preferred}")
    print("\nNEXT:")
    print(f"  backend/venv/bin/python {Path(__file__).relative_to(ROOT)} "
          f"download --version {newest.version} --format {preferred}")
    return 0


# ── generate ────────────────────────────────────────────────────────────────
def cmd_generate(cfg: dict[str, str], force: bool) -> int:
    """Create the project's first dataset version (snapshot of annotations)."""
    rf, key, masked = pick_key(cfg)
    ws_slug, pr_slug = cfg["ROBOFLOW_WORKSPACE"], cfg["ROBOFLOW_PROJECT"]
    project = rf.workspace(ws_slug).project(pr_slug)

    existing = project.versions()
    if existing and not force:
        print(f"[skip] project already has {len(existing)} version(s): "
              f"{sorted(int(v.version) for v in existing)} — nothing to do "
              f"(use --force only if you really want another snapshot).")
        return 0

    settings = {
        # No augmentation: Ultralytics applies its own, logged in args.yaml.
        "augmentation": {},
        # Only auto-orient. A baked "resize: 640 stretch" would resample the
        # originals at export time and lose sub-pixel damage detail forever.
        "preprocessing": {"auto-orient": True},
    }
    print(f"generating version for {ws_slug}/{pr_slug}")
    print(f"  settings: {json.dumps(settings)}")
    vnum = project.generate_version(settings=settings)
    print(f"\nrequested version {vnum} — waiting for it to become exportable…")

    deadline = time.time() + 900
    while time.time() < deadline:
        time.sleep(20)
        versions = project.versions()
        v = next((x for x in versions if int(x.version) == int(vnum)), None)
        if v is None:
            print(f"  v{vnum} not listed yet ({len(versions)} version(s) visible) …")
            continue
        splits = getattr(v, "splits", {}) or {}
        imgs = getattr(v, "images", None)
        print(f"  v{vnum} visible: images={imgs} splits={splits} "
              f"exports={sorted(getattr(v, 'exports', []) or [])}")
        if splits:
            break
    else:
        print("[FAIL] version did not become ready within 15 min — check the Roboflow UI")
        return 1

    print("\nNEXT:")
    print(f"  backend/venv/bin/python {Path(__file__).relative_to(ROOT)} verify")
    return 0


# ── download ────────────────────────────────────────────────────────────────
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _export_link(rf_key: str, ws: str, pr: str, version: str, fmt: str,
                 poll_s: int = 15, timeout_s: int = 1200) -> str:
    """Poll the SDK's export endpoint until Roboflow hands back a link."""
    from roboflow.adapters import rfapi

    t0 = time.time()
    while True:
        info = rfapi.get_version_export(api_key=rf_key, workspace_url=ws,
                                        project_url=pr, version=version, format=fmt)
        if isinstance(info, dict):
            if info.get("ready") is False:
                if time.time() - t0 > timeout_s:
                    raise TimeoutError(f"export not ready after {timeout_s}s")
                pct = info.get("progress", "?")
                print(f"\r  export generating… {pct}%", end="", flush=True)
                time.sleep(poll_s)
                continue
            link = (info.get("export") or {}).get("link")
            if link:
                print()
                return link
            # 200 without link yet — keep polling a little
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"no export link after {timeout_s}s: {info}")
        time.sleep(poll_s)


def _verify_extracted(target: Path, v, fmt: str, zip_entries: int) -> tuple[list[str], dict]:
    """Three-way completeness check of the extracted tree. Returns (problems, stats)."""
    problems: list[str] = []
    stats: dict = {"format": fmt, "splits": {}}

    files = [p for p in target.rglob("*") if p.is_file() and p.suffix != ".zip"]
    stats["files_on_disk"] = len(files)
    if zip_entries and len(files) != zip_entries:
        problems.append(f"extracted {len(files)} files but zip held {zip_entries} entries")

    # locate the split layout (Roboflow YOLO: <split>/{images,labels} or images/<split>)
    split_names = ("train", "valid", "val", "test")
    found_layout = None
    for layout in ("split-first", "images-first"):
        roots = ({target / s for s in split_names} if layout == "split-first"
                 else {target / "images" / s for s in split_names})
        if any(r.is_dir() for r in roots):
            found_layout = layout
            break
    stats["layout"] = found_layout
    if found_layout is None:
        problems.append(f"no recognised YOLO split layout under {target}; "
                        f"top level = {[p.name for p in sorted(target.iterdir())][:12]}")
        return problems, stats

    total_img = total_lbl = 0
    for s in split_names:
        if found_layout == "split-first":
            img_dir, lbl_dir = target / s / "images", target / s / "labels"
        else:
            img_dir, lbl_dir = target / "images" / s, target / "labels" / s
        if not img_dir.is_dir():
            continue
        imgs = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_SUFFIXES)
        lbls = sorted(p for p in (lbl_dir if lbl_dir.is_dir() else img_dir).rglob("*.txt")) \
            if lbl_dir.is_dir() else []
        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}
        missing_lbl = sorted(img_stems - lbl_stems)
        missing_img = sorted(lbl_stems - img_stems)
        stats["splits"][s] = {"images": len(imgs), "labels": len(lbls),
                              "images_without_label": len(missing_lbl),
                              "labels_without_image": len(missing_img)}
        if missing_lbl:
            problems.append(f"{s}: {len(missing_lbl)} images have no label file "
                            f"(first: {missing_lbl[:3]})")
        if missing_img:
            problems.append(f"{s}: {len(missing_img)} labels have no image "
                            f"(first: {missing_img[:3]})")
        total_img += len(imgs)
        total_lbl += len(lbls)

    stats["images_total"] = total_img
    stats["labels_total"] = total_lbl

    # cross-check against Roboflow's own counts
    api_images = getattr(v, "images", None)
    if isinstance(api_images, int) and api_images and total_img != api_images:
        problems.append(f"image count {total_img} != API version.images {api_images}")
    api_splits = getattr(v, "splits", None) or {}
    if isinstance(api_splits, dict):
        stats["api_splits"] = api_splits
        for k, n in api_splits.items():
            key = "valid" if k == "val" else k
            got = stats["splits"].get(key, {}).get("images")
            if got is not None and n and got != n:
                problems.append(f"split {k}: {got} images on disk vs API {n}")

    # YAML presence
    yamls = [p for p in target.rglob("*.yaml")]
    stats["yaml_files"] = [str(p.relative_to(target)) for p in yamls]
    if not yamls:
        problems.append("no data.yaml found in the export")

    # segmentation-compatibility evidence: label lines with >5 numbers = polygons
    poly = box_only = 0
    for lbl in [p for p in target.rglob("*.txt")][:400]:
        try:
            first = (lbl.read_text(errors="ignore").splitlines() or [""])[0].split()
        except Exception:
            continue
        if len(first) >= 7:
            poly += 1
        elif len(first) == 5:
            box_only += 1
    stats["label_line_probe"] = {"polygon_lines": poly, "bbox_only_lines": box_only,
                                 "sampled": min(400, total_lbl)}
    if box_only and not poly:
        # Not a failure: this project is typed `object-detection` and Roboflow
        # offers no -seg format for it (proved in M4_DATASET_AUDIT.md, Phase 3).
        # Per decision D-03 (M4_DECISION_LOG.md) the bbox labels are the accepted
        # ground truth and rectangle masks are derived from them at prepare time.
        stats["label_geometry"] = (
            "bbox-only (accepted per D-03: rectangle masks derived from these "
            "boxes during dataset preparation; no polygon GT exists upstream)"
        )
    elif poly:
        stats["label_geometry"] = "polygon"
    else:
        stats["label_geometry"] = "unknown (no label lines sampled)"
    return problems, stats


def cmd_download(cfg: dict[str, str], version: int | None, fmt: str | None,
                 use_sdk: bool = False) -> int:
    rf, key, masked = pick_key(cfg)
    ws_slug, pr_slug = cfg.get("ROBOFLOW_WORKSPACE", ""), cfg.get("ROBOFLOW_PROJECT", "")
    project = rf.workspace(ws_slug).project(pr_slug)

    versions = project.versions()
    if version is None:
        version = int(versions[0].version)
    v = next((x for x in versions if int(x.version) == int(version)), None)
    if v is None:
        print(f"[FAIL] version {version} not found; available: "
              f"{sorted(int(x.version) for x in versions)}")
        return 1

    exports = list(getattr(v, "exports", []) or [])
    if fmt:
        # explicit --format: honoured, but still validated when the API tells us
        if exports and fmt not in exports:
            print(f"[FAIL] format '{fmt}' not offered for v{version}. Offered: {exports}")
            return 1
        candidates = [fmt]
    elif exports:
        candidates = [f for f in SEG_FORMAT_PREFERENCE if f in exports]
        if not candidates:
            print(f"[FAIL] no segmentation-capable format among offered: {exports}")
            return 1
    else:
        # A freshly generated version advertises no exports yet — probe the
        # known segmentation-capable identifiers in preference order instead
        # of guessing that an empty list means "nothing works".
        candidates = list(SEG_FORMAT_PREFERENCE)

    print(f"workspace={ws_slug} project={pr_slug} version={version}")
    print(f"  format candidates: {candidates}")
    print(f"  key: {masked}")

    # Resolve an export link first: this both validates the format identifier
    # and avoids creating directory/zip paths for a download that cannot run.
    parts = v.id.split("/")
    workspace_url, project_url = parts[0], parts[1]
    fmt = None
    link = None
    attempts: list[str] = []
    if not use_sdk:
        for cand in candidates:
            print(f"  requesting export '{cand}' …", flush=True)
            try:
                link = _export_link(key, workspace_url, project_url, v.version, cand)
                fmt = cand
                break
            except Exception as exc:  # noqa: BLE001 — wrong identifier, try next
                attempts.append(f"{cand}: {type(exc).__name__}: {exc}")
                print(f"    not exportable ({type(exc).__name__}: {str(exc)[:140]})")
        if link is None:
            if use_sdk:
                pass
            else:
                print("[FAIL] no segmentation-capable export could be generated:")
                for a in attempts:
                    print(f"  - {a}")
                return 1
    if fmt is None:
        fmt = candidates[0]

    stem = f"{pr_slug}_v{version}_{fmt if fmt else candidates[0]}"
    zip_path = RAW_DIR / f"{stem}.zip"
    target = RAW_DIR / stem
    if target.exists() or zip_path.exists():
        # Already downloaded: re-verify in place instead of failing. Nothing is
        # overwritten, moved, or re-fetched — this only re-runs the completeness
        # check and refreshes the manifest so the record reflects current state.
        if not target.is_dir():
            print(f"[FAIL] {target.name} exists but is not a directory — inspect manually")
            return 1
        print(f"  existing download found: {target.name} — re-verifying (no re-fetch)")
        probs, stats = _verify_extracted(target, v, fmt if fmt else candidates[0], 0)
        old = RAW_DIR / f"{stem}_download_manifest.json"
        manifest = json.loads(old.read_text()) if old.exists() else {
            "project": pr_slug, "version": int(version), "format": fmt,
            "key_used": masked, "zip": str(zip_path), "dir": str(target),
            "api_images": getattr(v, "images", None), "api_splits": getattr(v, "splits", None),
        }
        manifest["problems"] = probs
        manifest["stats"] = stats
        manifest["status"] = "FAILED" if probs else "OK"
        manifest["reverified"] = True
        old.write_text(json.dumps(manifest, indent=1))
        print("\ncompleteness check:")
        for s, d in stats.get("splits", {}).items():
            print(f"  {s}: {d}")
        print(f"  total images {stats.get('images_total')} / labels {stats.get('labels_total')} "
              f"| API says {manifest.get('api_images')}")
        print(f"  label probe: {stats.get('label_line_probe')}")
        print(f"  label geometry: {stats.get('label_geometry')}")
        if zip_path.exists():
            print(f"  original archive preserved: {zip_path.name}")
        print(f"\nmanifest: {old}")
        if probs:
            print("[FAIL] problems detected:")
            for p in probs:
                print(f"  - {p}")
            return 1
        print(f"[OK] dataset preserved read-only at {target}")
        return 0
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"  zip -> {zip_path}\n  dir -> {target}\n")

    manifest: dict = {"project": pr_slug, "version": int(version), "format": fmt,
                      "key_used": masked, "zip": str(zip_path), "dir": str(target),
                      "api_images": getattr(v, "images", None),
                      "api_splits": getattr(v, "splits", None),
                      "problems": []}
    problems: list[str] = manifest["problems"]

    try:
        if use_sdk or link is None:
            raise NotImplementedError("direct link flow disabled (--use-sdk / no link)")
        import requests

        tmp = RAW_DIR / f".{stem}.part"
        with requests.get(link, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length") or 0)
            done = 0
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(1 << 16):
                    if chunk:
                        fh.write(chunk)
                        done += len(chunk)
            if total and done != total:
                raise IOError(f"truncated download: {done}/{total} bytes")
        if tmp.stat().st_size < 1024:
            raise IOError(f"archive implausibly small ({tmp.stat().st_size} bytes)")
        print(f"  downloaded {tmp.stat().st_size:,} bytes")

        with zipfile.ZipFile(tmp) as zf:
            bad = zf.testzip()
            if bad:
                raise IOError(f"corrupt archive member: {bad}")
            entries = len(zf.namelist())
            zf.extractall(target)
        tmp.rename(zip_path)                 # keep the ORIGINAL archive
        manifest["zip_bytes"] = zip_path.stat().st_size
        manifest["zip_sha256"] = _sha256(zip_path)
        manifest["zip_entries"] = entries
        print(f"  zip integrity OK ({entries} entries, sha256 {manifest['zip_sha256'][:16]}…)")
    except Exception as exc:  # noqa: BLE001 — fall back to the SDK's own downloader
        print(f"  direct flow failed ({type(exc).__name__}: {exc})")
        problems.append(f"direct download flow failed: {exc}")
        print("  falling back to official Version.download() …")
        try:
            v.download(format=fmt, location=str(target), overwrite=False)
            entries = sum(1 for _ in target.rglob("*"))
            manifest["zip_bytes"] = None
            manifest["zip_entries"] = None
            manifest["note"] = "downloaded via SDK Version.download(); SDK deletes the zip"
            print(f"  SDK download OK ({entries} files)")
        except Exception as exc2:  # noqa: BLE001
            problems.append(f"SDK download failed: {exc2}")
            manifest["status"] = "FAILED"
            RAW_DIR.mkdir(parents=True, exist_ok=True)
            (RAW_DIR / f"{stem}_download_manifest.json").write_text(json.dumps(manifest, indent=1))
            print(f"[FAIL] {exc2}")
            return 1

    if not target.is_dir():
        problems.append("extraction produced no directory")

    if target.is_dir():
        probs2, stats = _verify_extracted(target, v, fmt, manifest.get("zip_entries") or 0)
        problems.extend(probs2)
        manifest["stats"] = stats
        print("\ncompleteness check:")
        for s, d in stats.get("splits", {}).items():
            print(f"  {s}: {d}")
        print(f"  total images {stats.get('images_total')} / labels {stats.get('labels_total')} "
              f"| API says {manifest.get('api_images')}")
        print(f"  label probe: {stats.get('label_line_probe')}")
        # make the ORIGINAL read-only: later phases must copy, never edit
        for p in sorted(target.rglob("*"), key=lambda x: len(x.parts), reverse=True):
            try:
                p.chmod(0o555 if p.is_dir() else 0o444)
            except OSError:
                pass

    manifest["status"] = "FAILED" if problems else "OK"
    mpath = RAW_DIR / f"{stem}_download_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=1))
    print(f"\nmanifest: {mpath}")
    if problems:
        print("[FAIL] problems detected:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"[OK] dataset preserved read-only at {target}")
    print(f"     original archive at {zip_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["verify", "generate", "download"])
    ap.add_argument("--version", type=int, default=None)
    ap.add_argument("--format", default=None)
    ap.add_argument("--force", action="store_true",
                    help="generate: allow creating an additional version snapshot")
    ap.add_argument("--use-sdk", action="store_true",
                    help="use the SDK's own Version.download() instead of the "
                         "zip-preserving direct flow")
    args = ap.parse_args()

    cfg = load_env()
    missing = [k for k in ("ROBOFLOW_API_KEY", "ROBOFLOW_WORKSPACE", "ROBOFLOW_PROJECT")
               if not cfg.get(k)]
    if missing:
        print(f"[FAIL] missing in {ENV_FILE}: {missing}")
        return 1

    if args.command == "verify":
        return cmd_verify(cfg)
    if args.command == "generate":
        return cmd_generate(cfg, args.force)
    return cmd_download(cfg, args.version, args.format, args.use_sdk)


if __name__ == "__main__":
    raise SystemExit(main())
