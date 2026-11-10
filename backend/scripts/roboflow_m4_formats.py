#!/usr/bin/env python3
"""Phase 3 evidence tool: prove what mask ground truth exists (or does not).

Two independent checks against the live Roboflow API:

  1. format-list  — request a deliberately invalid export format; Roboflow
                    replies with the FULL list of formats valid for this
                    project's type. This is how we learned the project is
                    `object-detection` and offers no `-seg` format at all.
  2. coco-poly    — export COCO and count how many annotations carry a real
                    polygon under `segmentation` vs. an empty list.

Usage:
    backend/venv_m4/bin/python backend/scripts/roboflow_m4_formats.py format-list
    backend/venv_m4/bin/python backend/scripts/roboflow_m4_formats.py coco-poly

Secrets come from git-ignored `backend/.env.m4`; keys are printed masked only.
The COCO scratch copy lands in /tmp/opencode — the preserved read-only export in
`backend/datasets/m4_roboflow_raw/` is never touched.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import zipfile

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend" / "scripts"))

from roboflow_m4 import load_env, pick_key  # noqa: E402

SCRATCH = pathlib.Path("/tmp/opencode/m4_coco_probe")


def _ids() -> tuple[str, str, str]:
    cfg = load_env()
    _rf, key, masked = pick_key(cfg)
    ws = cfg["ROBOFLOW_WORKSPACE"]
    pr = cfg.get("ROBOFLOW_PROJECT", "damage-assesment-ibg3w")
    print(f"key={masked} workspace={ws} project={pr}")
    return key, ws, pr


def cmd_format_list() -> int:
    """Force Roboflow to print every format valid for this project type."""
    from roboflow.adapters import rfapi

    key, ws, pr = _ids()
    print("\n--- invalid-format probe (server returns the valid list) ---")
    try:
        rfapi.get_version_export(api_key=key, workspace_url=ws, project_url=pr,
                                 version="1", format="__not_a_real_format__")
    except Exception as exc:                       # noqa: BLE001 — expected
        print(str(exc))

    print("\n--- version metadata ---")
    v = rfapi.get_version(api_key=key, workspace_url=ws, project_url=pr, version="1")
    print("project type:", (v.get("project") or {}).get("type"))
    print("version exports:", sorted((v.get("version") or {}).get("exports") or []))
    print("classes:", json.dumps((v.get("project") or {}).get("classes"))[:400])
    print("splits:", (v.get("version") or {}).get("splits"))
    return 0


def cmd_coco_poly() -> int:
    """Count polygon vs empty `segmentation` entries in a COCO export."""
    from roboflow_m4 import _export_link

    key, ws, pr = _ids()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    zpath = SCRATCH / "m4_v1_coco.zip"

    link = _export_link(key, ws, pr, "1", "coco")
    if not link:
        print("[FAIL] no COCO export link")
        return 1
    if not zpath.exists() or zpath.stat().st_size == 0:
        import requests

        with requests.get(link, stream=True, timeout=300) as r:
            r.raise_for_status()
            with zpath.open("wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
    print(f"archive: {zpath} ({zpath.stat().st_size:,} bytes)")

    zf = zipfile.ZipFile(zpath)
    jsons = [n for n in zf.namelist() if n.endswith(".json")]
    total = poly = empty = other = 0
    cats: collections.Counter = collections.Counter()
    images = 0
    for jf in jsons:
        data = json.loads(zf.read(jf))
        names = {c["id"]: c["name"] for c in data.get("categories", [])}
        images += len(data.get("images", []))
        for ann in data.get("annotations", []):
            total += 1
            cats[names.get(ann.get("category_id"), "?")] += 1
            seg = ann.get("segmentation")
            if isinstance(seg, list) and any(isinstance(p, list) and len(p) > 4 for p in seg):
                poly += 1
            elif isinstance(seg, list) and not seg:
                empty += 1
            else:
                other += 1
    print(f"json files: {jsons}")
    print(f"images: {images}   instances: {total}")
    print(f"  polygon-bearing: {poly}")
    print(f"  empty segmentation list: {empty}")
    print(f"  bbox/other: {other}")
    print("category counts:", dict(cats.most_common()))
    verdict = "POLYGON GROUND TRUTH EXISTS" if poly else "NO polygon ground truth"
    print(f"VERDICT: {verdict}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["format-list", "coco-poly"])
    args = ap.parse_args()
    return cmd_format_list() if args.command == "format-list" else cmd_coco_poly()


if __name__ == "__main__":
    raise SystemExit(main())
