#!/usr/bin/env python3
"""Safely fast-forward the checkout and fetch current Git LFS objects."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, text=True, capture_output=True, check=False
    )
    if check and result.returncode:
        message = result.stderr.strip() or result.stdout.strip() or f"git {' '.join(args)} failed"
        raise RuntimeError(message)
    return result


def sync_repository() -> bool:
    """Fast-forward from the configured upstream and pull its LFS objects.

    Return True when the Git checkout advanced. Local tracked edits and diverged
    branches fail closed; no reset, stash, or force operation is performed.
    """
    if os.environ.get("INSURAI_SKIP_SYNC", "").strip().lower() in {"1", "true", "yes"}:
        print("INSURAI_SKIP_SYNC is set; using the current checkout and local models.")
        return False

    dirty = git("status", "--porcelain", "--untracked-files=no").stdout.strip()
    if dirty:
        raise RuntimeError(
            "Tracked local changes prevent automatic update. Commit or move those changes, "
            "or set INSURAI_SKIP_SYNC=1 to launch this checkout without syncing."
        )

    upstream_result = git(
        "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}", check=False
    )
    if upstream_result.returncode:
        raise RuntimeError(
            "This checkout has no upstream branch. Clone the repository with Git, "
            "or set INSURAI_SKIP_SYNC=1 to launch without syncing."
        )
    upstream = upstream_result.stdout.strip()
    if "/" not in upstream:
        raise RuntimeError(f"Could not determine upstream remote from {upstream!r}")
    remote, _branch = upstream.split("/", 1)

    print(f"Syncing code and Git LFS assets from {upstream} ...", flush=True)
    git("fetch", "--prune", remote)
    behind = git("merge-base", "--is-ancestor", "HEAD", upstream, check=False)
    if behind.returncode not in (0, 1):
        raise RuntimeError(f"Could not compare this checkout with {upstream}")
    if behind.returncode == 1:
        raise RuntimeError(
            f"Local branch has commits that are not in {upstream}; automatic sync stopped. "
            "Resolve the branch manually or set INSURAI_SKIP_SYNC=1 to use it as-is."
        )

    old_head = git("rev-parse", "HEAD").stdout.strip()
    git("merge", "--ff-only", upstream)
    new_head = git("rev-parse", "HEAD").stdout.strip()
    git("lfs", "pull", remote)
    if old_head == new_head:
        print("Code is current; Git LFS assets are synchronized.")
        return False
    print(f"Updated code: {old_head[:12]} -> {new_head[:12]}; Git LFS assets synchronized.")
    return True


def main() -> int:
    try:
        sync_repository()
        return 0
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Repository sync failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
