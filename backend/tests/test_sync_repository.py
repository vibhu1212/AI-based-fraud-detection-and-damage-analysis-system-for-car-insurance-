from __future__ import annotations

import importlib.util
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "sync_repository_under_test", ROOT / "scripts" / "sync_repository.py"
)
assert SPEC and SPEC.loader
syncer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(syncer)


def completed(args, returncode=0, stdout=""):
    return CompletedProcess(["git", *args], returncode, stdout=stdout, stderr="")


def test_skip_sync_uses_current_checkout_without_git_commands():
    with patch.dict(syncer.os.environ, {"INSURAI_SKIP_SYNC": "1"}), patch.object(syncer, "git") as git:
        assert syncer.sync_repository() is False
    git.assert_not_called()


def test_tracked_local_edits_stop_sync_without_fetching():
    with patch.dict(syncer.os.environ, {}, clear=True), patch.object(
        syncer, "git", return_value=completed(("status",), stdout=" M start.bat")
    ) as git, pytest.raises(RuntimeError, match="Tracked local changes"):
        syncer.sync_repository()
    git.assert_called_once()


def test_sync_fast_forwards_and_pulls_lfs_from_configured_upstream():
    responses = iter(
        [
            completed(("status",)),
            completed(("rev-parse",), stdout="origin/main\n"),
            completed(("fetch",)),
            completed(("merge-base",)),
            completed(("rev-parse",), stdout="111111111111\n"),
            completed(("merge",)),
            completed(("rev-parse",), stdout="222222222222\n"),
            completed(("lfs",)),
        ]
    )
    with patch.dict(syncer.os.environ, {}, clear=True), patch.object(
        syncer, "git", side_effect=lambda *args, **kwargs: next(responses)
    ) as git:
        assert syncer.sync_repository() is True

    assert git.call_args_list[-3].args == ("merge", "--ff-only", "origin/main")
    assert git.call_args_list[-1].args == ("lfs", "pull", "origin")


def test_diverged_branch_stops_without_reset_or_lfs_changes():
    responses = iter(
        [
            completed(("status",)),
            completed(("rev-parse",), stdout="origin/main\n"),
            completed(("fetch",)),
            completed(("merge-base",), returncode=1),
        ]
    )
    with patch.dict(syncer.os.environ, {}, clear=True), patch.object(
        syncer, "git", side_effect=lambda *args, **kwargs: next(responses)
    ) as git, pytest.raises(RuntimeError, match="not in origin/main"):
        syncer.sync_repository()
    assert git.call_count == 4
