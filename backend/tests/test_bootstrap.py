"""Cross-platform dependency selection for the first-run bootstrap."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("bootstrap_under_test", ROOT / "scripts" / "bootstrap.py")
assert SPEC and SPEC.loader
bootstrap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bootstrap)


def test_linux_cpu_selection_uses_the_cpu_pytorch_wheel_index():
    args = bootstrap.torch_install_args(Path("python"), cuda=False, system="Linux")
    assert args[-2:] == ["--index-url", "https://download.pytorch.org/whl/cpu"]
    assert "torch==2.5.1" in args and "torchvision==0.20.1" in args


def test_nvidia_cuda_selection_uses_the_cuda_pytorch_wheel_index():
    args = bootstrap.torch_install_args(Path("python"), cuda=True, system="Linux")
    assert args[-2:] == ["--index-url", "https://download.pytorch.org/whl/cu124"]
    assert "--force-reinstall" in args


def test_apple_silicon_uses_standard_mps_capable_wheels():
    args = bootstrap.torch_install_args(Path("python"), cuda=False, system="Darwin")
    assert "--index-url" not in args


def test_cuda_is_rejected_on_unsupported_operating_system():
    import pytest

    with pytest.raises(RuntimeError, match="Linux and Windows"):
        bootstrap.torch_install_args(Path("python"), cuda=True, system="Darwin")


def test_windows_npm_ci_uses_cmd_shell():
    cwd = Path("frontend")
    with patch.object(bootstrap.os, "name", "nt"), patch.object(
        bootstrap.subprocess, "run"
    ) as run:
        bootstrap.run(["npm", "ci", "--include=dev", "--fetch-retries=5"], cwd=cwd)

    command = run.call_args.args[0]
    assert command == [
        os.environ.get("COMSPEC", "cmd.exe"),
        "/d",
        "/s",
        "/c",
        "npm ci --include=dev --fetch-retries=5",
    ]
    assert run.call_args.kwargs["check"] is True


def test_non_windows_npm_ci_runs_without_shell():
    cwd = Path("frontend")
    with patch.object(bootstrap.os, "name", "posix"), patch.object(
        bootstrap.subprocess, "run"
    ) as run:
        bootstrap.run(["npm", "ci", "--include=dev", "--fetch-retries=5"], cwd=cwd)

    run.assert_called_once_with(
        ["npm", "ci", "--include=dev", "--fetch-retries=5"], cwd=cwd, check=True
    )


def test_supported_python_versions_do_not_relaunch():
    for version in ((3, 10), (3, 11), (3, 12)):
        assert bootstrap.supported_python_command(current_version=version, windows=False) is None


def test_python_313_relaunches_with_windows_python_launcher():
    def output(args, **kwargs):
        return "3.12\n" if "version_info" in args[-1] else "C:\\Python312\\python.exe\n"

    with patch.object(bootstrap.shutil, "which", side_effect=lambda command: "C:\\Windows\\py.exe" if command == "py" else None), patch.object(
        bootstrap.subprocess, "check_output", side_effect=output
    ) as check_output:
        command = bootstrap.supported_python_command(current_version=(3, 13), windows=True)

    assert command == ["C:\\Python312\\python.exe"]
    assert check_output.call_count == 2


def test_python_313_without_python312_fails_with_actionable_message():
    import pytest

    with patch.object(bootstrap.shutil, "which", return_value=None), pytest.raises(
        RuntimeError, match="Install Python 3.12"
    ):
        bootstrap.supported_python_command(current_version=(3, 13), windows=True)


def test_backend_venv_is_reused_only_when_python_version_matches():
    with patch.object(bootstrap.subprocess, "check_output", return_value="3.13\n"):
        assert not bootstrap.backend_venv_matches(Path("venv-python"), (3, 12))
    with patch.object(bootstrap.subprocess, "check_output", return_value="3.12\n"):
        assert bootstrap.backend_venv_matches(Path("venv-python"), (3, 12))


def test_existing_backend_environment_repairs_missing_timm(tmp_path):
    backend = tmp_path / "backend"
    env_dir = backend / "venv"
    env_dir.mkdir(parents=True)
    python = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("", encoding="utf-8")
    requirements = backend / "requirements.txt"
    requirements.write_text("timm==1.0.27\n", encoding="utf-8")
    (env_dir / ".requirements.sha256").write_text(
        f"{bootstrap.sha256(requirements)}\ncpu\n", encoding="utf-8"
    )
    (env_dir / ".torch_variant").write_text("cpu\n", encoding="utf-8")

    with patch.object(bootstrap, "BACKEND", backend), patch.object(
        bootstrap, "backend_venv_matches", return_value=True
    ), patch.object(bootstrap, "detect_torch_variant", return_value="cpu"), patch.object(
        bootstrap, "python_module_importable", side_effect=[False, True]
    ), patch.object(bootstrap, "run") as run:
        assert bootstrap.ensure_backend(cuda=False) == python

    run.assert_called_once_with(
        [str(python), "-m", "pip", "install", "timm==1.0.27"], cwd=bootstrap.ROOT
    )


def test_frontend_bootstrap_repairs_missing_vite_even_when_lock_marker_matches(tmp_path):
    frontend = tmp_path / "frontend"
    node_modules = frontend / "node_modules"
    vite = node_modules / ".bin" / ("vite.cmd" if os.name == "nt" else "vite")
    frontend.mkdir()
    (frontend / "package.json").write_text("{}", encoding="utf-8")
    lockfile = frontend / "package-lock.json"
    lockfile.write_text("{}", encoding="utf-8")
    node_modules.mkdir()
    (node_modules / ".insurai-package-lock.sha256").write_text(
        bootstrap.sha256(lockfile), encoding="utf-8"
    )

    def install(*args, **kwargs):
        if run.call_count == 1:
            raise bootstrap.subprocess.CalledProcessError(1, args[0])
        vite.parent.mkdir(parents=True)
        vite.write_text("vite shim", encoding="utf-8")
        vite_entrypoint = node_modules / "vite" / "bin" / "vite.js"
        vite_entrypoint.parent.mkdir(parents=True)
        vite_entrypoint.write_text("vite entrypoint", encoding="utf-8")

    with patch.object(bootstrap, "FRONTEND", frontend), patch.object(
        bootstrap, "run", side_effect=install
    ) as run, patch.object(bootstrap.time, "sleep") as sleep:
        bootstrap.ensure_frontend()

    assert run.call_count == 2
    assert run.call_args.args[0] == [
        "npm",
        "ci",
        "--include=dev",
        "--fetch-retries=5",
        "--fetch-retry-mintimeout=20000",
        "--fetch-retry-maxtimeout=120000",
        "--fetch-timeout=300000",
    ]
    sleep.assert_called_once_with(5)
