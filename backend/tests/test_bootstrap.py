"""Cross-platform dependency selection for the first-run bootstrap."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("bootstrap_under_test", ROOT / "scripts" / "bootstrap.py")
assert SPEC and SPEC.loader
bootstrap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bootstrap)


def test_linux_defaults_to_the_cpu_pytorch_wheel_index():
    args = bootstrap.torch_install_args(Path("python"), cuda=False, system="Linux")
    assert args[-2:] == ["--index-url", "https://download.pytorch.org/whl/cpu"]
    assert "torch==2.5.1" in args and "torchvision==0.20.1" in args


def test_nvidia_cuda_is_an_explicit_opt_in():
    args = bootstrap.torch_install_args(Path("python"), cuda=True, system="Linux")
    assert args[-2:] == ["--index-url", "https://download.pytorch.org/whl/cu124"]


def test_apple_silicon_uses_standard_mps_capable_wheels():
    args = bootstrap.torch_install_args(Path("python"), cuda=False, system="Darwin")
    assert "--index-url" not in args


def test_cuda_is_rejected_on_unsupported_operating_system():
    import pytest

    with pytest.raises(RuntimeError, match="Linux and Windows"):
        bootstrap.torch_install_args(Path("python"), cuda=True, system="Darwin")
