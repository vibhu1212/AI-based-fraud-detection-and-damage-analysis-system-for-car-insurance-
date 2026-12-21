#!/usr/bin/env python3
"""Prepare the local InsurAI backend/frontend environments.

This command fails before dependency installation if required model assets are
not present and checksum-valid. It cannot supply missing weights until approved
institutional URLs are recorded in ``model_registry.json``.
"""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
import socket
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
FRONTEND = ROOT / "frontend"


def run(args: list[str], *, cwd: Path) -> None:
    print("+", " ".join(str(arg) for arg in args), flush=True)
    # npm is exposed as npm.cmd on Windows. CreateProcess cannot launch a .cmd
    # file directly, so route that one command through cmd.exe without using a
    # shell for any other installer subprocess.
    if os.name == "nt" and args[:2] == ["npm", "ci"]:
        subprocess.run(
            [os.environ.get("COMSPEC", "cmd.exe"), "/d", "/s", "/c", "npm ci"],
            cwd=cwd,
            check=True,
        )
        return
    subprocess.run(args, cwd=cwd, check=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_prerequisites() -> None:
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10 or newer is required")
    for command in ("node", "npm"):
        if not shutil.which(command):
            raise RuntimeError(f"{command} is required; install Node.js 18 or newer")
    node_version = subprocess.check_output(["node", "--version"], text=True, timeout=10).strip()
    try:
        node_major = int(node_version.lstrip("v").split(".", 1)[0])
    except ValueError as exc:
        raise RuntimeError(f"Could not read Node.js version: {node_version!r}") from exc
    if node_major < 18:
        raise RuntimeError(f"Node.js 18 or newer is required; found {node_version}")
    print(f"Platform: {platform.system()} {platform.machine()}; Python {platform.python_version()}")


def ensure_backend(cuda: bool | None = None) -> Path:
    requirements = BACKEND / "requirements.txt"
    if not requirements.is_file():
        raise RuntimeError(f"Backend requirements file is missing: {requirements}")

    env_dir = BACKEND / "venv"
    python = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    marker = env_dir / ".requirements.sha256"
    torch_marker = env_dir / ".torch_variant"
    if not python.exists():
        print(f"Creating isolated backend environment: {env_dir}")
        venv.EnvBuilder(with_pip=True).create(env_dir)
    requirements_hash = sha256(requirements)
    if cuda is None:
        # Prefer CUDA whenever the host exposes an NVIDIA GPU. Keep explicit
        # --cpu/--cuda flags available for controlled installs and portability.
        cuda = platform.system() in {"Linux", "Windows"} and shutil.which("nvidia-smi") is not None
    variant = "cuda" if cuda else "cpu"
    if cuda and not shutil.which("nvidia-smi"):
        raise RuntimeError("CUDA setup was requested, but nvidia-smi was not found")
    installed_variant = detect_torch_variant(python) if python.exists() else None
    marker_value = f"{requirements_hash}\n{variant}"
    if (
        not marker.is_file()
        or marker.read_text(encoding="utf-8").strip() != marker_value
        or not torch_marker.is_file()
        or torch_marker.read_text(encoding="utf-8").strip() != variant
        or installed_variant != variant
    ):
        run([str(python), "-m", "pip", "install", "--upgrade", "pip"], cwd=ROOT)
        run(torch_install_args(python, cuda=cuda), cwd=ROOT)
        installed_variant = detect_torch_variant(python)
        if installed_variant != variant:
            raise RuntimeError(
                f"Requested the {variant} PyTorch build, but installed build reports {installed_variant}"
            )
        run([str(python), "-m", "pip", "install", "-r", str(requirements)], cwd=ROOT)
        marker.write_text(marker_value + "\n", encoding="utf-8")
        torch_marker.write_text(variant + "\n", encoding="utf-8")
    else:
        print("Backend dependencies match the current requirements file.")
    return python


def detect_torch_variant(python: Path) -> str | None:
    """Return the installed PyTorch CPU/CUDA wheel variant, if importable."""
    try:
        result = subprocess.check_output(
            [str(python), "-c", "import torch; print('cuda' if torch.version.cuda else 'cpu')"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    variant = result.strip()
    return variant if variant in {"cpu", "cuda"} else None


def ensure_frontend() -> None:
    package = FRONTEND / "package.json"
    lockfile = FRONTEND / "package-lock.json"
    if not package.is_file() or not lockfile.is_file():
        raise RuntimeError("Frontend npm package.json/package-lock.json are required")
    marker = FRONTEND / "node_modules" / ".insurai-package-lock.sha256"
    lock_hash = sha256(lockfile)
    if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != lock_hash:
        run(["npm", "ci"], cwd=FRONTEND)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(lock_hash + "\n", encoding="utf-8")
    else:
        print("Frontend dependencies match package-lock.json.")


def torch_install_args(python: Path, *, cuda: bool, system: str | None = None) -> list[str]:
    """Build a reproducible CPU/MPS or NVIDIA CUDA PyTorch install command."""
    system = system or platform.system()
    # pip considers +cpu and +cu124 builds equal against the public version
    # pins. Force replacement or a CPU environment can silently survive a CUDA request.
    args = [str(python), "-m", "pip", "install", "--force-reinstall", "torch==2.5.1", "torchvision==0.20.1"]
    if system in {"Linux", "Windows"}:
        wheel_channel = "cu124" if cuda else "cpu"
        args.extend(["--index-url", f"https://download.pytorch.org/whl/{wheel_channel}"])
    elif cuda:
        raise RuntimeError("The NVIDIA CUDA PyTorch build is supported only on Linux and Windows")
    return args
def check_ports() -> None:
    busy = []
    for port in (8000, 5173):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                busy.append(port)
        except OSError:
            pass
    if busy:
        raise RuntimeError(f"Required port(s) already have a listener: {', '.join(map(str, busy))}; stop it yourself and retry")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ports-only", action="store_true", help="check launch ports without installing anything")
    parser.add_argument("--check-only", action="store_true", help="check prerequisites, models, and packages without installing")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--cuda", action="store_true", help="install the NVIDIA CUDA 12.4 PyTorch build")
    variant.add_argument("--cpu", action="store_true", help="install the CPU PyTorch build even when an NVIDIA GPU is present")
    args = parser.parse_args()
    try:
        if args.ports_only:
            check_ports()
            print("Ports 8000 and 5173 are available.")
            return 0
        check_prerequisites()
        # This check is intentionally first: a fresh clone must not spend time
        # installing a large ML stack before learning that model access is blocked.
        model_args = [sys.executable, str(ROOT / "scripts" / "setup_models.py")]
        if args.check_only:
            model_args.append("--audit-only")
        run(model_args, cwd=ROOT)
        if args.check_only:
            run([sys.executable, str(ROOT / "scripts" / "diagnose.py")], cwd=ROOT)
            return 0

        env_file = BACKEND / ".env"
        example = BACKEND / ".env.example"
        if not env_file.exists() and example.is_file():
            shutil.copyfile(example, env_file)
            print("Created backend/.env from backend/.env.example; review configuration before deployment.")

        backend_python = ensure_backend(cuda=True if args.cuda else False if args.cpu else None)
        ensure_frontend()
        run([str(backend_python), str(ROOT / "scripts" / "diagnose.py")], cwd=ROOT)
        print("Local setup checks passed. M5 may still need its external Hugging Face cache/network on first use.")
        print("Start the app with ./start.sh or start.bat.")
        return 0
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Setup failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
