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


def ensure_backend() -> Path:
    requirements = BACKEND / "requirements.txt"
    if not requirements.is_file():
        raise RuntimeError(f"Backend requirements file is missing: {requirements}")

    env_dir = BACKEND / "venv"
    python = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    marker = env_dir / ".requirements.sha256"
    if not python.exists():
        print(f"Creating isolated backend environment: {env_dir}")
        venv.EnvBuilder(with_pip=True).create(env_dir)
    requirements_hash = sha256(requirements)
    if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != requirements_hash:
        run([str(python), "-m", "pip", "install", "--upgrade", "pip"], cwd=ROOT)
        run([str(python), "-m", "pip", "install", "-r", str(requirements)], cwd=ROOT)
        marker.write_text(requirements_hash + "\n", encoding="utf-8")
    else:
        print("Backend dependencies match the current requirements file.")
    return python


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

        backend_python = ensure_backend()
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
