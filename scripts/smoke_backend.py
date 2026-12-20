#!/usr/bin/env python3
"""Start the isolated backend and verify its local health endpoints."""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
PYTHON = BACKEND / ("venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python")
BASE_URL = "http://127.0.0.1:8000"


def wait_for_health(process: subprocess.Popen[bytes], timeout_seconds: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            output, _ = process.communicate()
            detail = output.decode("utf-8", errors="replace").strip()
            suffix = f":\n{detail}" if detail else " (no startup output)"
            raise RuntimeError(f"Backend exited during startup (code {process.returncode}){suffix}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.5)
    raise RuntimeError("Backend health endpoint did not become ready within 60 seconds")


def main() -> int:
    if not PYTHON.is_file():
        print(f"Isolated backend Python is missing: {PYTHON}", file=sys.stderr)
        return 1

    process = subprocess.Popen(
        [
            str(PYTHON),
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        cwd=BACKEND,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        wait_for_health(process)
        for path in ("/health", "/api/health"):
            with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=5) as response:
                if response.status != 200:
                    raise RuntimeError(f"{path} returned HTTP {response.status}")
            print(f"OK {path}")
        return 0
    except Exception as exc:
        print(f"Backend smoke test failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
