#!/usr/bin/env python3
"""Report InsurAI environment readiness without loading models or secrets."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def command_version(command: str, args: list[str]) -> str | None:
    executable = shutil.which(command)
    if not executable:
        return None
    try:
        result = subprocess.run([executable, *args], capture_output=True, text=True, timeout=10)
        output = (result.stdout or result.stderr).strip().splitlines()
        return output[0] if output else f"exit={result.returncode}"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"error: {type(exc).__name__}"


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def torch_runtime() -> dict:
    """Report the installed wheel and whether this interpreter can use CUDA."""
    try:
        import torch

        available = bool(torch.cuda.is_available())
        return {
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cuda_available": available,
            "gpu_name": torch.cuda.get_device_name(0) if available else None,
        }
    except Exception as exc:
        return {"version": package_version("torch"), "cuda_build": None,
                "cuda_available": False, "gpu_name": None,
                "error": type(exc).__name__}


def check_health(url: str, timeout: float) -> dict:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return {"status": "reachable", "http_status": response.status}
    except urllib.error.HTTPError as exc:
        return {"status": "http_error", "http_status": exc.code}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"status": "unreachable", "reason": type(exc).__name__}


def huggingface_cache_status(model_id: str) -> str:
    cache_root = Path(os.environ.get(
        "HUGGINGFACE_HUB_CACHE",
        str(Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"),
    ))
    repo_dir = cache_root / ("models--" + model_id.replace("/", "--"))
    return "present" if repo_dir.is_dir() else "not_found"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-health", action="store_true", help="probe a running local backend health endpoint")
    parser.add_argument("--health-url", default="http://127.0.0.1:8000/health")
    parser.add_argument("--timeout", type=float, default=3.0)
    args = parser.parse_args()

    try:
        from setup_models import load_registry, valid_model

        registry = json.loads((ROOT / "model_registry.json").read_text(encoding="utf-8"))
        models = load_registry()
        model_checks = []
        for model in models:
            path = ROOT / "backend" / "models" / model["filename"]
            ok, reason = valid_model(path, model)
            model_checks.append({"module": model["module"], "filename": model["filename"],
                                 "required": model["required"], "status": reason if ok else "missing_or_invalid"})
            for alias_name in model.get("aliases", []):
                alias_ok, alias_reason = valid_model(path.parent / alias_name, model)
                model_checks.append({"module": model["module"], "filename": alias_name,
                                     "required": model["required"], "alias_for": model["filename"],
                                     "status": alias_reason if alias_ok else "missing_or_invalid"})
    except Exception as exc:
        model_checks = []
        registry_error = f"{type(exc).__name__}: {exc}"
    else:
        registry_error = None

    packages = {name: package_version(name) for name in
                ("fastapi", "uvicorn", "torch", "ultralytics", "opencv-python-headless", "transformers", "timm")}
    required_models_ready = bool(model_checks) and all(
        item["status"] == "verified" for item in model_checks if item["required"]
    )
    external_assets = {}
    for item in registry.get("external_models", []) if not registry_error else []:
        model_id = item["model_id"]
        external_assets[item["module"]] = {
            "primary_model_id": model_id,
            "revision": item.get("revision"),
            "license_status": item.get("license_status", "unresolved"),
            "redistribution_authorized": bool(item.get("redistribution_authorized", False)),
            "primary_cache": huggingface_cache_status(model_id),
            "source_url": item.get("source_url"),
        }
    report = {
        "repository_root": str(ROOT),
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine(), "python": platform.python_version(),
                     "logical_cpus": os.cpu_count()},
        "commands": {"node": command_version("node", ["--version"]),
                     "npm": command_version("npm", ["--version"]),
                     "nvidia_gpu": command_version("nvidia-smi", [
                         "--query-gpu=name,memory.total", "--format=csv,noheader"
                     ])},
        "python_packages": packages,
        "torch_runtime": torch_runtime(),
        "model_registry": {"status": "error" if registry_error else
                           "local_ready" if required_models_ready else "required_models_missing_or_invalid",
                           "error": registry_error, "models": model_checks},
        "external_model_assets": external_assets,
        "configuration": {"env_example_present": (ROOT / "backend" / ".env.example").is_file(),
                          "local_env_present": (ROOT / "backend" / ".env").is_file()},
        "backend_health": check_health(args.health_url, args.timeout) if args.check_health else
                          {"status": "not_checked", "hint": "pass --check-health to probe a running backend"},
        "scope": "diagnostic only; does not install packages, load models, or validate inference accuracy",
    }
    print(json.dumps(report, indent=2))
    return 1 if registry_error or not required_models_ready else 0


if __name__ == "__main__":
    raise SystemExit(main())
