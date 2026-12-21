#!/usr/bin/env python3
"""Wait until the local backend health endpoint responds successfully."""
from __future__ import annotations

import argparse
import time
import urllib.error
import urllib.request


def wait_for_backend(timeout: float = 60.0, interval: float = 0.5) -> bool:
    deadline = time.monotonic() + timeout
    last_error = "no response"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
                if response.status == 200:
                    print("Backend health check passed at http://127.0.0.1:8000/health")
                    return True
                last_error = f"HTTP {response.status}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = str(exc)
        time.sleep(interval)
    print(f"Backend did not become healthy within {timeout:g}s ({last_error}).")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    return 0 if wait_for_backend(timeout=args.timeout) else 1


if __name__ == "__main__":
    raise SystemExit(main())
