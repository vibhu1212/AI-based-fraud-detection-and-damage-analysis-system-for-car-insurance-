from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "wait_for_backend_under_test", ROOT / "scripts" / "wait_for_backend.py"
)
assert SPEC and SPEC.loader
waiter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(waiter)


def test_health_wait_returns_when_backend_responds_200():
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch.object(waiter.urllib.request, "urlopen", return_value=Response()):
        assert waiter.wait_for_backend(timeout=0.1, interval=0) is True


def test_health_wait_returns_false_after_backend_stays_unavailable():
    with patch.object(waiter.urllib.request, "urlopen", side_effect=OSError("refused")), patch.object(
        waiter.time, "monotonic", side_effect=[0.0, 1.0]
    ), patch.object(waiter.time, "sleep"):
        assert waiter.wait_for_backend(timeout=0.5, interval=0) is False
