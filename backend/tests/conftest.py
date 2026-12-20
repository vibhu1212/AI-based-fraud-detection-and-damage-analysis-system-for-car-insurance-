"""Shared fixtures for the AISA backend test suite.

The suite is run from the ``backend`` directory:

    cd backend && python -m pytest tests/ -q

``backend/`` is inserted into ``sys.path`` because the FastAPI app uses
absolute imports of the form ``from app.api import ...`` (mirroring what
``backend/app/main.py`` does at runtime).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# API test endpoints and app lifespan are exercised in explicit local-dev mode.
os.environ.setdefault("DEBUG", "true")

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Absolute path of the repository root."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def app():
    """The FastAPI application object (imported lazily so path setup wins)."""
    from app.main import app as fastapi_app  # noqa: WPS433

    return fastapi_app


@pytest.fixture(scope="session")
def client(app):
    """A TestClient bound to the app; startup/shutdown hooks run once."""
    from fastapi.testclient import TestClient

    with TestClient(app) as test_client:
        yield test_client
