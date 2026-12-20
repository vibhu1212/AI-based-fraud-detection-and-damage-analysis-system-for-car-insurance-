"""Fail-closed checks for development-only model routes and deployment secrets."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException


def test_production_settings_reject_development_jwt_secret():
    from app.config import Settings, validate_production_settings

    config = Settings(
        DEBUG=False, CORS_ORIGINS=["https://claims.example.org"], _env_file=None
    )
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        validate_production_settings(config)


def test_production_settings_reject_wildcard_cors():
    from app.config import Settings, validate_production_settings

    config = Settings(
        DEBUG=False,
        JWT_SECRET_KEY="x" * 48,
        CORS_ORIGINS=["*"],
    )
    with pytest.raises(RuntimeError, match="CORS_ORIGINS"):
        validate_production_settings(config)


def test_production_settings_accept_explicit_secret_and_origins():
    from app.config import Settings, validate_production_settings

    config = Settings(
        DEBUG=False,
        JWT_SECRET_KEY="x" * 48,
        CORS_ORIGINS=["https://claims.example.org"],
    )
    validate_production_settings(config)


def test_pipeline_inference_endpoint_is_disabled_when_not_in_debug(monkeypatch):
    from app.api import pipeline_api

    monkeypatch.setattr(pipeline_api.settings, "DEBUG", False)
    with pytest.raises(HTTPException) as error:
        asyncio.run(pipeline_api.run_pipeline([], modules=None, m3_model=None))
    assert error.value.status_code == 404


def test_module_inference_endpoint_is_disabled_when_not_in_debug(monkeypatch):
    from app.api import modules

    monkeypatch.setattr(modules.settings, "DEBUG", False)
    with pytest.raises(HTTPException) as error:
        asyncio.run(modules.process_module("M2", [], model_select=None))
    assert error.value.status_code == 404
