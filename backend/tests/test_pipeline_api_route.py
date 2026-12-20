import asyncio
import sys
import threading
import types

import cv2
import numpy as np
import pytest
from fastapi import HTTPException

from app.api import pipeline_api


@pytest.fixture(autouse=True)
def _enable_dev_route(monkeypatch):
    monkeypatch.setattr(pipeline_api.settings, "DEBUG", True)


class _Upload:
    def __init__(self, body, content_type="image/jpeg", filename="sample.jpg"):
        self.body = body
        self.content_type = content_type
        self.filename = filename

    async def read(self, _limit=None):
        return self.body if _limit is None else self.body[:_limit]


def _jpeg():
    ok, data = cv2.imencode(".jpg", np.zeros((24, 32, 3), dtype=np.uint8))
    assert ok
    return data.tobytes()


def test_pipeline_route_passes_validated_payload_to_orchestrator(monkeypatch):
    class FakeOrchestrator:
        def run(self, image, **kwargs):
            assert image.shape == (24, 32, 3)
            assert kwargs["image_bytes"] == _jpeg()
            assert kwargs["modules"] == ["M0", "M2"]
            return {"status": "success", "modules_executed": ["M0", "M2"]}

    monkeypatch.setattr(pipeline_api, "PIPELINE_ADMISSION_TIMEOUT_SEC", 0.05)
    monkeypatch.setitem(
        sys.modules,
        "app.pipeline.orchestrator",
        types.SimpleNamespace(PipelineOrchestrator=FakeOrchestrator),
    )
    result = asyncio.run(
        pipeline_api.run_pipeline([_Upload(_jpeg())], modules="m0,M2", m3_model=None)
    )

    assert result["status"] == "success"
    assert result["modules_executed"] == ["M0", "M2"]
    assert result["filename"] == "sample.jpg"


def test_pipeline_route_rejects_bad_payload_before_orchestrator(monkeypatch):
    class ShouldNotRun:
        def __init__(self):
            raise AssertionError("orchestrator must not load for invalid image data")

    monkeypatch.setattr(pipeline_api, "PIPELINE_ADMISSION_TIMEOUT_SEC", 0.05)
    monkeypatch.setitem(
        sys.modules,
        "app.pipeline.orchestrator",
        types.SimpleNamespace(PipelineOrchestrator=ShouldNotRun),
    )
    with pytest.raises(HTTPException) as error:
        asyncio.run(
            pipeline_api.run_pipeline([_Upload(b"not an image")], modules=None, m3_model=None)
        )

    assert error.value.status_code == 400


def test_pipeline_route_rejects_more_than_ten_files():
    files = [_Upload(_jpeg(), filename=f"{i}.jpg") for i in range(11)]
    with pytest.raises(HTTPException) as error:
        asyncio.run(pipeline_api.run_pipeline(files, modules=None, m3_model=None))
    assert error.value.status_code == 413


def test_cancelled_request_keeps_admission_until_worker_finishes(monkeypatch):
    worker_started = threading.Event()
    worker_finish = threading.Event()

    class BlockingOrchestrator:
        def run(self, image, **kwargs):
            worker_started.set()
            worker_finish.wait(timeout=5)
            return {"status": "success"}

    monkeypatch.setattr(pipeline_api, "PIPELINE_ADMISSION_TIMEOUT_SEC", 0.05)
    monkeypatch.setitem(
        sys.modules,
        "app.pipeline.orchestrator",
        types.SimpleNamespace(PipelineOrchestrator=BlockingOrchestrator),
    )

    async def scenario():
        request_task = asyncio.create_task(
            pipeline_api.run_pipeline([_Upload(_jpeg())], modules=None, m3_model=None)
        )
        assert await asyncio.to_thread(worker_started.wait, 1)
        request_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request_task

        # The response task was cancelled, but the thread still owns the GPU slot.
        assert pipeline_api._PIPELINE_ADMISSION.locked()
        second = await pipeline_api.run_pipeline([_Upload(_jpeg())], modules=None, m3_model=None)
        assert second["status"] == "busy"

        worker_finish.set()
        for _ in range(50):
            if not pipeline_api._PIPELINE_ADMISSION.locked():
                break
            await asyncio.sleep(0.01)
        assert not pipeline_api._PIPELINE_ADMISSION.locked()

    try:
        asyncio.run(scenario())
    finally:
        worker_finish.set()
