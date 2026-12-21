import asyncio
import io
import threading

from PIL import Image

from app.api import modules


class _Upload:
    filename = "customer-name-phone-9876543210.jpg"
    content_type = "image/jpeg"

    def __init__(self, body: bytes):
        self.body = body

    async def read(self, limit: int = -1) -> bytes:
        return self.body if limit < 0 else self.body[:limit]


def _jpeg() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (24, 16), color=(40, 80, 120)).save(output, format="JPEG")
    return output.getvalue()


def test_module_upload_uses_anonymous_response_label_and_log(caplog, monkeypatch):
    monkeypatch.setattr(modules.settings, "DEBUG", True)
    monkeypatch.setattr(modules, "_dispatch", lambda *_args: {"status": "success"})

    result = asyncio.run(modules.process_module("M2", [_Upload(_jpeg())], model_select=None))

    assert result["filename"] == "image_1"
    assert result["execution_scope"] == "module_only"
    assert result["dependency_modules"] == []
    assert "customer-name-phone-9876543210.jpg" not in caplog.text


def test_module_test_execution_scope_lists_upstream_work():
    from app.pipeline.orchestrator import PipelineOrchestrator

    assert modules.MODULE_TEST_DEPENDENCIES["M4"] == ["M2", "M3"]
    assert modules.MODULE_TEST_DEPENDENCIES["M5"] == ["M2", "M3", "M4"]
    assert modules.MODULE_TEST_DEPENDENCIES["M7"] == PipelineOrchestrator.DEFAULT_MODULES[:-1]


def test_module_response_identifies_upstream_execution(monkeypatch):
    monkeypatch.setattr(modules.settings, "DEBUG", True)
    monkeypatch.setattr(modules, "_dispatch", lambda *_args: {"status": "success"})

    result = asyncio.run(modules.process_module("M4", [_Upload(_jpeg())], model_select=None))

    assert result["execution_scope"] == "module_plus_dependencies"
    assert result["dependency_modules"] == ["M2", "M3"]


def test_module_inference_runs_off_the_event_loop(monkeypatch):
    monkeypatch.setattr(modules.settings, "DEBUG", True)
    event_loop_thread = threading.get_ident()
    worker_threads = []

    def dispatch(*_args):
        worker_threads.append(threading.get_ident())
        return {"status": "success"}

    monkeypatch.setattr(modules, "_dispatch", dispatch)
    asyncio.run(modules.process_module("M2", [_Upload(_jpeg())], model_select=None))

    assert worker_threads and worker_threads[0] != event_loop_thread
