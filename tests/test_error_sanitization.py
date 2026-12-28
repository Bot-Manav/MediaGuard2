"""Regression tests for SEC-35: sanitized user-facing error handling."""

import ast
import importlib
import pathlib
import sys
import types
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _FakeRequestException(Exception):
    pass


def _load_engine():
    fake_requests = types.SimpleNamespace(
        RequestException=_FakeRequestException,
        post=mock.Mock(),
    )
    with mock.patch.dict(sys.modules, {"requests": fake_requests}):
        mod = importlib.import_module("modules.ai_analysis")
        mod = importlib.reload(mod)
    return mod.AIAnalysisEngine, fake_requests


def test_app_does_not_render_tracebacks():
    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "traceback" for alias in node.names)
        if isinstance(node, ast.Attribute):
            assert node.attr != "format_exc"


def test_text_request_error_is_sanitized():
    engine_cls, fake_requests = _load_engine()
    secret_url = "https://internal-endpoint.example.invalid/contentsafety/text:analyze"
    fake_requests.post.side_effect = _FakeRequestException(f"Connection failed for {secret_url}")

    engine = engine_cls(
        content_safety_endpoint="https://internal-endpoint.example.invalid",
        content_safety_key="placeholder-key-for-unit-test",
    )
    result = engine.analyze(text="sample text")

    assert result["text"]["analysis_failed"] is True
    assert secret_url not in result["text"]["error"]
    assert "Connection failed" not in result["text"]["error"]


def test_image_request_error_is_sanitized():
    engine_cls, fake_requests = _load_engine()
    secret_url = "https://internal-endpoint.example.invalid/contentsafety/image:analyze"
    fake_requests.post.side_effect = _FakeRequestException(f"Timeout calling {secret_url}")

    engine = engine_cls(
        content_safety_endpoint="https://internal-endpoint.example.invalid",
        content_safety_key="placeholder-key-for-unit-test",
    )
    result = engine.analyze(image=b"\x89PNG\r\n\x1a\n")

    assert result["image"]["analysis_failed"] is True
    assert secret_url not in result["image"]["error"]
    assert "Timeout calling" not in result["image"]["error"]


def test_image_read_error_is_sanitized():
    engine_cls, _ = _load_engine()

    class _BadReader:
        def seek(self, _pos):
            pass

        def read(self):
            raise OSError("C:\\secret\\local\\path\\file.png")

    engine = engine_cls(
        content_safety_endpoint="https://internal-endpoint.example.invalid",
        content_safety_key="placeholder-key-for-unit-test",
    )
    result = engine.analyze(image=_BadReader())

    assert result["image"]["analysis_failed"] is True
    assert "secret" not in result["image"]["error"].lower()
    assert "C:\\" not in result["image"]["error"]


def test_fatal_analysis_error_is_sanitized():
    engine_cls, _ = _load_engine()
    engine = engine_cls(
        content_safety_endpoint="https://internal-endpoint.example.invalid",
        content_safety_key="placeholder-key-for-unit-test",
    )
    with mock.patch.object(engine, "_analyze_text", side_effect=RuntimeError("internal-boom-detail")):
        result = engine.analyze(text="sample text")

    assert result["analysis_failed"] is True
    assert "internal-boom-detail" not in result["error"]
