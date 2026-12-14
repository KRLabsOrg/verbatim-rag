"""Tests for API HTTP status code mapping and streaming error events."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import httpx
import openai
import pytest
from verbatim_core import (
    Chunk,
    ConfigurationError,
    InvalidInputError,
    UpstreamError,
)
from verbatim_core.llm_client import LLMClient
from verbatim_core.templates import TemplateManager

SECRET_MSG = "PROVIDER_SECRET: upstream error for sensitive prompt"
INTERNAL_MSG = "INTERNAL_SECRET: sensitive database detail"


@dataclass
class _StubSearchResult:
    """Minimal search result matching VerbatimRAG's retrieval contract."""

    chunk: Chunk

    def to_chunk(self) -> Chunk:
        return self.chunk


class _StubIndex:
    """Minimal in-memory index returning one deterministic chunk."""

    def query(self, text: str, k: int = 5, **kwargs) -> list[_StubSearchResult]:
        return [_StubSearchResult(Chunk(id="chunk-1", text="Verbatim facts live here."))]


class _FailingLLMClient(LLMClient):
    """Stub LLMClient whose sync and async completion paths raise a preset exception."""

    def __init__(self, error: Exception, model: str = "stub-model") -> None:
        self.model = model
        self.temperature = 0.0
        self._error = error

    def completion(self, prompt: str, **kwargs):
        raise self._error

    async def completion_async(self, prompt: str, **kwargs):
        raise self._error


def _install_failing_dependencies(error: Exception) -> None:
    """Wire all API route dependencies to use a VerbatimRAG/Transformer backed by a failing client."""
    from api.app import app
    from api.dependencies import (
        build_transformer,
        get_api_service,
        get_rag_instance,
        get_transformer,
    )
    from api.services.rag_service import APIService
    from verbatim_rag import VerbatimRAG

    llm_client = _FailingLLMClient(error)
    transformer = build_transformer(llm_client)
    rag = VerbatimRAG(index=_StubIndex(), transformer=transformer)
    service = APIService(rag, TemplateManager(llm_client=llm_client, default_mode="contextual"))

    app.dependency_overrides[get_transformer] = lambda: transformer
    app.dependency_overrides[get_rag_instance] = lambda: rag
    app.dependency_overrides[get_api_service] = lambda: service


@pytest.fixture
def client(monkeypatch):
    pytest.importorskip("verbatim_rag")
    pytest.importorskip("fastapi")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    from fastapi.testclient import TestClient

    from api.app import app

    with TestClient(app) as test_client:
        try:
            yield test_client
        finally:
            app.dependency_overrides.clear()


def _route_payload(route: str) -> dict:
    if route == "/api/transform/verbatim":
        return {
            "question": "What lives here?",
            "context": [{"content": "Verbatim facts live here."}],
        }
    return {"question": "What lives here?"}


ROUTES = [
    "/api/query",
    "/api/query_async",
    "/api/query/async",
    "/api/transform/verbatim",
]

ERROR_CASES = [
    pytest.param(
        UpstreamError(
            SECRET_MSG,
            code="rate_limited",
            service="llm",
            retryable=True,
            retry_after=12.0,
        ),
        503,
        "rate_limited",
        "12",
        id="upstream_retryable_rate_limited_with_retry_after",
    ),
    pytest.param(
        UpstreamError(
            SECRET_MSG,
            code="rate_limited",
            service="llm",
            retryable=True,
            retry_after=1.2,
        ),
        503,
        "rate_limited",
        "2",
        id="upstream_retryable_fractional_retry_after_ceils",
    ),
    pytest.param(
        UpstreamError(
            SECRET_MSG,
            code="timeout",
            service="llm",
            retryable=True,
        ),
        503,
        "timeout",
        None,
        id="upstream_retryable_timeout_without_retry_after",
    ),
    pytest.param(
        UpstreamError(
            SECRET_MSG,
            code="connection_failed",
            service="llm",
            retryable=True,
        ),
        503,
        "connection_failed",
        None,
        id="upstream_retryable_connection_failed",
    ),
    pytest.param(
        UpstreamError(
            SECRET_MSG,
            code="request_rejected",
            service="llm",
            retryable=False,
            retry_after=9.0,
        ),
        502,
        "request_rejected",
        None,
        id="upstream_non_retryable_bad_gateway",
    ),
    pytest.param(
        InvalidInputError("Question contains unsupported control tokens", code="invalid_input"),
        400,
        "invalid_input",
        None,
        id="invalid_input_bad_request",
    ),
    pytest.param(
        ConfigurationError(SECRET_MSG, code="authentication_failed"),
        500,
        "authentication_failed",
        None,
        id="configuration_error_internal_server_error",
    ),
    pytest.param(
        RuntimeError(INTERNAL_MSG),
        500,
        "internal_error",
        None,
        id="unexpected_exception_internal_error",
    ),
]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    ("error", "expected_status", "expected_code", "expected_retry_after"), ERROR_CASES
)
def test_api_routes_map_errors_by_type_and_keep_code(
    client,
    caplog,
    route: str,
    error: Exception,
    expected_status: int,
    expected_code: str,
    expected_retry_after: str | None,
):
    caplog.set_level(logging.ERROR)
    _install_failing_dependencies(error)

    response = client.post(route, json=_route_payload(route))

    assert response.status_code == expected_status
    body = response.json()
    assert body["code"] == expected_code

    if expected_retry_after is None:
        assert "retry-after" not in response.headers
    else:
        assert response.headers.get("retry-after") == expected_retry_after

    assert SECRET_MSG not in response.text
    assert INTERNAL_MSG not in response.text
    if isinstance(error, InvalidInputError):
        assert body["detail"] == str(error)

    error_logs = "\n".join(r.getMessage() for r in caplog.records if r.levelname == "ERROR")
    assert SECRET_MSG not in error_logs
    assert INTERNAL_MSG not in error_logs


@pytest.mark.parametrize(
    "route",
    [
        "/api/query",
        "/api/query_async",
        "/api/query/async",
        "/api/query/stream",
    ],
)
def test_query_routes_reject_blank_question_with_400_and_invalid_input_code(client, route: str):
    _install_failing_dependencies(RuntimeError("should not run"))

    response = client.post(route, json={"question": "   "})

    assert response.status_code == 400
    assert response.json() == {"detail": "Question cannot be empty", "code": "invalid_input"}


def test_real_llm_client_rate_limit_maps_to_503_with_retry_after(client):
    from api.app import app
    from api.dependencies import build_transformer, get_api_service, get_rag_instance
    from api.services.rag_service import APIService
    from verbatim_rag import VerbatimRAG

    class _SyncCompletions:
        def create(self, **kwargs):
            req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
            resp = httpx.Response(429, headers={"Retry-After": "7"}, request=req)
            raise openai.RateLimitError(SECRET_MSG, response=resp, body=None)

    class _SyncChat:
        completions = _SyncCompletions()

    class _FakeOpenAI:
        chat = _SyncChat()

    llm_client = LLMClient(model="stub-model")
    llm_client.client = _FakeOpenAI()
    transformer = build_transformer(llm_client)
    rag = VerbatimRAG(index=_StubIndex(), transformer=transformer)
    service = APIService(rag, TemplateManager(llm_client=llm_client, default_mode="contextual"))

    app.dependency_overrides[get_rag_instance] = lambda: rag
    app.dependency_overrides[get_api_service] = lambda: service

    response = client.post("/api/query", json={"question": "What lives here?"})

    assert response.status_code == 503
    assert response.headers.get("retry-after") == "7"
    body = response.json()
    assert body["code"] == "rate_limited"
    assert SECRET_MSG not in response.text


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (
            UpstreamError(
                SECRET_MSG,
                code="rate_limited",
                service="llm",
                retryable=True,
                retry_after=5.0,
            ),
            "rate_limited",
        ),
        (
            UpstreamError(
                SECRET_MSG,
                code="request_rejected",
                service="llm",
                retryable=False,
            ),
            "request_rejected",
        ),
        (
            InvalidInputError("Bad streaming input", code="invalid_input"),
            "invalid_input",
        ),
        (
            ConfigurationError(SECRET_MSG, code="authentication_failed"),
            "authentication_failed",
        ),
        (
            RuntimeError(INTERNAL_MSG),
            "internal_error",
        ),
    ],
)
def test_stream_route_keeps_sending_error_event_with_code(
    client, error: Exception, expected_code: str
):
    _install_failing_dependencies(error)

    response = client.post("/api/query/stream", json={"question": "What lives here?"})

    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert [event["type"] for event in events] == ["documents", "error"]
    error_event = events[-1]
    assert error_event["code"] == expected_code
    assert error_event["done"] is True
    assert SECRET_MSG not in response.text
    assert INTERNAL_MSG not in response.text
    if isinstance(error, InvalidInputError):
        assert error_event["error"] == str(error)
    else:
        assert error_event["error"] == expected_code
