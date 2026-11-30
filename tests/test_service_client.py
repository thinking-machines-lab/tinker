"""Tests for ServiceClient."""

from __future__ import annotations

import json
import os

import httpx
import pytest
from respx import MockRouter

import tinker

base_url = os.environ.get("TEST_API_BASE_URL", "http://127.0.0.1:4010")


@pytest.mark.respx(base_url=base_url)
def test_service_client_passes_project_id_on_session_create(respx_mock: MockRouter) -> None:
    create_session_route = respx_mock.post("/api/v1/create_session").mock(
        return_value=httpx.Response(200, json={"session_id": "test-session-id"})
    )

    service_client = tinker.ServiceClient(base_url=base_url, project_id="project-123")
    service_client.holder.close()

    assert create_session_route.called
    sent_payload = json.loads(create_session_route.calls[0].request.content.decode())
    assert sent_payload["project_id"] == "project-123"


@pytest.mark.respx(base_url=base_url)
def test_service_client_reads_project_id_from_env(
    respx_mock: MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TINKER_PROJECT_ID", "env-project-456")
    create_session_route = respx_mock.post("/api/v1/create_session").mock(
        return_value=httpx.Response(200, json={"session_id": "test-session-id"})
    )

    service_client = tinker.ServiceClient(base_url=base_url)
    service_client.holder.close()

    assert create_session_route.called
    sent_payload = json.loads(create_session_route.calls[0].request.content.decode())
    assert sent_payload["project_id"] == "env-project-456"


@pytest.mark.respx(base_url=base_url)
def test_service_client_explicit_project_id_overrides_env(
    respx_mock: MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TINKER_PROJECT_ID", "env-project-456")
    create_session_route = respx_mock.post("/api/v1/create_session").mock(
        return_value=httpx.Response(200, json={"session_id": "test-session-id"})
    )

    service_client = tinker.ServiceClient(base_url=base_url, project_id="explicit-123")
    service_client.holder.close()

    assert create_session_route.called
    sent_payload = json.loads(create_session_route.calls[0].request.content.decode())
    assert sent_payload["project_id"] == "explicit-123"
