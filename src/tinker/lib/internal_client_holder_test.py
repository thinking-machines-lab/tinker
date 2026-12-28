"""Tests for InternalClientHolder helpers."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from tinker._exceptions import APIStatusError, TinkerError
from tinker.lib._auth_token_provider import ApiKeyAuthProvider, AuthTokenProvider
from tinker.lib.client_connection_pool_type import ClientConnectionPoolType
from tinker.lib.internal_client_holder import ClientConnectionPool, InternalClientHolder
from tinker.types.client_config_response import ClientConfigResponse as _ClientConfigResponse
from tinker.types.client_dynamic_config_response import (
    ClientDynamicConfigResponse as _ClientDynamicConfigResponse,
)


class _MockHolder:
    """Minimal stand-in for testing the client config fetch/refresh helpers."""

    def __init__(self, response: _ClientConfigResponse | Exception) -> None:
        service = MagicMock()
        if isinstance(response, Exception):
            service.client_config = AsyncMock(side_effect=response)
        else:
            service.client_config = AsyncMock(return_value=response)
        client = MagicMock()
        client.service = service
        cm = MagicMock()
        cm.__enter__ = MagicMock(return_value=client)
        cm.__exit__ = MagicMock(return_value=None)
        self._cm = cm

        self._constructor_kwargs: dict[str, Any] = {}
        self._default_auth = MagicMock(spec=AuthTokenProvider)
        self._loop = asyncio.get_event_loop()
        self._client_dynamic_config = _ClientDynamicConfigResponse()
        self._cancel_queue: asyncio.Queue[str] = asyncio.Queue()

    def get_loop(self) -> asyncio.AbstractEventLoop:
        return self._loop

    def aclient(self, pool_type: ClientConnectionPoolType) -> Any:
        return self._cm

    async def execute_with_retries(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        return await func(*args, **kwargs)

    # Bind the real methods so the pool/client they use is our mock client.
    _create_client_connection_pool = InternalClientHolder._create_client_connection_pool
    _fetch_client_config = InternalClientHolder._fetch_client_config
    _fetch_client_dynamic_config = InternalClientHolder._fetch_client_dynamic_config
    _fetch_initial_client_dynamic_config = InternalClientHolder._fetch_initial_client_dynamic_config
    _refresh_client_dynamic_config_once = InternalClientHolder._refresh_client_dynamic_config_once
    enqueue_cancel = InternalClientHolder.enqueue_cancel
    _cancel_drain_loop = InternalClientHolder._cancel_drain_loop
    _process_one_cancel = InternalClientHolder._process_one_cancel
    _send_cancel_request = InternalClientHolder._send_cancel_request


def _patch_pool(monkeypatch: pytest.MonkeyPatch, holder: _MockHolder) -> None:
    monkeypatch.setattr(ClientConnectionPool, "aclient", lambda self: holder._cm)


@pytest.mark.asyncio
async def test_client_connection_pool_close_closes_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clients: list[MagicMock] = []

    def create_client(**kwargs: Any) -> MagicMock:
        _ = kwargs
        client = MagicMock()
        client.close = AsyncMock()
        clients.append(client)
        return client

    monkeypatch.setattr("tinker.lib.internal_client_holder.AsyncTinker", create_client)
    pool = ClientConnectionPool(asyncio.get_running_loop(), 1, {})

    with pool.aclient():
        with pool.aclient():
            pass

    await pool.close()

    assert len(clients) == 2
    for client in clients:
        client.close.assert_awaited_once()
    with pytest.raises(RuntimeError, match="Client connection pool is closed"):
        with pool.aclient():
            pass


@pytest.mark.asyncio
async def test_async_cleanup_closes_pools_when_telemetry_fails() -> None:
    holder = InternalClientHolder.__new__(InternalClientHolder)
    holder._background_tasks = []
    holder._futures_poller_tasks = set()
    holder._default_auth = ApiKeyAuthProvider("tml-test-key")
    holder._telemetry = MagicMock()
    holder._telemetry.close = AsyncMock(side_effect=RuntimeError("telemetry failed"))
    pool = MagicMock()
    pool.close = AsyncMock()
    holder._client_pools = {ClientConnectionPoolType.TRAIN: pool}
    holder._auth_pool = None

    await holder._async_cleanup()

    holder._telemetry.close.assert_awaited_once()
    pool.close.assert_awaited_once()


# ---------------------------------------------------------------------------
# Session heartbeat
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_session_heartbeat_stops_when_session_is_gone() -> None:
    holder = _MockHolder(_ClientConfigResponse())
    heartbeat = AsyncMock(
        side_effect=APIStatusError(
            "session finished",
            response=httpx.Response(
                410,
                request=httpx.Request("POST", "https://example.com/api/v1/session_heartbeat"),
            ),
            body={"detail": "This ServiceClient is poisoned."},
        ),
    )
    holder._cm.__enter__.return_value.service.session_heartbeat = heartbeat

    with patch(
        "tinker.lib.internal_client_holder.asyncio.sleep",
        new_callable=AsyncMock,
    ):
        await InternalClientHolder._session_heartbeat(holder, "session-1")  # type: ignore[arg-type]

    heartbeat.assert_awaited_once_with(session_id="session-1", max_retries=0, timeout=10)


# ---------------------------------------------------------------------------
# _fetch_client_config
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_client_config_returns_flags_from_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    holder = _MockHolder(_ClientConfigResponse(pjwt_auth_enabled=True))
    _patch_pool(monkeypatch, holder)
    result = await InternalClientHolder._fetch_client_config(holder, holder._default_auth)  # type: ignore[arg-type]
    assert result.pjwt_auth_enabled is True


@pytest.mark.asyncio
async def test_fetch_client_config_returns_defaults_when_server_disables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    holder = _MockHolder(_ClientConfigResponse(pjwt_auth_enabled=False))
    _patch_pool(monkeypatch, holder)
    result = await InternalClientHolder._fetch_client_config(holder, holder._default_auth)  # type: ignore[arg-type]
    assert result.pjwt_auth_enabled is False


@pytest.mark.asyncio
async def test_fetch_client_config_raises_on_network_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    holder = _MockHolder(Exception("connection refused"))
    _patch_pool(monkeypatch, holder)
    with pytest.raises(Exception, match="connection refused"):
        await InternalClientHolder._fetch_client_config(holder, holder._default_auth)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_fetch_client_config_passes_sdk_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tinker._version import __version__ as tinker_sdk_version

    holder = _MockHolder(_ClientConfigResponse(pjwt_auth_enabled=False))
    _patch_pool(monkeypatch, holder)
    await InternalClientHolder._fetch_client_config(holder, holder._default_auth)  # type: ignore[arg-type]

    call_kwargs = holder._cm.__enter__.return_value.service.client_config.call_args
    assert call_kwargs.kwargs["request"].sdk_version == tinker_sdk_version


# ---------------------------------------------------------------------------
# _fetch_initial_client_dynamic_config
# ---------------------------------------------------------------------------


def _set_dynamic_config_response(
    holder: _MockHolder, response: _ClientDynamicConfigResponse | Exception
) -> None:
    service = holder._cm.__enter__.return_value.service
    if isinstance(response, Exception):
        service.client_dynamic_config = AsyncMock(side_effect=response)
    else:
        service.client_dynamic_config = AsyncMock(return_value=response)


@pytest.mark.asyncio
async def test_fetch_initial_client_dynamic_config_returns_flags_from_server() -> None:
    expected = _ClientDynamicConfigResponse(refresh_interval_sec=60)
    holder = _MockHolder(_ClientConfigResponse())
    _set_dynamic_config_response(holder, expected)
    result = await holder._fetch_initial_client_dynamic_config()
    assert result == expected


@pytest.mark.asyncio
async def test_fetch_initial_client_dynamic_config_falls_back_to_defaults_on_404() -> None:
    response = httpx.Response(
        404, request=httpx.Request("POST", "https://example.com/api/v1/client/dynamic_config")
    )
    holder = _MockHolder(_ClientConfigResponse())
    _set_dynamic_config_response(holder, APIStatusError("not found", response=response, body=None))
    result = await holder._fetch_initial_client_dynamic_config()
    assert result == _ClientDynamicConfigResponse()


@pytest.mark.asyncio
async def test_fetch_initial_client_dynamic_config_raises_on_network_error() -> None:
    holder = _MockHolder(_ClientConfigResponse())
    _set_dynamic_config_response(holder, Exception("connection refused"))
    with pytest.raises(Exception, match="connection refused"):
        await holder._fetch_initial_client_dynamic_config()


# ---------------------------------------------------------------------------
# Pickle round-trip: ambient TINKER_API_KEY must travel with the pickle
# ---------------------------------------------------------------------------


def _make_holder(
    api_key: str | None = None,
    dynamic_config_response: _ClientDynamicConfigResponse | None = None,
    **holder_kwargs: Any,
) -> InternalClientHolder:
    """Build a primary InternalClientHolder with server calls stubbed out."""
    with (
        patch.object(
            InternalClientHolder,
            "_fetch_client_config",
            new_callable=AsyncMock,
            # pjwt_auth_enabled=False → plain API-key auth path
            return_value=_ClientConfigResponse(pjwt_auth_enabled=False),
        ),
        patch.object(
            InternalClientHolder,
            "_fetch_client_dynamic_config",
            new_callable=AsyncMock,
            return_value=dynamic_config_response or _ClientDynamicConfigResponse(),
        ),
        patch.object(
            InternalClientHolder,
            "_create_session",
            new_callable=AsyncMock,
            return_value="sess-pickle-test",
        ),
        patch.object(
            InternalClientHolder,
            "_session_heartbeat",
            new_callable=AsyncMock,
        ),
        patch.object(
            InternalClientHolder,
            "_client_dynamic_config_refresh_loop",
            new_callable=AsyncMock,
        ),
    ):
        holder = InternalClientHolder(api_key=api_key, **holder_kwargs)
        return holder


def test_close_is_idempotent() -> None:
    holder = _make_holder(api_key="tml-test")
    holder.close()
    holder.close()
    assert holder._closed


def test_default_headers_overrides_apply_over_env_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCESS_CLIENT_ID", "env-id")
    monkeypatch.setenv("CLOUDFLARE_ACCESS_CLIENT_SECRET", "env-secret")
    holder = _make_holder(
        api_key="tml-test",
        default_headers_overrides={"CF-Access-Client-Id": "override-id", "X-Tenant-Id": "t"},
    )

    expected = {
        "CF-Access-Client-Id": "override-id",
        "CF-Access-Client-Secret": "env-secret",
        "X-Tenant-Id": "t",
    }
    assert holder._constructor_kwargs["default_headers"] == expected
    # Shadow holders keep the overrides but derive env headers from their own env.
    monkeypatch.delenv("CLOUDFLARE_ACCESS_CLIENT_ID")
    monkeypatch.delenv("CLOUDFLARE_ACCESS_CLIENT_SECRET")
    with (
        patch.object(InternalClientHolder, "_session_heartbeat", new_callable=AsyncMock),
        patch.object(
            InternalClientHolder, "_client_dynamic_config_refresh_loop", new_callable=AsyncMock
        ),
    ):
        shadow = InternalClientHolder.get_shadow_holder(
            holder.get_session_id(), holder.shadow_config
        )
    assert shadow._constructor_kwargs["default_headers"] == {
        "CF-Access-Client-Id": "override-id",
        "X-Tenant-Id": "t",
    }


def test_extra_headers_env_var_applies_under_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TINKER_EXTRA_HEADERS", '{"Modal-Key": "env-key", "Modal-Secret": "s"}')
    monkeypatch.setenv("CLOUDFLARE_ACCESS_CLIENT_ID", "cf-id")
    monkeypatch.delenv("CLOUDFLARE_ACCESS_CLIENT_SECRET", raising=False)
    holder = _make_holder(
        api_key="tml-test", default_headers_overrides={"Modal-Key": "override-key"}
    )
    assert holder._constructor_kwargs["default_headers"] == {
        "Modal-Key": "override-key",
        "Modal-Secret": "s",
        "CF-Access-Client-Id": "cf-id",
    }


@pytest.mark.parametrize("value", ["Modal-Key: hunter2", '["hunter2"]', '{"hunter2": 1}'])
def test_invalid_extra_headers_env_var_raises_without_echoing_it(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("TINKER_EXTRA_HEADERS", value)
    with pytest.raises(TinkerError, match="TINKER_EXTRA_HEADERS") as exc_info:
        _make_holder(api_key="tml-test")
    assert "hunter2" not in str(exc_info.value)


def test_shadow_holder_construction_does_not_exchange_jwt() -> None:
    """Shadow holders may be built on any thread: the first get_token() exchanges."""
    fetch = AsyncMock(return_value="unused")
    with (
        patch("tinker.lib._jwt_auth.JwtAuthProvider._fetch", fetch),
        patch.object(InternalClientHolder, "_session_heartbeat", new_callable=AsyncMock),
        patch.object(
            InternalClientHolder, "_client_dynamic_config_refresh_loop", new_callable=AsyncMock
        ),
    ):
        holder = InternalClientHolder(
            session_id="sess-shadow",
            api_key="tml-test",
            _client_config=_ClientConfigResponse(pjwt_auth_enabled=True).model_dump(),
            _client_dynamic_config=_ClientDynamicConfigResponse().model_dump(),
        )
    fetch.assert_not_called()
    holder.close()


def test_sampling_client_pickle_roundtrip_without_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pickle a SamplingClient created with ambient TINKER_API_KEY, then
    unpickle it in an environment without the env var (simulating a worker
    process). The credential must travel inside the pickle payload."""
    import pickle

    from tinker.lib.public_interfaces.sampling_client import SamplingClient

    monkeypatch.setenv("TINKER_API_KEY", "tml-key-from-env")
    holder = _make_holder(api_key=None)
    client = SamplingClient(holder, sampling_session_id="samp-1", base_model="base")

    payload = pickle.dumps(client)

    # Simulate the worker: no TINKER_API_KEY available.
    monkeypatch.delenv("TINKER_API_KEY")

    with (
        patch.object(
            InternalClientHolder,
            "_session_heartbeat",
            new_callable=AsyncMock,
        ),
        patch.object(
            InternalClientHolder,
            "_client_dynamic_config_refresh_loop",
            new_callable=AsyncMock,
        ),
    ):
        restored = pickle.loads(payload)

    assert isinstance(restored.holder._default_auth, ApiKeyAuthProvider)
    assert restored.holder._default_auth._token == "tml-key-from-env"


def test_sampling_client_sampler_handle_uses_restoring_process_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64

    from tinker.lib.public_interfaces.sampling_client import SamplingClient

    monkeypatch.setenv("TINKER_API_KEY", "tml-sender-key")
    monkeypatch.setenv("CLOUDFLARE_ACCESS_CLIENT_ID", "cf-sender-id")
    monkeypatch.setenv("CLOUDFLARE_ACCESS_CLIENT_SECRET", "cf-sender-secret")
    monkeypatch.setenv("TINKER_BASE_URL", "https://sender.test")
    holder = _make_holder(default_headers_overrides={"X-Tenant-Id": "t"})
    client = SamplingClient(
        holder, sampling_session_id="samp-1", base_model="base", record_stability_info=True
    )

    handle = client.get_sampler_handle()
    decoded = base64.urlsafe_b64decode(handle)
    for secret in (b"tml-sender-key", b"cf-sender-id", b"cf-sender-secret"):
        assert secret not in decoded

    monkeypatch.setenv("TINKER_API_KEY", "tml-receiver-key")
    monkeypatch.delenv("CLOUDFLARE_ACCESS_CLIENT_ID")
    monkeypatch.delenv("CLOUDFLARE_ACCESS_CLIENT_SECRET")
    monkeypatch.setenv("TINKER_BASE_URL", "https://receiver.test")
    with (
        patch.object(
            InternalClientHolder,
            "_session_heartbeat",
            new_callable=AsyncMock,
        ),
        patch.object(
            InternalClientHolder,
            "_client_dynamic_config_refresh_loop",
            new_callable=AsyncMock,
        ),
    ):
        restored = SamplingClient.from_sampler_handle(handle)
        overridden = SamplingClient.from_sampler_handle(handle, api_key="tml-override-key")

    assert restored._sampling_session_id == "samp-1"
    assert restored._record_stability_info
    assert restored.holder.get_session_id() == holder.get_session_id()
    assert isinstance(restored.holder._default_auth, ApiKeyAuthProvider)
    assert restored.holder._default_auth._token == "tml-receiver-key"
    assert restored.holder._constructor_kwargs["base_url"] == "https://sender.test"
    assert restored.holder._constructor_kwargs["default_headers"] == {"X-Tenant-Id": "t"}
    assert isinstance(overridden.holder._default_auth, ApiKeyAuthProvider)
    assert overridden.holder._default_auth._token == "tml-override-key"


# ---------------------------------------------------------------------------
# Dynamic client config
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_refresh_client_dynamic_config_swaps_in_new_flags() -> None:
    new_config = _ClientDynamicConfigResponse(refresh_interval_sec=60)
    holder = _MockHolder(_ClientConfigResponse())
    _set_dynamic_config_response(holder, new_config)
    await holder._refresh_client_dynamic_config_once()
    assert holder._client_dynamic_config == new_config


@pytest.mark.asyncio
async def test_refresh_client_dynamic_config_keeps_last_known_good_on_failure() -> None:
    last_known_good = _ClientDynamicConfigResponse(refresh_interval_sec=42)
    holder = _MockHolder(_ClientConfigResponse())
    _set_dynamic_config_response(holder, Exception("connection refused"))
    holder._client_dynamic_config = last_known_good
    await holder._refresh_client_dynamic_config_once()
    assert holder._client_dynamic_config == last_known_good


@pytest.mark.asyncio
async def test_refresh_client_dynamic_config_passes_sdk_version() -> None:
    from tinker._version import __version__ as tinker_sdk_version

    holder = _MockHolder(_ClientConfigResponse())
    _set_dynamic_config_response(holder, _ClientDynamicConfigResponse())
    await holder._refresh_client_dynamic_config_once()

    call_kwargs = holder._cm.__enter__.return_value.service.client_dynamic_config.call_args
    assert call_kwargs.kwargs["request"].sdk_version == tinker_sdk_version


def test_holder_fetches_dynamic_config_in_constructor() -> None:
    fetched = _ClientDynamicConfigResponse(refresh_interval_sec=123)
    holder = _make_holder(api_key="tml-test-key", dynamic_config_response=fetched)
    assert holder._client_dynamic_config == fetched


def test_holder_seeds_dynamic_config_from_kwargs() -> None:
    seed = _ClientDynamicConfigResponse(refresh_interval_sec=77)
    holder = _make_holder(api_key="tml-test-key", _client_dynamic_config=seed.model_dump())
    assert holder._client_dynamic_config == seed


def test_shadow_config_carries_dynamic_config_snapshot() -> None:
    seed = _ClientDynamicConfigResponse(refresh_interval_sec=77)
    holder = _make_holder(api_key="tml-test-key", _client_dynamic_config=seed.model_dump())
    assert holder.shadow_config.client_dynamic_config == seed.model_dump()


def test_rest_support_redirect_pool_disables_pyqwest_when_enabled_by_config() -> None:
    holder = _make_holder(api_key="tml-test-key")

    redirect_pool = holder._get_client_connection_pool(
        ClientConnectionPoolType.REST_SUPPORT_REDIRECT
    )
    train_pool = holder._get_client_connection_pool(ClientConnectionPoolType.TRAIN)
    sample_pool = holder._get_client_connection_pool(ClientConnectionPoolType.SAMPLE)

    assert redirect_pool._constructor_kwargs["_client_config"].use_pyqwest_transport is False
    assert train_pool._constructor_kwargs["_client_config"].use_pyqwest_transport is True
    assert sample_pool._constructor_kwargs["_client_config"].use_pyqwest_transport is True


# ---------------------------------------------------------------------------
# sampling cancel drain
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_enqueue_cancel_enqueues_when_enabled() -> None:
    holder = _MockHolder(_ClientConfigResponse())
    holder._client_dynamic_config = _ClientDynamicConfigResponse(sample_cancel_enabled=True)

    holder.enqueue_cancel("sess:sample:0:1")

    assert holder._cancel_queue.get_nowait() == "sess:sample:0:1"


@pytest.mark.asyncio
async def test_enqueue_cancel_disabled_is_noop() -> None:
    holder = _MockHolder(_ClientConfigResponse())
    holder._client_dynamic_config = _ClientDynamicConfigResponse(sample_cancel_enabled=False)

    holder.enqueue_cancel("sess:sample:0:1")

    assert holder._cancel_queue.empty()


@pytest.mark.asyncio
async def test_send_cancel_request_posts_cancel_future() -> None:
    holder = _MockHolder(_ClientConfigResponse())
    client = holder._cm.__enter__.return_value
    client.post = AsyncMock(return_value=None)

    await holder._send_cancel_request("sess:sample:0:1")

    client.post.assert_awaited_once()
    _, kwargs = client.post.call_args
    assert client.post.call_args.args[0] == "/api/v1/cancel_future"
    assert kwargs["body"] == {"request_id": "sess:sample:0:1"}


@pytest.mark.asyncio
async def test_process_one_cancel_swallows_error() -> None:
    holder = _MockHolder(_ClientConfigResponse())
    client = holder._cm.__enter__.return_value
    client.post = AsyncMock(side_effect=RuntimeError("boom"))

    # Error is logged, not raised.
    await holder._process_one_cancel("sess:sample:0:1")


@pytest.mark.asyncio
async def test_cancel_drain_loop_dispatches_batch() -> None:
    holder = _MockHolder(_ClientConfigResponse())
    holder._client_dynamic_config = _ClientDynamicConfigResponse(sample_cancel_enabled=True)
    client = holder._cm.__enter__.return_value
    posted: list[str] = []
    client.post = AsyncMock(side_effect=lambda *a, **k: posted.append(k["body"]["request_id"]))

    holder.enqueue_cancel("sess:sample:0:1")
    holder.enqueue_cancel("sess:sample:0:2")

    drain = asyncio.create_task(holder._cancel_drain_loop())
    while len(posted) < 2:
        await asyncio.sleep(0)
    drain.cancel()
    with pytest.raises(asyncio.CancelledError):
        await drain

    assert sorted(posted) == ["sess:sample:0:1", "sess:sample:0:2"]
