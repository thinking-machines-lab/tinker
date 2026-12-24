"""Cancelling an unsent reserved sequence must not strand later requests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace
from typing import Any, TypeVar
from unittest import mock

import pytest

from tinker import types
from tinker.lib.api_future_impl import _APIFuture
from tinker.lib.client_connection_pool_type import ClientConnectionPoolType
from tinker.lib.public_interfaces.api_future import AwaitableConcurrentFuture
from tinker.lib.public_interfaces.training_client import TrainingClient

T = TypeVar("T")


class _Holder:
    _client_config = types.ClientConfigResponse(fwdbwd_max_chunk_len=1)

    def __init__(self) -> None:
        self.submitted: list[int | None] = []
        self.dispatch_entered = asyncio.Event()
        self.allow_dispatch = asyncio.Event()

    def get_telemetry(self) -> None:
        return None

    def run_coroutine_threadsafe(
        self, coro: Coroutine[Any, Any, T]
    ) -> AwaitableConcurrentFuture[T]:
        return AwaitableConcurrentFuture(
            asyncio.run_coroutine_threadsafe(coro, asyncio.get_running_loop())
        )

    @contextmanager
    def aclient(self, pool_type: ClientConnectionPoolType) -> Iterator[SimpleNamespace]:
        del pool_type
        yield SimpleNamespace(training=self)

    @asynccontextmanager
    async def fwdbwd_dispatch_rate_limit(self, size: int) -> AsyncIterator[None]:
        del size
        self.dispatch_entered.set()
        await self.allow_dispatch.wait()
        yield

    async def execute_with_retries(self, send: Callable[..., Awaitable[T]], *args: Any) -> T:
        return await send(*args)

    async def forward_backward(
        self, *, request: types.ForwardBackwardRequest, forward_only: bool
    ) -> types.UntypedAPIFuture:
        del forward_only
        self.submitted.append(request.seq_id)
        return types.UntypedAPIFuture(request_id=str(request.seq_id))


def _client() -> tuple[TrainingClient, _Holder, types.Datum]:
    holder = _Holder()
    info = types.GetInfoResponse(model_id="model", model_data=types.ModelData())
    client = TrainingClient(holder, 0, "model", info=info)  # type: ignore[arg-type]
    datum = types.Datum(
        model_input=types.ModelInput.from_ints([1, 2]),
        loss_fn_inputs={"target_tokens": [2, 3]},
    )
    return client, holder, datum


async def _completed_response(self: _APIFuture, *_args, **_kwargs) -> types.ForwardBackwardOutput:
    return types.ForwardBackwardOutput(
        loss_fn_output_type="target_token_logprobs", loss_fn_outputs=[], metrics={}
    )


@pytest.mark.asyncio
async def test_cancelling_a_queued_forward_fails_the_next_request() -> None:
    client, holder, datum = _client()
    with mock.patch.object(_APIFuture, "_result_async", _completed_response):
        first = client.forward([datum], "cross_entropy")
        await asyncio.wait_for(holder.dispatch_entered.wait(), timeout=1)
        queued = client.forward([datum], "cross_entropy")
        async with asyncio.timeout(1):
            while not client._turn_waiters:
                await asyncio.sleep(0)
        assert queued.future().cancel()
        holder.allow_dispatch.set()
        await asyncio.wait_for(first.result_async(), timeout=1)

        following = client.forward_backward([datum], "cross_entropy")
        with pytest.raises(RuntimeError, match="TrainingClient is poisoned"):
            await asyncio.wait_for(following.result_async(), timeout=0.3)
        assert holder.submitted == [1]


@pytest.mark.asyncio
async def test_active_dispatch_poison_precedes_releasing_its_turn() -> None:
    client, holder, datum = _client()
    deferred = []
    with mock.patch.object(_APIFuture, "_result_async", _completed_response):
        first = client.forward([datum], "cross_entropy")
        await asyncio.wait_for(holder.dispatch_entered.wait(), timeout=1)
        following = client.forward_backward([datum], "cross_entropy")
        async with asyncio.timeout(1):
            while not client._turn_waiters:
                await asyncio.sleep(0)

        # Delay the callback's holder-loop notification to exercise turn release first.
        try:
            with mock.patch.object(holder, "run_coroutine_threadsafe", side_effect=deferred.append):
                assert first.future().cancel()
            holder.allow_dispatch.set()
            with pytest.raises(RuntimeError, match="TrainingClient is poisoned"):
                await asyncio.wait_for(following.result_async(), timeout=0.3)
        finally:
            for notification in deferred:
                notification.close()

        assert holder.submitted == []


@pytest.mark.asyncio
async def test_cancelling_before_the_forward_coroutine_starts_fails_the_next_request() -> None:
    client, holder, datum = _client()
    holder.allow_dispatch.set()
    with mock.patch.object(_APIFuture, "_result_async", _completed_response):
        first = client.forward([datum], "cross_entropy")
        assert first.future().cancel()
        following = client.forward([datum], "cross_entropy")
        with pytest.raises(RuntimeError, match="TrainingClient is poisoned"):
            await asyncio.wait_for(following.result_async(), timeout=0.3)
        assert holder.submitted == []


@pytest.mark.asyncio
async def test_cancelling_after_submission_keeps_the_client_usable() -> None:
    client, holder, datum = _client()
    holder.allow_dispatch.set()
    polling = asyncio.Event()
    release = asyncio.Event()

    async def result(self: _APIFuture, *_args, **_kwargs) -> types.ForwardBackwardOutput:
        if self.request_id == "1":
            polling.set()
            await release.wait()
        return await _completed_response(self)

    with mock.patch.object(_APIFuture, "_result_async", result):
        first = client.forward([datum], "cross_entropy")
        await asyncio.wait_for(polling.wait(), timeout=1)
        assert first.future().cancel()
        following = client.forward([datum], "cross_entropy")
        await asyncio.wait_for(following.result_async(), timeout=1)
        assert holder.submitted == [1, 2]
