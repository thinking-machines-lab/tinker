"""Local validation must not strand sequence IDs before a request is sent."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Generator,
    Iterator,
    TypeVar,
    cast,
)
from unittest import mock

import pytest

from tinker import types
from tinker.lib.api_future_impl import _APIFuture
from tinker.lib.client_connection_pool_type import ClientConnectionPoolType
from tinker.lib.public_interfaces.api_future import AwaitableConcurrentFuture
from tinker.lib.public_interfaces.training_client import TrainingClient, _RequestChunk
from tinker.proto.request_conv import forward_backward_request_to_proto

T = TypeVar("T")


class _RecordingHolder:
    """Run the real client dispatch path against an in-memory training service."""

    def __init__(self, parallel: bool) -> None:
        self._client_config = types.ClientConfigResponse(
            fwdbwd_max_chunk_len=1, parallel_fwdbwd_chunks=parallel
        )
        self.requests: list[types.ForwardBackwardRequest] = []

    def get_telemetry(self) -> None:
        return None

    def run_coroutine_threadsafe(
        self, coro: Coroutine[Any, Any, T]
    ) -> AwaitableConcurrentFuture[T]:
        return AwaitableConcurrentFuture(
            asyncio.run_coroutine_threadsafe(coro, asyncio.get_running_loop())
        )

    @contextlib.contextmanager
    def aclient(self, pool_type: ClientConnectionPoolType) -> Iterator[SimpleNamespace]:
        del pool_type
        yield SimpleNamespace(training=self)

    @contextlib.asynccontextmanager
    async def fwdbwd_dispatch_rate_limit(self, estimated_bytes_count: int) -> AsyncIterator[None]:
        del estimated_bytes_count
        yield

    async def execute_with_retries(self, send: Callable[..., Awaitable[T]], *args: Any) -> T:
        return await send(*args)

    async def forward_backward(
        self, *, request: types.ForwardBackwardRequest, forward_only: bool
    ) -> types.UntypedAPIFuture:
        del forward_only
        forward_backward_request_to_proto(request).SerializeToString()
        self.requests.append(request)
        return types.UntypedAPIFuture(request_id=str(request.seq_id))


async def _fake_result(
    self: _APIFuture[types.ForwardBackwardOutput], timeout: float | None = None
) -> types.ForwardBackwardOutput:
    del self, timeout
    return types.ForwardBackwardOutput(
        loss_fn_output_type="target_token_logprobs", loss_fn_outputs=[], metrics={}
    )


def _training_client(parallel: bool) -> tuple[TrainingClient, _RecordingHolder]:
    holder = _RecordingHolder(parallel)
    info = types.GetInfoResponse(model_id="model", model_data=types.ModelData())
    client = TrainingClient(holder, 0, "model", info=info)  # type: ignore[arg-type]
    return client, holder


def _datum() -> types.Datum:
    return types.Datum(
        model_input=types.ModelInput.from_ints([1, 2]),
        loss_fn_inputs={"target_tokens": types.TensorData(data=[2, 3], dtype="int64", shape=[2])},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["forward", "forward_backward"])
@pytest.mark.parametrize("parallel", [False, True])
async def test_invalid_loss_fn_does_not_consume_sequence_ids(method: str, parallel: bool) -> None:
    client, holder = _training_client(parallel)
    operation = getattr(client, method)
    datum = _datum()

    with mock.patch.object(_APIFuture, "_result_async", _fake_result):
        await asyncio.wait_for(operation([datum], "cross_entropy").result_async(), timeout=5)
        # A malformed runtime type must fail before dispatch or ID reservation.
        with mock.patch.object(client, "_run_fwd_bwd") as submit:
            with pytest.raises(TypeError, match="loss_fn must be a string"):
                operation([datum, datum], 42)
            submit.assert_not_called()
        assert client._request_id_counter == 1

        await asyncio.wait_for(
            operation([datum, datum, datum], "cross_entropy").result_async(), timeout=5
        )

    assert sorted(cast(int, r.seq_id) for r in holder.requests) == [1, 2, 3, 4]
    assert all(r.forward_backward_input.loss_fn == "cross_entropy" for r in holder.requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["forward", "forward_backward"])
@pytest.mark.parametrize("parallel", [False, True])
async def test_invalid_loss_config_does_not_consume_sequence_ids(
    method: str, parallel: bool
) -> None:
    client, holder = _training_client(parallel)
    operation = getattr(client, method)
    data = [_datum(), _datum()]

    with pytest.raises(TypeError):
        operation(data, "cross_entropy", {"clip_low_threshold": object()})
    with pytest.raises(TypeError, match="keys must be strings"):
        operation(data, "cross_entropy", {10: 0.25})
    assert client._request_id_counter == 0
    assert holder.requests == []

    config = {"clip_low_threshold": 0.25, "mode": "future_server_option"}
    with mock.patch.object(_APIFuture, "_result_async", _fake_result):
        future = operation(data, "cross_entropy", config)
        config["mode"] = "changed_after_submission"
        await asyncio.wait_for(future.result_async(), timeout=5)

    assert sorted(cast(int, r.seq_id) for r in holder.requests) == [1, 2]
    for request in holder.requests:
        proto = forward_backward_request_to_proto(request)
        assert proto.loss_fn_config["clip_low_threshold"] == 0.25
        assert proto.loss_fn_config_v2["clip_low_threshold"].number == 0.25
        assert proto.loss_fn_config_v2["mode"].text == "future_server_option"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["forward", "forward_backward"])
@pytest.mark.parametrize("parallel", [False, True])
async def test_invalid_later_datum_does_not_strand_sequence_ids(
    method: str, parallel: bool
) -> None:
    client, holder = _training_client(parallel)
    operation = getattr(client, method)
    datum = _datum()

    # max_chunk_len=1 means chunking has yielded a valid first chunk by the
    # time it tries to inspect the malformed datum at runtime.
    malformed = cast(types.Datum, object())
    with pytest.raises(AttributeError):
        operation([datum, datum, malformed], "cross_entropy")
    assert client._request_id_counter == 0
    assert holder.requests == []

    with mock.patch.object(_APIFuture, "_result_async", _fake_result):
        await asyncio.wait_for(operation([datum, datum], "cross_entropy").result_async(), timeout=5)

    assert sorted(cast(int, r.seq_id) for r in holder.requests) == [1, 2]


def test_concurrent_reservation_does_not_interleave_chunk_ids() -> None:
    client, _ = _training_client(parallel=True)
    first_chunk_yielded = threading.Event()
    release_chunking = threading.Event()
    original = client._chunked_requests_generator

    def pause_after_first_chunk(data: list[types.Datum]) -> Generator[_RequestChunk, None, None]:
        chunks = original(data)
        yield next(chunks)
        first_chunk_yielded.set()
        assert release_chunking.wait(timeout=5)
        yield from chunks

    with mock.patch.object(client, "_chunked_requests_generator", pause_after_first_chunk):
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(client._chunked_requests, [_datum(), _datum()])
            try:
                assert first_chunk_yielded.wait(timeout=5)
                other_request_id = client._get_request_id()
            finally:
                release_chunking.set()
            chunks = pending.result(timeout=5)

    assert other_request_id == 0
    assert [chunk.request_id for chunk in chunks] == [1, 2]


@pytest.mark.parametrize("method", ["forward", "forward_backward"])
def test_empty_request_does_not_consume_sequence_ids(method: str) -> None:
    client, holder = _training_client(parallel=True)
    with pytest.raises(ValueError, match="No data provided"):
        getattr(client, method)([], "cross_entropy")
    assert client._request_id_counter == 0
    assert holder.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["forward", "forward_backward"])
async def test_future_loss_name_is_forwarded(method: str) -> None:
    client, holder = _training_client(parallel=True)
    future_loss = cast(types.LossFnType, "server_loss_added_later")
    with mock.patch.object(_APIFuture, "_result_async", _fake_result):
        await asyncio.wait_for(
            getattr(client, method)([_datum()], future_loss).result_async(), timeout=5
        )
    assert len(holder.requests) == 1
    request = holder.requests[0]
    assert request.seq_id == 1
    assert forward_backward_request_to_proto(request).loss_fn == future_loss
