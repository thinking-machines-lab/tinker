from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Awaitable, Callable, Iterator
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from tinker import types
from tinker.lib.api_future_impl import _APIFuture
from tinker.lib.client_connection_pool_type import ClientConnectionPoolType
from tinker.lib.public_interfaces.api_future import AwaitableConcurrentFuture
from tinker.lib.public_interfaces.training_client import TrainingClient


class _OrderRecordingHolder:
    """Holder with its own event loop, like the real one, whose client records the
    order in which training requests are sent."""

    def __init__(self) -> None:
        self._client_config = types.ClientConfigResponse()
        self.sent: list[tuple[str, int]] = []
        self.outputs: dict[str, Any] = {}
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def run_coroutine_threadsafe(self, coro):
        return AwaitableConcurrentFuture(asyncio.run_coroutine_threadsafe(coro, self.loop))

    def get_telemetry(self):
        return None

    async def execute_with_retries(
        self, send: Callable[..., Awaitable[types.UntypedAPIFuture]], *args: object
    ) -> types.UntypedAPIFuture:
        return await send(*args)

    @contextlib.asynccontextmanager
    async def fwdbwd_dispatch_rate_limit(self, estimated_bytes_count: int):
        del estimated_bytes_count
        yield

    @contextlib.contextmanager
    def aclient(self, pool_type: ClientConnectionPoolType) -> Iterator[SimpleNamespace]:
        del pool_type
        assert asyncio.get_running_loop() is self.loop
        yield SimpleNamespace(training=self, weights=self)

    def _record(self, kind: str, seq_id: int, output: Any) -> types.UntypedAPIFuture:
        self.sent.append((kind, seq_id))
        request_id = f"{kind}:{seq_id}"
        self.outputs[request_id] = output
        return types.UntypedAPIFuture(request_id=request_id)

    async def forward_backward(
        self, *, request: types.ForwardBackwardRequest, forward_only: bool
    ) -> types.UntypedAPIFuture:
        del forward_only
        output = types.ForwardBackwardOutput(
            loss_fn_output_type="target_token_logprobs",
            loss_fn_outputs=[{} for _ in request.forward_backward_input.data],
            metrics={},
        )
        return self._record("forward_backward", request.seq_id, output)

    async def optim_step(self, *, request: types.OptimStepRequest) -> types.UntypedAPIFuture:
        return self._record("optim_step", request.seq_id, types.OptimStepResponse())

    async def save_for_sampler(
        self, *, request: types.SaveWeightsForSamplerRequest, max_retries: int
    ) -> types.UntypedAPIFuture:
        del max_retries
        output = types.SaveWeightsForSamplerResponseInternal(path=f"tinker://model/{request.path}")
        return self._record("save_weights_for_sampler", request.seq_id, output)

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)
        self.loop.close()


@pytest.mark.parametrize("next_call", ["forward_backward", "optim_step"])
def test_save_weights_for_sampler_is_sent_before_later_calls(next_call: str) -> None:
    """A save not yet awaited must run before requests made after it, so it saves the
    weights as they were at the call."""
    holder = _OrderRecordingHolder()
    client = TrainingClient(
        holder,  # type: ignore[arg-type]
        0,
        "model",
        info=types.GetInfoResponse(model_id="model", model_data=types.ModelData()),
    )
    datum = types.Datum(
        model_input=types.ModelInput.from_ints([1, 2]),
        loss_fn_inputs={"target_tokens": [2, 3], "weights": [1.0, 1.0]},
    )

    async def result_async(future: _APIFuture[Any], timeout: float | None = None) -> Any:
        del timeout
        return holder.outputs[future.request_id]

    try:
        with mock.patch.object(_APIFuture, "_result_async", result_async):
            for _ in range(20):
                holder.sent.clear()
                save = client.save_weights_for_sampler("weights")
                if next_call == "forward_backward":
                    later = client.forward_backward([datum], "cross_entropy")
                else:
                    later = client.optim_step(types.AdamParams(learning_rate=1e-4))
                later.result(timeout=5)
                save.result(timeout=5)
                assert [kind for kind, _ in holder.sent] == ["save_weights_for_sampler", next_call]
                assert holder.sent[0][1] < holder.sent[1][1]
    finally:
        holder.close()
