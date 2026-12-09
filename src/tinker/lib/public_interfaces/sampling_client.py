"""SamplingClient for Tinker API."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import json
import logging
import os
import time
import uuid
import weakref
from functools import lru_cache
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np
from typing_extensions import Required, TypedDict, deprecated

import tinker
from tinker import types
from tinker.lib.client_connection_pool_type import ClientConnectionPoolType
from tinker.lib.public_interfaces.api_future import (
    APIFuture,
    AwaitableConcurrentFuture,
)
from tinker.lib.sdk_method import with_sdk_method_telemetry
from tinker.lib.telemetry import Telemetry, capture_exceptions
from tinker.lib.telemetry_provider import TelemetryProvider
from tinker.types._pydantic_types.tensor_data import TensorData as _TensorDataModel

from ..api_future_impl import (
    QueueState,
    QueueStateObserver,
    _APIFuture,
)
from ..backcompat_concurrent_future import _AwaitableFutureCompatWrapper
from ..retry_handler import RetryConfig, RetryHandler
from ..session_futures_poller import SessionFuturesPoller

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

    from ..internal_client_holder import InternalClientHolder, _ShadowHolderConfig

# pyright: reportPrivateImportUsage=false

logger = logging.getLogger(__name__)

U = TypeVar("U")


# ---------------------------------------------------------------------------
# Pickle serialization state
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _SamplingClientPickleState:
    """Serialized state for pickling SamplingClient across processes."""

    session_id: str
    sampling_session_id: str
    holder: _ShadowHolderConfig
    base_model: str
    record_stability_info: bool = False


def _attach_sequence_ids(
    response: types.SampleResponse, sample_sequence_ids: list[str] | None
) -> types.SampleResponse:
    """Stamp the submission-time ids onto the returned sequences.

    The server fixes sequence identity when the request is submitted (the
    asample promise carries one id per sample); the final response does not
    repeat them. A retried sample is a new submission, so the ids of the
    attempt that produced this response are the ones attached.
    """
    assert sample_sequence_ids is not None, "asample promises always carry sample_sequence_ids"
    assert len(sample_sequence_ids) == len(response.sequences), (
        f"{len(sample_sequence_ids)} sequence ids for {len(response.sequences)} sequences"
    )
    return dataclasses.replace(
        response,
        sequences=[
            dataclasses.replace(seq, sequence_id=sequence_id)
            for seq, sequence_id in zip(response.sequences, sample_sequence_ids, strict=True)
        ],
    )


class _SampleArgs(TypedDict, total=False):
    """Keyword arguments of `SamplingClient._sample_async_impl`."""

    prompt: Required[types.ModelInput]
    num_samples: Required[int]
    sampling_params: Required[types.SamplingParams]
    include_prompt_logprobs: Required[bool]
    topk_prompt_logprobs: int
    topk_sample_logprobs: int
    target_prompt_logprobs: _TensorDataModel | None
    prompt_alt_tokens_k: int
    prompt_logprobs_last_n: int | None


def _tensor_data_to_model(td: types.TensorData) -> _TensorDataModel:
    """The JSON wire shape of a `TensorData` (the same one `loss_fn_inputs` use)."""
    return _TensorDataModel(
        data=td.data,
        dtype=td.dtype,
        shape=td.shape,
        sparse_crow_indices=td.sparse_crow_indices,
        sparse_col_indices=td.sparse_col_indices,
    )


def _check_target_prompt_logprobs(target_prompt_logprobs: types.TensorData) -> None:
    """Reject a `target_prompt_logprobs` tensor the server would refuse."""
    if target_prompt_logprobs.dtype != "int64":
        raise ValueError(
            "target_prompt_logprobs must be an int64 tensor of token ids, "
            f"got {target_prompt_logprobs.dtype}"
        )
    if target_prompt_logprobs.shape is None or len(target_prompt_logprobs.shape) != 2:
        raise ValueError(
            "target_prompt_logprobs must be 2-D, [len(prompt) - 1, K], "
            f"got shape {target_prompt_logprobs.shape}"
        )


def _check_prompt_alt_tokens_k(prompt_alt_tokens_k: int) -> None:
    """Reject an `prompt_alt_tokens_k` the server would refuse."""
    if prompt_alt_tokens_k < 0:
        raise ValueError(f"prompt_alt_tokens_k must be 0 or greater, got {prompt_alt_tokens_k}")


def _check_prompt_logprobs_last_n(
    prompt_logprobs_last_n: int | None, include_prompt_logprobs: bool
) -> None:
    """Reject a `prompt_logprobs_last_n` the server would refuse. The server also
    checks it against the prompt length, which an image chunk can leave unknown here."""
    if prompt_logprobs_last_n is None:
        return
    if prompt_logprobs_last_n < 1:
        raise ValueError(
            f"prompt_logprobs_last_n must be 1 or greater, got {prompt_logprobs_last_n}"
        )
    if not include_prompt_logprobs:
        raise ValueError(
            "prompt_logprobs_last_n applies to prompt logprobs; set include_prompt_logprobs"
        )


def _check_prompt_alt_tokens_returned(
    response: types.SampleResponse, prompt_alt_tokens_k: int
) -> None:
    """Fail when draws were requested but the server returned none.

    A server that predates `prompt_alt_tokens_k` ignores the request field and
    samples successfully without it; surface that rather than hand back a
    response missing the draws the caller asked for.
    """
    if prompt_alt_tokens_k > 0 and response.prompt_alt_tokens is None:
        raise RuntimeError(
            f"prompt_alt_tokens_k={prompt_alt_tokens_k} was requested but the server returned "
            "no prompt_alt_tokens; it may predate this feature"
        )


def _check_prompt_logprobs_last_n_honored(
    response: types.SampleResponse, prompt_logprobs_last_n: int | None
) -> None:
    """Fail when the prompt logprobs cover tokens before the requested suffix.

    A server that predates `prompt_logprobs_last_n` ignores the request field and
    scores the whole prompt; surface that rather than hand back logprobs for tokens
    the caller asked to skip.
    """
    if prompt_logprobs_last_n is None:
        return
    if response.prompt_logprobs_np is not None:
        excluded = response.prompt_logprobs_np[
            : len(response.prompt_logprobs_np) - prompt_logprobs_last_n
        ]
        scored = bool((~np.isnan(excluded)).any())
    elif response.prompt_logprobs is not None:
        excluded_list = response.prompt_logprobs[
            : len(response.prompt_logprobs) - prompt_logprobs_last_n
        ]
        scored = any(logprob is not None for logprob in excluded_list)
    else:
        return
    if scored:
        raise RuntimeError(
            f"prompt_logprobs_last_n={prompt_logprobs_last_n} was requested but the server "
            "returned prompt logprobs before that suffix; it may predate this feature"
        )


@with_sdk_method_telemetry
# QueueStateObserver (an ABC) is listed before TelemetryProvider (a Protocol, so a
# Generic) so that this MRO puts ABC before Generic, as APIFuture's (ABC, Generic[T])
# does; otherwise no class can derive from both a SamplingClient and an APIFuture.
# Listing ABC among these bases as well would not do it: C3 keeps ABC where
# QueueStateObserver's own MRO puts it, after Generic, and listing it first is an
# MRO error in its own right.
class SamplingClient(QueueStateObserver, TelemetryProvider):
    """Client for text generation and inference from trained or base models.

    The SamplingClient lets you generate text tokens from either a base model or from weights
    you've saved using a TrainingClient. You typically get one by calling
    `service_client.create_sampling_client()` or `training_client.save_weights_and_get_sampling_client()`.

    Key methods:
    - sample() - generate text completions with customizable parameters
    - compute_logprobs() - get log probabilities for prompt tokens

    Create method parameters:
    - `model_path`: Path to saved model weights (starts with 'tinker://')
    - `base_model`: Name of base model to use for inference (e.g., 'Qwen/Qwen3-8B')
    - `retry_config`: Configuration for retrying failed requests

    Example:
    ```python
    sampling_client = service_client.create_sampling_client(base_model="Qwen/Qwen3-8B").result()
    prompt = types.ModelInput.from_ints(tokenizer.encode("The weather today is"))
    params = types.SamplingParams(max_tokens=20, temperature=0.7)
    future = sampling_client.sample(prompt=prompt, sampling_params=params, num_samples=1)
    result = future.result()
    ```

    Multi-processing support:
    This class is picklable, so it can be passed to a separate process/worker to sample. It is also
    safe to pass the same instance of SamplingClient to multiple processes/workers. To avoid pickle,
    pass `get_sampler_handle()` instead and rebuild the client with `SamplingClient.from_sampler_handle()`.

    If you are using Tinker SDK with more than one process you should always create SamplingClient from
    the main process and then pass it to the other processes/workers.
    ServiceClient and TrainingClient should always be managed from the main process.
    """

    def __init__(
        self,
        holder: InternalClientHolder,
        *,
        sampling_session_id: str,
        base_model: str,
        shadow: bool = False,
        retry_config: RetryConfig | None = None,
        record_stability_info: bool = False,
    ):
        self._record_stability_info: bool = record_stability_info
        self.holder = holder
        self._base_model: str = base_model

        if holder.get_client_config().sample_use_retrieve_futures:
            # With the session poller, in-flight samples no longer each hold a
            # retrieve_future connection, so the concurrency limit isn't needed.
            retry_config = dataclasses.replace(retry_config or RetryConfig(), max_connections=None)
        else:
            # The limit on concurrent sampling requests is server-controlled via
            # the client config and always overrides max_connections, even on a
            # caller-provided retry_config.
            retry_config = dataclasses.replace(
                retry_config or RetryConfig(),
                max_connections=holder.get_client_config().sample_max_concurrent_requests,
            )

        if not holder._client_config.sample_enable_stuck_detection:
            retry_config = dataclasses.replace(retry_config, enable_stuck_detection=False)

        # Create retry handler with the provided configuration
        self.retry_handler = _get_retry_handler(
            sampling_session_id, retry_config=retry_config, telemetry=holder.get_telemetry()
        )

        self.feature_gates = set(
            os.environ.get("TINKER_FEATURE_GATES", "async_sampling").split(",")
        )

        self._last_queue_state_logged: float = 0

        self._sampling_session_id: str = sampling_session_id

        # Constant across this client's seq_ids (all in one 1B block); matches
        # the server's request_metadata_hash_tag (seq_id // 1_000_000_000).
        # None until the server allocates it (see _join_sampling_session).
        self._cloned_sampler_id: int | None = 0
        if shadow:
            if holder.get_client_config().sample_join_sampling_session:
                self._cloned_sampler_id = None
            else:
                # Random clone id to avoid collisions with the original client or
                # other unpickled copies. Mod 1B so that 1B*1B stays below 2^63-1.
                self._cloned_sampler_id = int(uuid.uuid4()) % 1_000_000_000 + 1
        self._request_id_counter: int = 1_000_000_000 * (self._cloned_sampler_id or 0)
        self._join_lock = asyncio.Lock()
        self._futures_poller: SessionFuturesPoller | None = None

    @staticmethod
    @capture_exceptions(fatal=True)
    async def _create_impl(
        holder: InternalClientHolder,
        *,
        model_path: str | None,
        base_model: str | None,
        sampling_session_id: str | None,
        retry_config: RetryConfig | None,
        record_stability_info: bool,
    ) -> SamplingClient:
        if sampling_session_id is None:
            sampling_session_id = await holder._create_sampling_session(
                model_path=model_path, base_model=base_model
            )
        if base_model is None:
            base_model = await _fetch_base_model(holder, sampling_session_id)
        return SamplingClient(
            holder,
            sampling_session_id=sampling_session_id,
            base_model=base_model,
            retry_config=retry_config,
            record_stability_info=record_stability_info,
        )

    @staticmethod
    def create(
        holder: InternalClientHolder,
        *,
        model_path: str | None = None,
        base_model: str | None = None,
        sampling_session_id: str | None = None,
        retry_config: RetryConfig | None = None,
        record_stability_info: bool = False,
    ) -> AwaitableConcurrentFuture[SamplingClient]:
        return holder.run_coroutine_threadsafe(
            SamplingClient._create_impl(
                holder,
                model_path=model_path,
                base_model=base_model,
                sampling_session_id=sampling_session_id,
                retry_config=retry_config,
                record_stability_info=record_stability_info,
            )
        )

    async def _send_asample_request(
        self,
        request_id: int,
        num_samples: int,
        prompt: types.ModelInput,
        sampling_params: types.SamplingParams,
        include_prompt_logprobs: bool,
        topk_prompt_logprobs: int,
        topk_sample_logprobs: int,
        target_prompt_logprobs: _TensorDataModel | None,
        prompt_alt_tokens_k: int,
        prompt_logprobs_last_n: int | None,
    ):
        try:
            request = types.SampleRequest(
                sampling_session_id=self._sampling_session_id,
                seq_id=request_id,
                num_samples=num_samples,
                prompt=prompt,
                sampling_params=sampling_params,
                prompt_logprobs=include_prompt_logprobs,
                topk_prompt_logprobs=topk_prompt_logprobs,
                topk_sample_logprobs=topk_sample_logprobs,
                target_prompt_logprobs=target_prompt_logprobs,
                prompt_alt_tokens_k=prompt_alt_tokens_k,
                prompt_logprobs_last_n=prompt_logprobs_last_n,
                record_stability_info=self._record_stability_info,
            )
            with self.holder.aclient(ClientConnectionPoolType.SAMPLE) as client:
                return await client.sampling.asample(
                    request=request,
                    max_retries=0,
                    extra_headers={"X-Tinker-Sampling-Backpressure": "1"},
                )
        except tinker.APIStatusError as e:
            if e.status_code == 429 or self.holder._should_pause_on_billing(
                e.status_code, e.message
            ):
                return None
            raise e

    async def _sample_async_impl(
        self,
        prompt: types.ModelInput,
        num_samples: int,
        sampling_params: types.SamplingParams,
        include_prompt_logprobs: bool,
        topk_prompt_logprobs: int = 0,
        topk_sample_logprobs: int = 0,
        target_prompt_logprobs: _TensorDataModel | None = None,
        prompt_alt_tokens_k: int = 0,
        prompt_logprobs_last_n: int | None = None,
    ) -> types.SampleResponse:
        if self._cloned_sampler_id is None:
            await self._join_sampling_session()
        estimated_bytes_count = self.holder.estimate_bytes_count_in_model_input(prompt)
        request_id = self._request_id_counter
        self._request_id_counter += 1
        try:
            async with self.holder.sample_dispatch_rate_limit(estimated_bytes_count):
                while True:
                    if (
                        self.holder._sample_backoff_until is not None
                        and time.monotonic() < self.holder._sample_backoff_until
                    ):
                        await asyncio.sleep(1)
                        continue

                    untyped_future = await self.holder.execute_with_retries(
                        self._send_asample_request,
                        request_id,
                        num_samples,
                        prompt,
                        sampling_params,
                        include_prompt_logprobs,
                        topk_prompt_logprobs,
                        topk_sample_logprobs,
                        target_prompt_logprobs,
                        prompt_alt_tokens_k,
                        prompt_logprobs_last_n,
                    )
                    if untyped_future is not None:
                        break
                    # Handle backoff
                    backoff_duration = 1 if estimated_bytes_count <= 128 * 1024 else 5
                    self.holder._sample_backoff_until = time.monotonic() + backoff_duration
                    continue

            response = await _APIFuture(
                types.SampleResponse,
                self.holder,
                untyped_future,
                request_start_time=time.time(),
                request_type="Sample",
                queue_state_observer=self,
                futures_poller=self._get_futures_poller(),
            ).result_async()
        except asyncio.CancelledError:
            # The request may have reached the server and will complete there
            # with nobody waiting; keep draining so its event gets acked.
            futures_poller = self._get_futures_poller()
            if futures_poller is not None:
                futures_poller.drain_after_cancel()
            raise
        _check_prompt_alt_tokens_returned(response, prompt_alt_tokens_k)
        _check_prompt_logprobs_last_n_honored(response, prompt_logprobs_last_n)
        return _attach_sequence_ids(response, untyped_future.sample_sequence_ids)

    async def _join_sampling_session(self) -> None:
        """Have the server allocate this clone's id, once, before its first request."""
        async with self._join_lock:
            if self._cloned_sampler_id is not None:
                return

            async def _send_request() -> types.JoinSamplingSessionResponse:
                with self.holder.aclient(ClientConnectionPoolType.SESSION) as client:
                    return await client.service.join_sampling_session(
                        request=types.JoinSamplingSessionRequest(
                            sampling_session_id=self._sampling_session_id
                        )
                    )

            response = await self.holder.execute_with_retries(_send_request)
            self._cloned_sampler_id = response.client_counter
            self._request_id_counter = 1_000_000_000 * response.client_counter

    def _get_futures_poller(self) -> SessionFuturesPoller | None:
        """The session's retrieve_futures poller, or None when the flag is off.

        Lazily created on first use (on the holder's event loop, where sampling
        runs) so a client that never samples starts no background task.
        """
        if not self.holder.get_client_config().sample_use_retrieve_futures:
            return None
        if self._futures_poller is None:
            assert self._cloned_sampler_id is not None, "joined before the first sample"
            self._futures_poller = SessionFuturesPoller(
                self.holder,
                sampling_session_id=self._sampling_session_id,
                cloned_sampler_id=self._cloned_sampler_id,
            )
            # The poll task otherwise outlives this client only as an
            # unreachable cycle (task -> poller -> idle Event -> task), which the
            # GC destroys while pending. The finalizer may run on any thread,
            # including the holder loop, so it must not block on the loop.
            weakref.finalize(
                self, _close_poller_threadsafe, self.holder.get_loop(), self._futures_poller
            ).atexit = False
        return self._futures_poller

    def sample(
        self,
        prompt: types.ModelInput,
        num_samples: int,
        sampling_params: types.SamplingParams,
        include_prompt_logprobs: bool = False,
        topk_prompt_logprobs: int = 0,
        topk_sample_logprobs: int = 0,
        target_prompt_logprobs: types.TensorData | None = None,
        prompt_alt_tokens_k: int = 0,
        prompt_logprobs_last_n: int | None = None,
    ) -> APIFuture[types.SampleResponse]:
        """Generate text completions from the model.

        Args:
        - `prompt`: The input tokens as ModelInput
        - `num_samples`: Number of independent samples to generate
        - `sampling_params`: Parameters controlling generation (temperature, max_tokens, etc.)
        - `include_prompt_logprobs`: Whether to include log probabilities for prompt tokens
        - `topk_prompt_logprobs`: Number of top token log probabilities to return per prompt position
        - `topk_sample_logprobs`: Number of top token log probabilities to return per sampled position
        - `target_prompt_logprobs`: Token ids whose log probabilities to return at each prompt
            position, as an int64 `TensorData` of shape `[len(prompt) - 1, K]`:
            `target_prompt_logprobs[i][j]` is scored at prompt position `i + 1` (position 0
            has no preceding context). Use `-1` for cells you don't need; no logprob is
            computed for them. Dense (`TensorData.from_torch(ids)`) or sparse CSR
            (`TensorData.from_torch_sparse(ids, pad_value=-1)`), which sends and returns
            only the cells you name. The server requires exactly `len(prompt) - 1` rows and
            at least one id, and bounds the cost, `len(prompt) * distinct ids`, the way it
            bounds a top-k width. Rows before the first one that names an id are not scored.
        - `prompt_alt_tokens_k`: Number of tokens to draw, independently and at the request's
            temperature, from the model's next-token distribution at every prompt position
            after the first, in the same prefill. Returned as `SampleResponse.prompt_alt_tokens`:
            two `[len(prompt) - 1, k]` tensors, `tokens` (int64) and `logprobs` (float32),
            whose row `i` covers prompt position `i + 1` (position 0 has no preceding
            context), so `tokens[i]` are alternatives to `prompt[i + 1]`. The server bounds
            `len(prompt) * k` the way it bounds a top-k width.
        - `prompt_logprobs_last_n`: Score only the last N prompt tokens:
            `prompt_logprobs[-N:]` are scored and earlier entries are `None` (likewise for
            `topk_prompt_logprobs` rows). The server can then serve the prefix before them from
            its prefix cache, so scoring a short suffix of a long, recently used prompt costs
            about as much as the suffix. Requires `include_prompt_logprobs`, and must be between
            1 and `len(prompt) - 1`; does not affect `target_prompt_logprobs` or
            `prompt_alt_tokens_k`. None (the default) scores the whole prompt.

        Returns:
        - An `APIFuture` containing the `SampleResponse` with generated text and other logprob
            information. Await it, or call `.result()`. The SDK retries failed requests
            itself; keep waiting on this future rather than cancelling it and calling
            `sample()` again, which only moves the request to the back of the queue.

        Example:
        ```python
        prompt = types.ModelInput.from_ints(tokenizer.encode("The weather today is"))
        params = types.SamplingParams(max_tokens=20, temperature=0.7)
        future = sampling_client.sample(prompt=prompt, sampling_params=params, num_samples=1)
        result = future.result()  # or `await future`
        for sequence in result.sequences:
            print(tokenizer.decode(sequence.tokens))
        ```

        Example: log probabilities of chosen token ids at chosen prompt positions.
        `max_tokens=1` makes the request a single prefill of the prompt (one token is still
        generated, and can be ignored); `target_prompt_logprobs` names the ids to score. Here,
        we score one candidate token at the last position in the prompt and send in a sparse tensor:
        ```python
        tokens = tokenizer.encode("Hello world")
        position = len(tokens) - 1
        ids = torch.full((len(tokens) - 1, 1), -1, dtype=torch.int64)
        ids[position - 1, 0] = candidate_token_id  # row i - 1 scores prompt position i
        target = types.TensorData.from_torch_sparse(ids, pad_value=-1)
        future = sampling_client.sample(
            prompt=types.ModelInput.from_ints(tokens),
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=1),
            include_prompt_logprobs=True,
            target_prompt_logprobs=target,
        )
        result = future.result()
        prompt_logprobs = result.prompt_logprobs  # [len(tokens)], None at position 0
        actual_token_logprob = prompt_logprobs[position]
        target_logprobs = result.target_prompt_logprobs.to_torch()  # [len(tokens) - 1, 1]
        candidate_token_logprob = target_logprobs[position - 1, 0]
        ```

        Example: alternatives to every prompt token, drawn from the model's own distribution
        at that position in a single prefill (`max_tokens=1`; the generated token can be ignored):
        ```python
        tokens = tokenizer.encode("The weather today is")
        result = sampling_client.sample(
            prompt=types.ModelInput.from_ints(tokens),
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=1, temperature=1.0),
            prompt_alt_tokens_k=4,
        ).result()
        alt_tokens = result.prompt_alt_tokens.tokens.to_torch()  # [len(tokens) - 1, 4]
        alt_logprobs = result.prompt_alt_tokens.logprobs.to_torch()  # [len(tokens) - 1, 4]
        alternatives_to_last_token = alt_tokens[-1]  # row i covers prompt position i + 1
        ```
        """
        # Validate up front so a bad tensor fails here, not in the retry loop.
        target_prompt_logprobs_model = None
        if target_prompt_logprobs is not None:
            _check_target_prompt_logprobs(target_prompt_logprobs)
            target_prompt_logprobs_model = _tensor_data_to_model(target_prompt_logprobs)
        _check_prompt_alt_tokens_k(prompt_alt_tokens_k)
        _check_prompt_logprobs_last_n(prompt_logprobs_last_n, include_prompt_logprobs)

        sample_args = _SampleArgs(
            prompt=prompt,
            num_samples=num_samples,
            sampling_params=sampling_params,
            include_prompt_logprobs=include_prompt_logprobs,
            topk_prompt_logprobs=topk_prompt_logprobs,
            topk_sample_logprobs=topk_sample_logprobs,
            target_prompt_logprobs=target_prompt_logprobs_model,
            prompt_alt_tokens_k=prompt_alt_tokens_k,
            prompt_logprobs_last_n=prompt_logprobs_last_n,
        )
        retry_key = (self._sampling_session_id, sample_args)

        async def _sample_async():
            return await self._sample_async_impl(**sample_args)

        @capture_exceptions(fatal=True)
        async def _sample_async_with_retries() -> types.SampleResponse:
            async with self.holder._retry_detector.watch(retry_key):
                return await self.retry_handler.execute(_sample_async)

        @capture_exceptions(fatal=True)
        async def _sample_async_without_retries() -> types.SampleResponse:
            # `self` must stay in this closure: @capture_exceptions finds the
            # TelemetryProvider through `inspect.getclosurevars(...).nonlocals["self"]`.
            async with self.holder._retry_detector.watch(retry_key):
                return await _sample_async()

        # TODO make max_tokens a required field
        if self.holder._client_config.sample_no_retries:
            return _AwaitableFutureCompatWrapper(
                self.holder.run_coroutine_threadsafe(_sample_async_without_retries()).future()
            )

        return _AwaitableFutureCompatWrapper(
            self.holder.run_coroutine_threadsafe(_sample_async_with_retries()).future()
        )

    @deprecated(
        "DEPRECATED: SamplingClient.sample_async() is deprecated and will be removed in a "
        "future tinker SDK version. Use `await SamplingClient.sample(...)` instead; sample() "
        "returns an APIFuture that can be awaited.",
        category=FutureWarning,
    )
    async def sample_async(
        self,
        prompt: types.ModelInput,
        num_samples: int,
        sampling_params: types.SamplingParams,
        include_prompt_logprobs: bool = False,
        topk_prompt_logprobs: int = 0,
        topk_sample_logprobs: int = 0,
        target_prompt_logprobs: types.TensorData | None = None,
        prompt_alt_tokens_k: int = 0,
        prompt_logprobs_last_n: int | None = None,
    ) -> types.SampleResponse:
        """Deprecated: use `await sampling_client.sample(...)`; `sample()` returns an `APIFuture`
        that can be awaited. This method will be removed in a subsequent release."""
        return await self.sample(
            prompt,
            num_samples,
            sampling_params,
            include_prompt_logprobs,
            topk_prompt_logprobs,
            topk_sample_logprobs,
            target_prompt_logprobs,
            prompt_alt_tokens_k,
            prompt_logprobs_last_n,
        )

    def compute_logprobs(
        self, prompt: types.ModelInput, prompt_logprobs_last_n: int | None = None
    ) -> APIFuture[list[float | None]]:
        """Compute log probabilities for prompt tokens.

        Args:
        - `prompt`: The input tokens as ModelInput
        - `prompt_logprobs_last_n`: Score only the last N tokens: `logprobs[-N:]` are scored
            and earlier entries are None, and the server can serve the prefix before them from
            its prefix cache. Must be between 1 and `len(prompt) - 1`. None (the default) scores
            the whole prompt.

        Returns:
        - An `APIFuture` containing a list of log probabilities for each token in the prompt.
            None values indicate tokens where log probabilities couldn't be computed or
            were not requested. Await it, or call `.result()`.

        Example:
        ```python
        prompt = types.ModelInput.from_ints(tokenizer.encode("Hello world"))
        future = sampling_client.compute_logprobs(prompt)
        logprobs = future.result()  # or `await future`
        for i, logprob in enumerate(logprobs):
            if logprob is not None:
                print(f"Token {i}: logprob = {logprob:.4f}")
        ```

        Example: log P(completion | context) for several completions of one long context.
        After the first call, the server can serve the context from its prefix cache:
        ```python
        context = tokenizer.encode(long_context)
        for completion in completions:
            completion_tokens = tokenizer.encode(completion)
            logprobs = sampling_client.compute_logprobs(
                types.ModelInput.from_ints(context + completion_tokens),
                prompt_logprobs_last_n=len(completion_tokens),
            ).result()
            completion_logprob = sum(logprobs[-len(completion_tokens):])
        ```
        """
        _check_prompt_logprobs_last_n(prompt_logprobs_last_n, include_prompt_logprobs=True)

        sample_args = _SampleArgs(
            prompt=prompt,
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=1),
            include_prompt_logprobs=True,
            prompt_logprobs_last_n=prompt_logprobs_last_n,
        )
        retry_key = (self._sampling_session_id, sample_args)

        async def _compute_logprobs_async() -> list[float | None]:
            sample_res = await self._sample_async_impl(**sample_args)
            return cast(list[float | None], sample_res.prompt_logprobs)

        @capture_exceptions(fatal=True)
        async def _compute_logprobs_async_with_retries() -> list[float | None]:
            async with self.holder._retry_detector.watch(retry_key):
                return await self.retry_handler.execute(_compute_logprobs_async)

        return _AwaitableFutureCompatWrapper(
            self.holder.run_coroutine_threadsafe(_compute_logprobs_async_with_retries()).future()
        )

    @deprecated(
        "DEPRECATED: SamplingClient.compute_logprobs_async() is deprecated and will be removed "
        "in a future tinker SDK version. Use `await SamplingClient.compute_logprobs(...)` "
        "instead; compute_logprobs() returns an APIFuture that can be awaited.",
        category=FutureWarning,
    )
    async def compute_logprobs_async(
        self, prompt: types.ModelInput, prompt_logprobs_last_n: int | None = None
    ) -> list[float | None]:
        """Deprecated: use `await sampling_client.compute_logprobs(...)`; `compute_logprobs()`
        returns an `APIFuture` that can be awaited. This method will be removed in a
        subsequent release."""
        return await self.compute_logprobs(prompt, prompt_logprobs_last_n)

    def get_tokenizer(self) -> PreTrainedTokenizer:
        """Get the tokenizer for the current model.

        Returns:
        - `PreTrainedTokenizer` compatible with the model
        """
        return _load_tokenizer_from_model_info(self._base_model)

    def _get_sampler_submit(self) -> AwaitableConcurrentFuture[types.GetSamplerResponse]:
        """The server's record of this sampler, including the `model_path` it was created from,
        which the client does not keep."""
        return self.holder.run_coroutine_threadsafe(
            _fetch_sampler(self.holder, self._sampling_session_id)
        )

    def get_base_model(self) -> str:
        """The base model name of this sampler, e.g. "Qwen/Qwen3-8B".

        Known since the client was created, so this never waits on the server.
        """
        return self._base_model

    @deprecated(
        "DEPRECATED: SamplingClient.get_base_model_async() is deprecated and will be removed in "
        "a future tinker SDK version. Use SamplingClient.get_base_model() instead; it answers "
        "from the client without a request.",
        category=FutureWarning,
    )
    async def get_base_model_async(self) -> str:
        """Deprecated: use `sampling_client.get_base_model()`, which no longer waits on the
        server. This method will be removed in a subsequent release."""
        return self._base_model

    def get_telemetry(self) -> Telemetry | None:
        return self.holder.get_telemetry()

    def _pickle_state(self) -> _SamplingClientPickleState:
        return _SamplingClientPickleState(
            session_id=self.holder.get_session_id(),
            sampling_session_id=self._sampling_session_id,
            holder=self.holder.shadow_config,
            base_model=self._base_model,
            record_stability_info=self._record_stability_info,
        )

    def __reduce__(self) -> tuple[Any, tuple[_SamplingClientPickleState]]:
        """Enable pickling of SamplingClient for multi-process use.

        Serializes into a ``_SamplingClientPickleState`` dataclass.
        """
        return (_unpickle_sampling_client, (self._pickle_state(),))

    def get_sampler_handle(self) -> str:
        """Get a string handle to this client's sampler.

        A pickle-free alternative for passing a SamplingClient to other processes.
        Every `SamplingClient.from_sampler_handle` call on the handle, in any
        process and any number of times, creates a new client for the same sampler.
        The handle carries no credentials.
        """
        state = self._pickle_state()
        state = dataclasses.replace(state, holder=state.holder.without_credentials())
        payload = json.dumps(dataclasses.asdict(state), separators=(",", ":"))
        return base64.urlsafe_b64encode(payload.encode()).decode()

    @staticmethod
    def from_sampler_handle(handle: str, *, api_key: str | None = None) -> SamplingClient:
        """Create a SamplingClient for the sampler behind `handle`.

        The new client authenticates with this process's credentials, resolved
        the same way as for `ServiceClient()`.

        Args:
        - `handle`: A handle from `get_sampler_handle`.
        - `api_key`: API key to use instead of the one resolved from the environment.
        """
        from ..internal_client_holder import _ShadowHolderConfig

        fields = json.loads(base64.urlsafe_b64decode(handle))
        holder = _ShadowHolderConfig(**fields.pop("holder"))
        state = _SamplingClientPickleState(
            **fields, holder=dataclasses.replace(holder, api_key=api_key)
        )
        return _unpickle_sampling_client(state)

    def on_queue_state_change(
        self, queue_state: QueueState, queue_state_reason: str | None
    ) -> None:
        QUEUE_STATE_LOG_INTERVAL = 60
        if queue_state == QueueState.ACTIVE:
            return
        if time.time() - self._last_queue_state_logged < QUEUE_STATE_LOG_INTERVAL:
            return
        if not queue_state_reason:
            if queue_state == QueueState.PAUSED_RATE_LIMIT:
                queue_state_reason = "concurrent sampler weights limit hit"
            elif queue_state == QueueState.PAUSED_CAPACITY:
                queue_state_reason = "Tinker backend is running short on capacity, please wait"
            else:
                queue_state_reason = "unknown"
        self._last_queue_state_logged = time.time()

        logger.warning(
            f"Sampling is paused for sampler {self._sampling_session_id}. Reason: {queue_state_reason}"
        )


async def _fetch_sampler(
    holder: InternalClientHolder, sampling_session_id: str
) -> types.GetSamplerResponse:
    async def _send_request() -> types.GetSamplerResponse:
        with holder.aclient(ClientConnectionPoolType.TRAIN) as client:
            return await client.get(
                f"/api/v1/samplers/{sampling_session_id}", cast_to=types.GetSamplerResponse
            )

    return await holder.execute_with_retries(_send_request)


async def _fetch_base_model(holder: InternalClientHolder, sampling_session_id: str) -> str:
    """The sampler's base model name, fetched once by the paths that create a `SamplingClient`
    without already knowing it."""
    return (await _fetch_sampler(holder, sampling_session_id)).base_model


def _close_poller_threadsafe(loop: asyncio.AbstractEventLoop, poller: SessionFuturesPoller) -> None:
    # The loop is never closed, but at interpreter exit its self-pipe may be
    # gone; there is nothing left to cancel by then.
    with contextlib.suppress(RuntimeError):
        loop.call_soon_threadsafe(poller.close)


def _unpickle_sampling_client(state: _SamplingClientPickleState) -> SamplingClient:
    """Reconstruct a SamplingClient from pickled state.

    Creates a shadow InternalClientHolder and builds a new SamplingClient.
    """
    from ..internal_client_holder import InternalClientHolder

    holder = InternalClientHolder.get_shadow_holder(state.session_id, state.holder)
    return SamplingClient(
        holder,
        sampling_session_id=state.sampling_session_id,
        base_model=state.base_model,
        shadow=True,
        record_stability_info=state.record_stability_info,
    )


@lru_cache(maxsize=100)
def _get_retry_handler(
    name: str, retry_config: RetryConfig | None = None, telemetry: Telemetry | None = None
) -> RetryHandler:
    retry_config = retry_config or RetryConfig()
    return RetryHandler(config=retry_config, name=name, telemetry=telemetry)


@lru_cache(maxsize=32)
def _load_tokenizer_from_model_info(
    model_name: str, tokenizer_id: str | None = None
) -> PreTrainedTokenizer:
    """Load a tokenizer given a model name and optional tokenizer_id.

    This is a shared helper used by both TrainingClient and SamplingClient.

    Args:
        model_name: The model name (e.g., "Qwen/Qwen3-8B")
        tokenizer_id: Optional explicit tokenizer ID. If None, heuristics are applied.

    Returns:
        The loaded PreTrainedTokenizer
    """
    from transformers.models.auto.tokenization_auto import AutoTokenizer

    model_name = model_name.split(":")[0]

    # Use tokenizer_id if provided, otherwise fall back to heuristic logic
    kwargs = {}
    if tokenizer_id is None:
        # We generally adhere to the huggingface convention of "<org>/<model>" but
        # in some cases we'll deploy variants using the format
        # "<org>/<model>/<variant>". In that case, we want to load the tokenizer
        # using the huggingface convention.
        if model_name.startswith("meta-llama/Llama-3"):
            # Avoid gating of Llama 3 models:
            tokenizer_id = "thinkingmachineslabinc/meta-llama-3-instruct-tokenizer"
        elif model_name.count("/") == 2:
            org, model, _variant = model_name.split("/", 2)
            tokenizer_id = f"{org}/{model}"
        else:
            tokenizer_id = model_name

    if tokenizer_id.startswith(("TML/", "thinkingmachines/")):
        try:
            from tml_tokenizers.tinker_tokenizers import get_tinker_tokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Thinking Machines models do not support get_tokenizer. Prefer to construct a "
                "renderer with tml-renderers instead: https://pypi.org/project/tml-renderers/"
            ) from exc

        if (tokenizer := get_tinker_tokenizer(tokenizer_id)) is not None:
            return tokenizer

    if tokenizer_id == "moonshotai/Kimi-K2-Thinking":
        kwargs = {
            "trust_remote_code": True,
            "revision": "612681931a8c906ddb349f8ad0f582cb552189cd",
        }

    if tokenizer_id in ("moonshotai/Kimi-K2.5-Text-Only", "moonshotai/Kimi-K2.5"):
        tokenizer_id = "moonshotai/Kimi-K2.5"
        kwargs = {
            "trust_remote_code": True,
            "revision": "4d01dfe0332d63057c186e0b262165819efb6611",
        }

    if tokenizer_id == "moonshotai/Kimi-K2.6":
        tokenizer_id = "moonshotai/Kimi-K2.6"
        kwargs = {
            "trust_remote_code": True,
            "revision": "b5aabbfb20227ed42becbf5541dbffd213942c58",
        }

    if tokenizer_id == "moonshotai/Kimi-K3":
        kwargs = {
            "trust_remote_code": True,
            "revision": "f831ab66814297da540d832a5235f8e904f29d06",
        }

    if tokenizer_id == "moonshotai/Kimi-K3.1-Pro":
        kwargs = {
            "trust_remote_code": True,
            "revision": "d9e99b0792a5e93b78ea9bea62a68167e36ddd9e",
        }

    if tokenizer_id == "Qwen/Qwen4-35B-A3B":
        kwargs = {
            "trust_remote_code": True,
            "revision": "849378c8db0d4537b7c6731738147378729d8920",
        }

    return AutoTokenizer.from_pretrained(tokenizer_id, fast=True, **kwargs)
