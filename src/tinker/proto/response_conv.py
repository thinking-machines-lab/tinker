"""Conversion helpers for proto responses to SDK types.

Deserializes proto wire format into SDK types (SampleResponse,
ForwardBackwardOutput, etc.).
"""

from __future__ import annotations

import numpy as np

from tinker.proto import tinker_public_pb2 as public_pb
from tinker.types.prompt_alt_tokens import PromptAltTokens
from tinker.types.forward_backward_output import ForwardBackwardOutput
from tinker.types.sample_response import SampleResponse
from tinker.types.sampled_sequence import SampledSequence
from tinker.types.stop_reason import StopReason
from tinker.types.tensor_data import TensorData
from tinker.types.tensor_dtype import TensorDtype
from tinker.types.topk_logprobs import TopkLogprobs

# Set of model classes that support proto deserialization.
# Used by api_future_impl to decide whether to send Accept: application/x-protobuf.
PROTO_SUPPORTED_TYPES: set[type] = {SampleResponse, ForwardBackwardOutput}

# Proto enum -> SDK string mapping
_STOP_REASON_TO_STR: dict[int, StopReason] = {
    public_pb.STOP_REASON_STOP: "stop",
    public_pb.STOP_REASON_LENGTH: "length",
}

# Proto DType enum -> numpy dtype for frombuffer reads. bfloat16 arrives as
# uint16 bytes and is cast to float32 before being placed in TensorData (which
# only supports float32 | int64 on the public wire).
_PROTO_DTYPE_TO_NUMPY: dict[int, np.dtype] = {
    public_pb.DTYPE_FLOAT32: np.dtype(np.float32),
    public_pb.DTYPE_INT64: np.dtype(np.int64),
    public_pb.DTYPE_INT32: np.dtype(np.int32),
    public_pb.DTYPE_BFLOAT16: np.dtype(np.uint16),
}

# Proto DType -> public TensorDtype. Integer widths (int32, int64) collapse to
# "int64" and bfloat16 collapses to "float32" to maintain compatibility with
# the JSON response shape (TensorDtype is Literal["float32", "int64"]).
_PROTO_DTYPE_TO_TENSOR_DTYPE: dict[int, TensorDtype] = {
    public_pb.DTYPE_FLOAT32: "float32",
    public_pb.DTYPE_BFLOAT16: "float32",
    public_pb.DTYPE_INT64: "int64",
    public_pb.DTYPE_INT32: "int64",
}


def _deserialize_topk_logprobs(topk: public_pb.TopkLogprobs) -> TopkLogprobs | None:
    n, k = topk.length, topk.k
    if n == 0 or k == 0:
        return None
    return TopkLogprobs(
        token_ids=np.ndarray((n, k), dtype=np.int32, buffer=topk.token_ids).copy(),
        logprobs=np.ndarray((n, k), dtype=np.float32, buffer=topk.logprobs).copy(),
    )


def deserialize_sample_response(proto_bytes: bytes) -> SampleResponse:
    """Deserialize proto bytes into a SampleResponse."""
    proto = public_pb.SampleResponse()
    proto.ParseFromString(proto_bytes)

    sequences = []
    for seq in proto.sequences:
        stop_reason = _STOP_REASON_TO_STR.get(seq.stop_reason)
        if stop_reason is None:
            raise ValueError(
                f"Unknown stop_reason enum value {seq.stop_reason} in proto SampleResponse"
            )
        tokens_np = np.frombuffer(seq.tokens, dtype=np.int32).copy()
        logprobs_np = (
            np.frombuffer(seq.logprobs, dtype=np.float32).copy() if seq.logprobs else None
        )
        topk_logprobs_np = (
            _deserialize_topk_logprobs(seq.topk_sampled_logprobs)
            if seq.HasField("topk_sampled_logprobs")
            else None
        )
        sequences.append(
            SampledSequence(
                stop_reason=stop_reason,
                # Identity comes from the submission; the client stamps it
                # before the response reaches callers, making the field's
                # str contract true.
                sequence_id=None,  # type: ignore[arg-type]
                tokens_np=tokens_np,
                logprobs_np=logprobs_np,
                topk_logprobs_np=topk_logprobs_np,
            )
        )

    prompt_logprobs_np: np.ndarray | None = None
    if proto.prompt_logprobs:
        prompt_logprobs_np = np.frombuffer(proto.prompt_logprobs, dtype=np.float32).copy()

    topk_prompt_logprobs_np = (
        _deserialize_topk_logprobs(proto.topk_prompt_logprobs)
        if proto.HasField("topk_prompt_logprobs")
        else None
    )

    return SampleResponse(
        sequences=sequences,
        prompt_logprobs_np=prompt_logprobs_np,
        topk_prompt_logprobs_np=topk_prompt_logprobs_np,
        target_prompt_logprobs=(
            _tensor_data_from_proto(proto.target_prompt_logprobs)
            if proto.HasField("target_prompt_logprobs")
            else None
        ),
        prompt_alt_tokens=(
            PromptAltTokens(
                tokens=_tensor_data_from_proto(proto.prompt_alt_tokens.tokens),
                logprobs=_tensor_data_from_proto(proto.prompt_alt_tokens.logprobs),
            )
            if proto.HasField("prompt_alt_tokens")
            else None
        ),
        prompt_cache_hit_tokens=proto.prompt_cache_hit_tokens,
    )


def _tensor_data_from_proto(msg: public_pb.Tensor) -> TensorData:
    """Decode a public proto ``Tensor`` into a ``TensorData``, keeping a sparse
    CSR layout sparse. Inverse of ``request_conv._tensor_data_to_proto``."""
    np_dtype = _PROTO_DTYPE_TO_NUMPY.get(msg.dtype)
    dtype = _PROTO_DTYPE_TO_TENSOR_DTYPE.get(msg.dtype)
    if np_dtype is None or dtype is None:
        raise ValueError(f"Unsupported proto dtype: {msg.dtype}")
    shape = list(msg.shape)
    if msg.HasField("sparse_csr"):
        csr = msg.sparse_csr
        return TensorData(
            data=_widen_proto_values(np.frombuffer(csr.values, dtype=np_dtype), msg.dtype),
            dtype=dtype,
            shape=shape,
            sparse_crow_indices=np.frombuffer(csr.crow_indices, dtype=np.int64).tolist(),
            sparse_col_indices=np.frombuffer(csr.col_indices, dtype=np.int64).tolist(),
        )
    return TensorData(
        data=_widen_proto_values(np.frombuffer(msg.dense, dtype=np_dtype), msg.dtype),
        dtype=dtype,
        shape=shape,
    )


def _widen_proto_values(values: np.ndarray, dtype: int) -> np.ndarray:
    if dtype == public_pb.DTYPE_BFLOAT16:
        # The encoded bits are the high half of the IEEE float32 representation.
        return (values.astype(np.uint32) << 16).view(np.float32)
    if dtype == public_pb.DTYPE_INT32:
        return values.astype(np.int64)
    return values


def _decode_batched_tensor_to_per_datum_arrays(
    bt: public_pb.BatchedTensor,
) -> list[np.ndarray]:
    """Slice a BatchedTensor into per-datum flat numpy arrays.

    Widens to the public ``TensorDtype`` so the resulting numpy dtype
    matches the ``TensorData.dtype`` label the caller sets:

    - ``DTYPE_BFLOAT16``: uint16 bytes → upper 16 bits of float32 (bit-exact
      for finite bf16).
    - ``DTYPE_INT32``: cast to int64 (matches the JSON path's collapse of
      any non-floating-point dtype to ``"int64"``).

    Both widenings preserve element count, so the per-datum byte offsets
    (still indexed against the pre-widening itemsize) keep slicing the
    widened buffer correctly. Returned arrays are flat (1-D); the caller
    reshapes using the ``trailing_shape`` from the proto.
    """
    np_dtype = _PROTO_DTYPE_TO_NUMPY.get(bt.dtype)
    if np_dtype is None:
        raise ValueError(f"Unsupported proto DType value: {bt.dtype}")
    offsets = np.frombuffer(bt.offsets, dtype=np.int64)
    buf = _widen_proto_values(np.frombuffer(bt.data, dtype=np_dtype), bt.dtype)

    # Offsets index into the pre-widening byte stream; convert to element
    # indices on ``buf``. Element count is preserved by both widenings
    # (1:1 elements), so the same indices apply.
    src_itemsize = np_dtype.itemsize
    per_datum: list[np.ndarray] = []
    for i in range(len(offsets) - 1):
        start = int(offsets[i]) // src_itemsize
        end = int(offsets[i + 1]) // src_itemsize
        per_datum.append(buf[start:end])
    return per_datum


def deserialize_forward_backward_output(proto_bytes: bytes) -> ForwardBackwardOutput:
    """Deserialize proto bytes into a ``ForwardBackwardOutput``.

    Supports any number of ArrayRecord chunks (v1 emits exactly one batched
    record; future chunked emission is transparent to this path).
    """
    proto = public_pb.ForwardBackwardOutput()
    proto.ParseFromString(proto_bytes)

    metrics = {k: float(v) for k, v in proto.metrics.items()}

    if not proto.loss_fn_outputs:
        return ForwardBackwardOutput(
            loss_fn_output_type=proto.loss_fn_output_type or "ArrayRecord",
            loss_fn_outputs=[],
            metrics=metrics,
        )

    # Bare class name — maintains compatibility with the JSON response shape.
    class_name = proto.loss_fn_output_type.rsplit(":", 1)[-1]

    # Collect per-datum arrays + metadata across every chunk. Field names are
    # invariant across chunks (enforced by the writer — same ArrayRecord
    # subclass for all datums in one response), but trailing shape and dtype
    # are per-chunk: ragged outputs (e.g. variable-K loss fields) arrive as
    # multiple internally-rectangular chunks.
    per_field_datum_arrays: dict[str, list[np.ndarray]] = {}
    per_field_datum_meta: dict[str, list[tuple[TensorDtype, list[int]]]] = {}
    for record in proto.loss_fn_outputs:
        for name, bt in record.fields.items():
            tensor_dtype = _PROTO_DTYPE_TO_TENSOR_DTYPE.get(bt.dtype)
            if tensor_dtype is None:
                raise ValueError(f"Unsupported proto DType on field {name}: {bt.dtype}")
            chunk_datums = _decode_batched_tensor_to_per_datum_arrays(bt)
            per_field_datum_arrays.setdefault(name, []).extend(chunk_datums)
            chunk_meta: tuple[TensorDtype, list[int]] = (
                tensor_dtype,
                list(bt.trailing_shape),
            )
            per_field_datum_meta.setdefault(name, []).extend([chunk_meta] * len(chunk_datums))

    # Prefer ArrayRecord.num_datums (authoritative and survives server-side
    # filters like drop_fwdbwd_logprobs that may strip every field). Fall back
    # to the first-field count for encoded messages predating num_datums.
    num_datums = sum(r.num_datums for r in proto.loss_fn_outputs)
    if num_datums == 0 and per_field_datum_arrays:
        num_datums = len(next(iter(per_field_datum_arrays.values())))

    loss_fn_outputs: list[dict[str, TensorData]] = []
    for i in range(num_datums):
        datum: dict[str, TensorData] = {}
        for name, per_datum in per_field_datum_arrays.items():
            tensor_dtype, trailing_shape = per_field_datum_meta[name][i]
            arr = per_datum[i]
            # Leading dim = total elements / product(trailing_shape).
            trailing_elems = 1
            for s in trailing_shape:
                trailing_elems *= s
            leading = arr.size // trailing_elems if trailing_elems else 0
            shape = [leading, *trailing_shape]
            datum[name] = TensorData(
                data=arr,
                dtype=tensor_dtype,
                shape=shape,
            )
        loss_fn_outputs.append(datum)

    return ForwardBackwardOutput(
        loss_fn_output_type=class_name,
        loss_fn_outputs=loss_fn_outputs,
        metrics=metrics,
    )


def deserialize_proto_response(proto_bytes: bytes, model_cls: type) -> object:
    """Deserialize a proto response based on the expected model class.

    Dispatches to the appropriate deserializer based on model_cls.
    Raises ValueError for unsupported types.
    """
    if model_cls is SampleResponse:
        return deserialize_sample_response(proto_bytes)
    if model_cls is ForwardBackwardOutput:
        return deserialize_forward_backward_output(proto_bytes)
    raise ValueError(f"Proto deserialization not supported for {model_cls}")
