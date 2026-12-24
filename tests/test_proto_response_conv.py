"""SDK-side tests for proto response deserialization.

The bulk per-datum decode is property-tested with hypothesis (varying dtype ×
leading dim × trailing shape × n_datums); edge cases that exercise specific
code paths (empty record, num_datums-only record, dispatch) stay hand-crafted.
"""

from __future__ import annotations

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.strategies import DrawFn

from tinker.proto import tinker_public_pb2 as public_pb
from tinker.proto.response_conv import (
    PROTO_SUPPORTED_TYPES,
    deserialize_forward_backward_output,
    deserialize_proto_response,
    deserialize_sample_response,
)
from tinker.types.forward_backward_output import ForwardBackwardOutput


def _build_fwdbwd_proto(
    type_tag: str,
    *,
    metrics: dict[str, float] | None = None,
    fields: dict[str, tuple[np.ndarray, list[int], int]] | None = None,
) -> bytes:
    """Build a proto ForwardBackwardOutput fixture.

    fields: name -> (concatenated data, per-datum byte sizes, dtype enum)
    """
    msg = public_pb.ForwardBackwardOutput()
    msg.loss_fn_output_type = type_tag
    for k, v in (metrics or {}).items():
        msg.metrics[k] = v
    if fields:
        record = msg.loss_fn_outputs.add()
        record.type_tag = type_tag
        # Per-field offsets encode the datum boundaries; num_datums carries the
        # same count at the record level so the SDK can recover it when every
        # field is stripped by a server-side filter (drop_fwdbwd_logprobs).
        record.num_datums = len(next(iter(fields.values()))[1])
        for fname, (arr, sizes, dtype_enum) in fields.items():
            bt = record.fields[fname]
            bt.data = arr.tobytes()
            offsets = np.cumsum([0] + sizes, dtype=np.int64)
            bt.offsets = offsets.tobytes()
            bt.dtype = dtype_enum
    return msg.SerializeToString()


def test_forward_backward_output_in_proto_supported_types() -> None:
    assert ForwardBackwardOutput in PROTO_SUPPORTED_TYPES


def test_deserialize_sample_response_target_logprobs() -> None:
    """The answer tensor decodes to a TensorData in the layout it was sent:
    dense stays dense, sparse CSR keeps its indices, and both densify to the
    same matrix (0.0 in placeholder cells)."""
    dense = np.array([[-0.5, 0.0, -1.5], [-2.5, 0.0, 0.0]], dtype=np.float32)

    msg = public_pb.SampleResponse()
    msg.target_prompt_logprobs.dense = dense.tobytes()
    msg.target_prompt_logprobs.dtype = public_pb.DTYPE_FLOAT32
    msg.target_prompt_logprobs.shape.extend([2, 3])
    resp = deserialize_sample_response(msg.SerializeToString())
    assert resp.target_prompt_logprobs is not None
    assert resp.target_prompt_logprobs.dtype == "float32" and resp.target_prompt_logprobs.shape == [
        2,
        3,
    ]
    assert resp.target_prompt_logprobs.sparse_crow_indices is None
    np.testing.assert_array_equal(resp.target_prompt_logprobs.to_numpy(), dense)

    msg = public_pb.SampleResponse()
    msg.target_prompt_logprobs.sparse_csr.values = np.array(
        [-0.5, -1.5, -2.5], dtype=np.float32
    ).tobytes()
    msg.target_prompt_logprobs.sparse_csr.crow_indices = np.array(
        [0, 2, 3], dtype=np.int64
    ).tobytes()
    msg.target_prompt_logprobs.sparse_csr.col_indices = np.array(
        [0, 2, 0], dtype=np.int64
    ).tobytes()
    msg.target_prompt_logprobs.dtype = public_pb.DTYPE_FLOAT32
    msg.target_prompt_logprobs.shape.extend([2, 3])
    resp = deserialize_sample_response(msg.SerializeToString())
    assert resp.target_prompt_logprobs is not None
    assert resp.target_prompt_logprobs.sparse_crow_indices == [0, 2, 3]
    assert resp.target_prompt_logprobs.sparse_col_indices == [0, 2, 0]
    assert resp.target_prompt_logprobs.data == [-0.5, -1.5, -2.5]
    np.testing.assert_array_equal(resp.target_prompt_logprobs.to_numpy(), dense)

    assert (
        deserialize_sample_response(
            public_pb.SampleResponse().SerializeToString()
        ).target_prompt_logprobs
        is None
    )


def test_deserialize_sample_response_prompt_alt_tokens() -> None:
    """The wire's int32 ids and float32 logprobs decode to a `PromptAltTokens` of
    int64 ids and float32 logprobs with the wire shape; an unset field means none
    were requested."""
    tokens = np.array([[12, 13], [22, 23], [32, 33]], dtype=np.int32)
    logprobs = np.array([[-0.1, -0.2], [-1.1, -1.2], [-2.1, -2.2]], dtype=np.float32)

    msg = public_pb.SampleResponse()
    msg.prompt_alt_tokens.tokens.dense = tokens.tobytes()
    msg.prompt_alt_tokens.tokens.dtype = public_pb.DTYPE_INT32
    msg.prompt_alt_tokens.tokens.shape.extend([3, 2])
    msg.prompt_alt_tokens.logprobs.dense = logprobs.tobytes()
    msg.prompt_alt_tokens.logprobs.dtype = public_pb.DTYPE_FLOAT32
    msg.prompt_alt_tokens.logprobs.shape.extend([3, 2])
    resp = deserialize_sample_response(msg.SerializeToString())
    draws = resp.prompt_alt_tokens
    assert draws is not None
    assert draws.tokens.dtype == "int64" and draws.tokens.shape == [3, 2]
    np.testing.assert_array_equal(draws.tokens.to_numpy(), tokens)
    assert draws.logprobs.dtype == "float32" and draws.logprobs.shape == [3, 2]
    np.testing.assert_array_equal(draws.logprobs.to_numpy(), logprobs)

    assert (
        deserialize_sample_response(
            public_pb.SampleResponse().SerializeToString()
        ).prompt_alt_tokens
        is None
    )


def test_deserialize_sample_response_topk_sampled_logprobs() -> None:
    token_ids = np.array([[31, 41], [32, 42]], dtype=np.int32)
    logprobs = np.array([[-1.5, -2.5], [-1.25, -2.25]], dtype=np.float32)

    msg = public_pb.SampleResponse()
    with_topk = msg.sequences.add()
    with_topk.stop_reason = public_pb.STOP_REASON_LENGTH
    with_topk.tokens = np.array([21, 22], dtype=np.int32).tobytes()
    with_topk.topk_sampled_logprobs.token_ids = token_ids.tobytes()
    with_topk.topk_sampled_logprobs.logprobs = logprobs.tobytes()
    with_topk.topk_sampled_logprobs.k = 2
    with_topk.topk_sampled_logprobs.length = 2
    without_topk = msg.sequences.add()
    without_topk.stop_reason = public_pb.STOP_REASON_STOP
    without_topk.tokens = np.array([23], dtype=np.int32).tobytes()

    result = deserialize_sample_response(msg.SerializeToString())

    seq = result.sequences[0]
    assert seq.topk_logprobs_np is not None
    np.testing.assert_array_equal(seq.topk_logprobs_np.token_ids, token_ids)
    np.testing.assert_array_equal(seq.topk_logprobs_np.logprobs, logprobs)
    assert seq.topk_logprobs == [[(31, -1.5), (41, -2.5)], [(32, -1.25), (42, -2.25)]]
    assert result.sequences[1].topk_logprobs is None


# ---------------------------------------------------------------------------
# Hypothesis strategies for per-datum BatchedTensor reads
# ---------------------------------------------------------------------------


_FINITE_FLOAT32 = st.floats(allow_nan=False, allow_infinity=False, allow_subnormal=False, width=32)


@st.composite
def _datum_field(
    draw: DrawFn,
) -> tuple[int, list[int], list[np.ndarray], str]:
    """Yield (dtype_enum, trailing_shape, per_datum_arrays, public_dtype_str).

    public_dtype_str is the TensorDtype label the SDK assigns after collapsing
    int32→int64 and bfloat16→float32 on the public wire.
    """
    dtype_choice = draw(st.sampled_from(["float32", "int64", "int32", "bfloat16"]))
    np_dtype: np.dtype
    dtype_enum: int
    public_dtype: str
    if dtype_choice == "float32":
        np_dtype = np.dtype(np.float32)
        dtype_enum = public_pb.DTYPE_FLOAT32
        public_dtype = "float32"
    elif dtype_choice == "int64":
        np_dtype = np.dtype(np.int64)
        dtype_enum = public_pb.DTYPE_INT64
        public_dtype = "int64"
    elif dtype_choice == "int32":
        np_dtype = np.dtype(np.int32)
        dtype_enum = public_pb.DTYPE_INT32
        public_dtype = "int64"  # int32 collapses to int64 on the public wire
    else:  # bfloat16: stored as uint16 bytes
        np_dtype = np.dtype(np.uint16)
        dtype_enum = public_pb.DTYPE_BFLOAT16
        public_dtype = "float32"  # bfloat16 widens to float32 on the public wire

    trailing_len = draw(st.integers(min_value=0, max_value=1))
    trailing = draw(
        st.lists(
            st.integers(min_value=1, max_value=3),
            min_size=trailing_len,
            max_size=trailing_len,
        )
    )
    n_datums = draw(st.integers(min_value=1, max_value=4))
    leading_dims = draw(
        st.lists(
            st.integers(min_value=0, max_value=5),
            min_size=n_datums,
            max_size=n_datums,
        )
    )
    arrays: list[np.ndarray] = []
    for leading in leading_dims:
        n = leading
        for d in trailing:
            n *= d
        if dtype_choice in ("float32",):
            data = draw(st.lists(_FINITE_FLOAT32, min_size=n, max_size=n))
        elif dtype_choice in ("int64", "int32"):
            data = draw(
                st.lists(
                    st.integers(min_value=-(2**31), max_value=2**31 - 1),
                    min_size=n,
                    max_size=n,
                )
            )
        else:  # bfloat16: random uint16 bytes
            data = draw(
                st.lists(
                    st.integers(min_value=0, max_value=2**16 - 1),
                    min_size=n,
                    max_size=n,
                )
            )
        arrays.append(np.array(data, dtype=np_dtype).reshape((leading, *trailing)))
    return dtype_enum, trailing, arrays, public_dtype


@given(_datum_field())
def test_deserialize_recovers_per_datum_shape_and_dtype(
    field: tuple[int, list[int], list[np.ndarray], str],
) -> None:
    """``deserialize_forward_backward_output`` reconstructs N TensorData per
    datum with matching dtype, shape, and values across the dtype × shape
    space."""
    dtype_enum, trailing, arrays, public_dtype = field
    msg = public_pb.ForwardBackwardOutput()
    msg.loss_fn_output_type = "TorchLossReturn"
    record = msg.loss_fn_outputs.add()
    record.type_tag = "TorchLossReturn"
    record.num_datums = len(arrays)
    bt = record.fields["logprobs"]
    bt.data = np.concatenate(arrays, axis=0).tobytes() if arrays else b""
    sizes = [a.size * a.itemsize for a in arrays]
    bt.offsets = np.cumsum([0] + sizes, dtype=np.int64).tobytes()
    bt.dtype = dtype_enum
    bt.trailing_shape.extend(trailing)

    result = deserialize_forward_backward_output(msg.SerializeToString())
    assert len(result.loss_fn_outputs) == len(arrays)
    for orig, datum in zip(arrays, result.loss_fn_outputs, strict=True):
        td = datum["logprobs"]
        assert td.dtype == public_dtype
        assert td.shape == list(orig.shape)
        # The ``_numpy`` array's dtype must match the public TensorDtype label
        # — int32 widens to int64, bfloat16 widens to float32 on read so the
        # in-memory state matches the wire-collapsed dtype.
        np_dtype = np.int64 if public_dtype == "int64" else np.float32
        assert td.to_numpy().dtype == np_dtype
        # Compare values; for bfloat16 the SDK widens uint16 bytes to float32
        # via the upper-16-bits trick — bit-exact for finite bf16 values.
        if dtype_enum == public_pb.DTYPE_BFLOAT16:
            expected = (orig.astype(np.uint32) << 16).view(np.float32).reshape(orig.shape)
            np.testing.assert_array_equal(td.to_numpy(), expected)
        else:
            np.testing.assert_array_equal(td.to_numpy(), orig)


# ---------------------------------------------------------------------------
# Hand-crafted edge cases
# ---------------------------------------------------------------------------


def test_deserialize_empty_loss_fn_outputs() -> None:
    proto_bytes = _build_fwdbwd_proto("", metrics={"loss:sum": 0.0})
    result = deserialize_forward_backward_output(proto_bytes)
    assert result.loss_fn_outputs == []
    # Fallback class name when no records are present (matches the JSON shape).
    assert result.loss_fn_output_type == "ArrayRecord"
    assert result.metrics == {"loss:sum": 0.0}


def test_deserialize_proto_response_dispatches_to_fwd_bwd() -> None:
    proto_bytes = _build_fwdbwd_proto("TorchLossReturn", metrics={"k": 1.0})
    result = deserialize_proto_response(proto_bytes, ForwardBackwardOutput)
    assert isinstance(result, ForwardBackwardOutput)
    assert result.metrics == {"k": 1.0}


def test_deserialize_ragged_chunks_recover_per_chunk_shapes() -> None:
    # Ragged (variable-K) outputs arrive as multiple internally-rectangular
    # chunks; each datum must be reshaped with its own chunk's trailing_shape,
    # not the first chunk's.
    chunks = [
        [
            np.arange(8, dtype=np.float32).reshape(4, 2),
            np.arange(6, dtype=np.float32).reshape(3, 2),
        ],
        [np.arange(12, dtype=np.float32).reshape(2, 6)],
        [np.arange(10, dtype=np.float32).reshape(5, 2)],
    ]
    msg = public_pb.ForwardBackwardOutput()
    msg.loss_fn_output_type = "TorchLossReturn"
    for arrays in chunks:
        record = msg.loss_fn_outputs.add()
        record.type_tag = "TorchLossReturn"
        record.num_datums = len(arrays)
        bt = record.fields["logprobs"]
        bt.data = np.concatenate(arrays, axis=0).tobytes()
        sizes = [a.size * a.itemsize for a in arrays]
        bt.offsets = np.cumsum([0] + sizes, dtype=np.int64).tobytes()
        bt.dtype = public_pb.DTYPE_FLOAT32
        bt.trailing_shape.extend(arrays[0].shape[1:])

    result = deserialize_forward_backward_output(msg.SerializeToString())
    flat = [a for arrays in chunks for a in arrays]
    assert len(result.loss_fn_outputs) == len(flat)
    for orig, datum in zip(flat, result.loss_fn_outputs, strict=True):
        td = datum["logprobs"]
        assert td.shape == list(orig.shape)
        np.testing.assert_array_equal(td.to_numpy(), orig)


def test_deserialize_chunks_with_differing_dtypes() -> None:
    # Chunks may differ in dtype as well as shape; each datum must carry its
    # own chunk's dtype label, not the first chunk's.
    chunk_specs = [
        (np.arange(4, dtype=np.float32).reshape(2, 2), public_pb.DTYPE_FLOAT32, "float32"),
        (np.arange(6, dtype=np.int64).reshape(3, 2), public_pb.DTYPE_INT64, "int64"),
    ]
    msg = public_pb.ForwardBackwardOutput()
    msg.loss_fn_output_type = "TorchLossReturn"
    for arr, dtype_enum, _ in chunk_specs:
        record = msg.loss_fn_outputs.add()
        record.type_tag = "TorchLossReturn"
        record.num_datums = 1
        bt = record.fields["logprobs"]
        bt.data = arr.tobytes()
        bt.offsets = np.cumsum([0, arr.size * arr.itemsize], dtype=np.int64).tobytes()
        bt.dtype = dtype_enum
        bt.trailing_shape.extend(arr.shape[1:])

    result = deserialize_forward_backward_output(msg.SerializeToString())
    assert len(result.loss_fn_outputs) == 2
    for (arr, _, expected_dtype), datum in zip(chunk_specs, result.loss_fn_outputs, strict=True):
        td = datum["logprobs"]
        assert td.dtype == expected_dtype
        assert td.shape == list(arr.shape)
        np.testing.assert_array_equal(td.to_numpy(), arr)


def test_deserialize_num_datums_authoritative_when_all_fields_stripped() -> None:
    # Server-side drop_fwdbwd_logprobs can strip every field on a single-field
    # ArrayRecord (e.g. TorchLossReturn); ArrayRecord.num_datums preserves the
    # datum count so the SDK still emits N empty dicts (matching the JSON path).
    msg = public_pb.ForwardBackwardOutput()
    msg.loss_fn_output_type = "TorchLossReturn"
    record = msg.loss_fn_outputs.add()
    record.type_tag = "TorchLossReturn"
    record.num_datums = 3  # fields stripped upstream but count survives

    result = deserialize_forward_backward_output(msg.SerializeToString())
    assert len(result.loss_fn_outputs) == 3
    for datum in result.loss_fn_outputs:
        assert datum == {}


def test_sample_response_widens_bfloat16_prompt_logprobs() -> None:
    proto = public_pb.SampleResponse()
    # IEEE bfloat16 encodings for -0.5 and -1.25.
    wire = np.array([0xBF00, 0xBFA0], dtype=np.uint16).tobytes()
    target = proto.target_prompt_logprobs
    target.dtype = public_pb.DTYPE_BFLOAT16
    target.shape.extend([2])
    target.dense = wire
    alternatives = proto.prompt_alt_tokens
    alternatives.tokens.dtype = public_pb.DTYPE_INT64
    alternatives.tokens.shape.extend([2, 2])
    alternatives.tokens.dense = np.array([1, 2, 3, 4], dtype=np.int64).tobytes()
    alternatives.logprobs.dtype = public_pb.DTYPE_BFLOAT16
    alternatives.logprobs.shape.extend([2, 2])
    csr = alternatives.logprobs.sparse_csr
    csr.crow_indices = np.array([0, 1, 2], dtype=np.int64).tobytes()
    csr.col_indices = np.array([0, 1], dtype=np.int64).tobytes()
    csr.values = wire

    response = deserialize_sample_response(proto.SerializeToString())

    assert response.target_prompt_logprobs is not None
    assert response.prompt_alt_tokens is not None
    dense = response.target_prompt_logprobs
    sparse = response.prompt_alt_tokens.logprobs
    assert dense.dtype == sparse.dtype == "float32"
    np.testing.assert_array_equal(dense.to_numpy(), [-0.5, -1.25])
    assert sparse.sparse_crow_indices == [0, 1, 2]
    assert sparse.sparse_col_indices == [0, 1]
    assert sparse.data == [-0.5, -1.25]
