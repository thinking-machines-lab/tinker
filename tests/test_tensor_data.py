from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from tinker.types._pydantic_types.tensor_data import TensorData as PydanticTensorData
from tinker.types.tensor_data import TensorData


def test_init_copies_non_writable_numpy() -> None:
    # np.frombuffer over an immutable bytes buffer returns a read-only array.
    # Without an explicit copy, this flag propagates through TensorData and
    # triggers a UserWarning from torch.from_numpy in to_torch().
    arr = np.frombuffer(np.arange(8, dtype=np.float32).tobytes(), dtype=np.float32)
    assert not arr.flags.writeable

    td = TensorData(data=arr, dtype="float32", shape=[8])
    assert td._numpy.flags.writeable

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        t = td.to_torch()
    assert torch.equal(t, torch.arange(8, dtype=torch.float32))


def test_init_preserves_writable_numpy_without_copy() -> None:
    arr = np.arange(8, dtype=np.float32)
    td = TensorData(data=arr, dtype="float32", shape=[8])
    # Writable arrays of matching dtype should be stored by reference.
    assert td._numpy is arr


def test_from_torch_sparse_with_pad_value_keeps_token_id_zero() -> None:
    # Pad with -1 so a top-k row containing token id 0 is preserved exactly.
    dense = torch.full((5, 3), -1, dtype=torch.int64)
    dense[4] = torch.tensor([0, 7, 9])
    td = TensorData.from_torch_sparse(dense, pad_value=-1)
    assert td.sparse_crow_indices == [0, 0, 0, 0, 0, 3]
    assert td.sparse_col_indices == [0, 1, 2]
    # Listed values are the true values, not offsets from the pad.
    assert td.data == [0, 7, 9]
    # The pad is not part of the TensorData: densifying needs it again.
    assert torch.equal(td.to_torch(pad_value=-1), dense)
    assert np.array_equal(td.to_numpy(pad_value=-1), dense.numpy())
    assert td.to_torch()[0].tolist() == [0, 0, 0]


def test_from_torch_sparse_with_pad_value_float32() -> None:
    dense = torch.full((4, 4), 2.0, dtype=torch.float32)
    dense[0, 0] = 0.0
    dense[3, 2] = -1.5
    td = TensorData.from_torch_sparse(dense, pad_value=2)
    assert td.data == [0.0, -1.5]
    torch.testing.assert_close(td.to_torch(pad_value=2), dense)


def test_from_torch_sparse_falls_back_to_dense_when_mostly_non_pad() -> None:
    # All zeros, but nothing equals the pad: sparsity must be judged against
    # pad_value, not against 0, or this would encode as an empty CSR.
    dense = torch.zeros(3, 4, dtype=torch.int64)
    td = TensorData.from_torch_sparse(dense, pad_value=-1)
    assert td.sparse_crow_indices is None
    assert torch.equal(td.to_torch(), dense)


def test_hand_built_sparse_tensor_data_densifies_with_the_given_pad() -> None:
    td = TensorData(
        data=[4, 6],
        dtype="int64",
        shape=[2, 2],
        sparse_crow_indices=[0, 1, 2],
        sparse_col_indices=[1, 0],
    )
    assert td.to_torch(pad_value=np.int64(9)).tolist() == [[9, 4], [6, 9]]
    assert td.tolist(pad_value=-1) == [[-1, 4], [6, -1]]
    assert td.tolist() == [[0, 4], [6, 0]]


def test_pydantic_tensor_data_suppresses_sparse_csr_beta_warning() -> None:
    dense = torch.zeros((3, 4), dtype=torch.int64)
    td = PydanticTensorData.from_torch_sparse(dense)
    assert torch.equal(td.to_torch(), dense)


@pytest.mark.parametrize("tensor_data_type", [TensorData, PydanticTensorData])
@pytest.mark.parametrize("pad_value", [0, -1])
def test_sparse_tensor_data_rejects_invalid_crow_indices(
    tensor_data_type: type[TensorData] | type[PydanticTensorData], pad_value: int
) -> None:
    td = tensor_data_type(
        data=[1],
        dtype="int64",
        shape=[2, 3],
        sparse_crow_indices=[0, 2, 2],
        sparse_col_indices=[0],
    )
    with pytest.raises(RuntimeError, match=r"crow_indices.*nnz"):
        td.to_torch(pad_value=pad_value)


@pytest.mark.parametrize("pad_value", [0.5, True, "0", np.float32(1)])
def test_pad_value_must_be_an_integer(pad_value: object) -> None:
    dense = torch.zeros(4, 4, dtype=torch.int64)
    with pytest.raises(TypeError, match="integer"):
        TensorData.from_torch_sparse(dense, pad_value=pad_value)  # type: ignore[arg-type]
    td = TensorData(
        data=[1], dtype="int64", shape=[1, 4], sparse_crow_indices=[0, 1], sparse_col_indices=[0]
    )
    with pytest.raises(TypeError, match="integer"):
        td.to_torch(pad_value=pad_value)  # type: ignore[arg-type]


def test_datum_accepts_sparse_bfloat16_weights() -> None:
    from tinker import types

    weights = torch.zeros((4, 8), dtype=torch.bfloat16)
    weights[1, 3] = -0.5
    weights[3, 2] = 1.25
    datum = types.Datum(
        model_input=types.ModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={"weights": weights},
    )
    encoded = datum.loss_fn_inputs["weights"]
    assert encoded.dtype == "float32"
    assert encoded.sparse_crow_indices == [0, 0, 1, 1, 2]
    assert encoded.sparse_col_indices == [3, 2]
    torch.testing.assert_close(encoded.to_torch(), weights.float())


@pytest.mark.parametrize("tensor_data_type", [TensorData, PydanticTensorData])
def test_sparse_bfloat16_values_are_widened_before_nonzero_pad_shift(tensor_data_type) -> None:
    dense = torch.full((4, 8), 128, dtype=torch.bfloat16)
    dense[1, 3] = 0.125
    encoded = tensor_data_type.from_torch_sparse(dense, pad_value=128)
    assert encoded.sparse_crow_indices == [0, 0, 1, 1, 1]
    assert encoded.data == [0.125]
    torch.testing.assert_close(encoded.to_torch(pad_value=128), dense.float())
