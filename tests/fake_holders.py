"""Shared helpers for offline client tests."""

from __future__ import annotations

from tinker import types


def training_info(model_id: types.ModelID) -> types.GetInfoResponse:
    """Return minimal model info for constructing a TrainingClient offline."""
    return types.GetInfoResponse(model_id=model_id, model_data=types.ModelData())
