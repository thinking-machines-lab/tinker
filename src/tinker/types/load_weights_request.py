from typing import Any, Optional

from typing_extensions import Literal

from .._compat import PYDANTIC_V2, ConfigDict
from .._models import StrictBase
from .optimizer import OptimizerConfig

__all__ = ["LoadWeightsRequest"]


class LoadWeightsRequest(StrictBase):
    session_id: str
    """The load is the model's first request and creates it. Mirrors
    CreateModelRequest minus lora_config, which the server derives from the
    checkpoint."""

    model_seq_id: int

    base_model: Optional[str] = None
    """Optional base model override; must be compatible with the checkpoint's
    base model (e.g. a different context length)."""

    user_metadata: Optional[dict[str, Any]] = None
    """Optional metadata about this model/training run, set by the end-user."""

    path: str
    """A tinker URI for model weights at a specific step"""

    optimizer: bool
    """Whether to load optimizer state along with model weights"""

    optimizer_config: Optional[OptimizerConfig] = None
    """Optimizer for a new weights-only model. Defaults to Adam; cannot override
    restored optimizer state or an existing model."""

    weights_access_token: Optional[str] = None
    """Optional access token for loading checkpoints under a different account."""

    type: Literal["load_weights"] = "load_weights"

    if PYDANTIC_V2:
        # allow fields with a `model_` prefix
        model_config = ConfigDict(protected_namespaces=tuple())
