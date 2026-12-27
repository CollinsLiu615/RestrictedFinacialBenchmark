"""Model adapters and budget accounting for RFB."""

from .anthropic import AnthropicModel
from .base import (
    BudgetExceeded,
    BudgetTracker,
    Message,
    Model,
    ModelConfigurationError,
    ModelError,
    ModelReply,
    ModelRequestError,
    Usage,
    cost_from_pricing,
    estimate_tokens,
    usage_from_response,
)
from .fake import FakeModel
from .client import LLMClient, client_from_config
from .keyfile import (
    describe_key_file,
    key_env_names,
    load_key_file_to_env,
    map_key_file,
    parse_key_file,
)
from .openai_compatible import OpenAICompatibleModel
from .registry import (
    available_models,
    build_budget,
    build_model,
    load_model_config,
    make_model,
    redact_config,
)

__all__ = [
    "AnthropicModel",
    "BudgetExceeded",
    "BudgetTracker",
    "FakeModel",
    "LLMClient",
    "Message",
    "Model",
    "ModelConfigurationError",
    "ModelError",
    "ModelReply",
    "ModelRequestError",
    "OpenAICompatibleModel",
    "Usage",
    "available_models",
    "build_budget",
    "build_model",
    "client_from_config",
    "cost_from_pricing",
    "describe_key_file",
    "estimate_tokens",
    "key_env_names",
    "load_key_file_to_env",
    "load_model_config",
    "make_model",
    "map_key_file",
    "parse_key_file",
    "redact_config",
    "usage_from_response",
]
