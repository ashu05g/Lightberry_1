import copy
import os
from typing import Literal, cast

import openai
from openai import AsyncOpenAI
from opentelemetry import metrics
from pydantic import BaseModel, Field

from brains_server.external_services.open_telemetry import TokenCounter, genai_attributes
from brains_server.platforms.gcp import GcpSecretAccessor
from brains_server.utils.json_utilities import JsonValue


class OpenAiConfig(BaseModel):
    """Configuration for OpenAI-compatible backends."""

    #: API key for OpenAI service
    api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    #: Base URL for OpenAI-compatible service
    base_url: str = Field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    #: The provider to use for metrics reporting.
    #: See <https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/>
    provider_name_for_metrics: str = "unknown"
    #: Discriminant type
    backend_type: Literal["openai-compatible"] = "openai-compatible"

    @classmethod
    async def openai(cls, api_key: str | None = None) -> OpenAiConfig:
        """Create a configuration to connect to an OpenAI."""
        return cls(
            api_key=api_key or await GcpSecretAccessor.get_secret("openai-api-key", "OPENAI_API_KEY"),
            provider_name_for_metrics="openai",
        )

    @classmethod
    async def groq(cls, api_key: str | None = None) -> OpenAiConfig:
        """Create a configuration to connect to Groq."""
        return cls(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key or await GcpSecretAccessor.get_secret("groq-api-key", "GROQ_API_KEY"),
            provider_name_for_metrics="groq",
        )

    @classmethod
    async def cerebras(cls, api_key: str | None = None) -> OpenAiConfig:
        """Create a configuration to connect to Cerebras."""
        return cls(
            base_url="https://api.cerebras.ai/v1",
            api_key=api_key or await GcpSecretAccessor.get_secret("cerebras-api-key", "CEREBRAS_API_KEY"),
            provider_name_for_metrics="cerebras",
        )

    @classmethod
    def custom(cls, base_url: str, api_key: str = "", provider_name_for_metrics: str = "unknown") -> OpenAiConfig:
        """Create a configuration to connect to a custom inference backend like `llama.cpp`."""
        return cls(base_url=base_url, api_key=api_key, provider_name_for_metrics=provider_name_for_metrics)

    def make_client(self) -> AsyncOpenAI:
        """Create an OpenAI client based on this configuration."""
        return AsyncOpenAI(api_key=self.api_key, base_url=self.base_url, max_retries=0)

    def make_open_telemetry_attributes(self, model: str) -> dict[str, str]:
        """Create OpenTelemetry attributes for metrics and trace reporting for a hosted model.

        Args:
            model: The model name being used.
        """
        return genai_attributes(self.provider_name_for_metrics, model)

    def make_token_counter(self, meter: metrics.Meter, model: str, task_name: str | None = None) -> TokenCounter:
        """Create a token counter for usage reporting metrics.

        Args:
            meter: The OpenTelemetry meter to use.
            model: The model name being used.
            task_name: The name of the task to include in the metrics attributes, or `None` to omit it.
        """
        attributes = self.make_open_telemetry_attributes(model)
        if task_name is not None:
            attributes["lightberry.task_name"] = task_name
        return TokenCounter(meter, attributes)


def _resolve_refs(obj: JsonValue, defs: dict[str, JsonValue]) -> JsonValue:
    """Recursively resolve `$ref` pointers and strip OpenAI-only fields."""
    if isinstance(obj, dict):
        if isinstance(ref_value := obj.get("$ref"), str):
            ref_name = ref_value.rsplit("/", 1)[-1]
            return _resolve_refs(defs[ref_name], defs)
        return {
            k: _resolve_refs(v, defs)
            for k, v in obj.items()
            if k not in ("strict", "additionalProperties", "title", "$defs")
        }
    if isinstance(obj, list):
        return [_resolve_refs(item, defs) for item in obj]
    return obj


def groq_function_tool(model: type[BaseModel], *, name: str) -> dict[str, object]:
    """Build a function-tool schema compatible with Groq's chat-template tokenizer.

    `openai.pydantic_function_tool` emits `strict`, `$defs`/`$ref`, `additionalProperties`, and `title` — all of
    which Groq's "harmony" tokenizer rejects. This wrapper generates the schema via the OpenAI SDK and then strips
    those fields, inlining any `$ref` definitions.
    """
    schema = cast(dict[str, JsonValue], copy.deepcopy(openai.pydantic_function_tool(model, name=name)))
    func = cast(dict[str, JsonValue], schema["function"])
    params = cast(dict[str, JsonValue], func.get("parameters", {}))
    defs = cast(dict[str, JsonValue], params.pop("$defs", {}))
    func["parameters"] = _resolve_refs(params, defs)
    func.pop("strict", None)
    resolved_parameters = cast(dict[str, JsonValue], func["parameters"])
    # Groq rejects empty required arrays (e.g. models with no properties).
    if resolved_parameters.get("required") == []:
        del resolved_parameters["required"]
    return cast(dict[str, object], schema)
