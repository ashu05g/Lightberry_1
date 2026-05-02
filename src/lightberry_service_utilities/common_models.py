"""Common Pydantic models for the Lightberry services."""

from pydantic import BaseModel, ConfigDict, Field


class ErrorResponse(BaseModel):
    """JSON error body for HTTP services."""

    model_config = ConfigDict(extra="forbid")

    #: The error message.
    error: str


class HealthResponse(BaseModel):
    """HTTP health payload."""

    model_config = ConfigDict(extra="forbid")

    #: The health status of the service.
    status: str = Field(default="ok")
