"""Pydantic models for the session host HTTP API."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Allowed transport protocols for `POST /create`.
SessionProtocol = Literal["srt", "webrtc"]


class SessionHostCreateRequest(BaseModel):
    """Request body for `POST /create`."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1)
    version: str | None = Field(
        default=None,
        description=(
            "Git branch, tag, or revision to run in a dedicated worktree; "
            "omit to use the service checkout's current branch after `git pull --ff-only`."
        ),
    )
    protocol: SessionProtocol = Field(
        default="srt",
        description="Transport protocol used for the session.",
    )
    sdp: str | None = Field(
        default=None,
        description="SDP offer string (only required when `protocol == 'webrtc'`).",
    )
    create_session_request: dict[str, Any]

    @model_validator(mode="after")
    def _validate_sdp_for_protocol(self) -> SessionHostCreateRequest:
        if self.protocol == "webrtc" and not self.sdp:
            raise ValueError("'sdp' is required when protocol == 'webrtc'")
        if self.protocol == "srt" and self.sdp is not None:
            raise ValueError("'sdp' must not be set when protocol == 'srt'")
        return self


class SessionHostCreateResponse(BaseModel):
    """Successful response for `POST /create`."""

    model_config = ConfigDict(extra="forbid")

    create_session_response: dict[str, Any]
    sdp: str | None = Field(
        default=None,
        description="SDP answer string (set only for `protocol == 'webrtc'` responses).",
    )


class RunningSession(BaseModel):
    """One entry returned by `GET /list`."""

    model_config = ConfigDict(extra="forbid")

    session_id: str


class ListSessionsResponse(BaseModel):
    """Response for `GET /list`."""

    model_config = ConfigDict(extra="forbid")

    sessions: list[RunningSession] = Field(default_factory=list)
