"""Tests for verbal response tool schemas."""

import json

import openai
import pytest

from brains_server.brains.verbal_response.tools import (
    FaceRole,
    RegisterFaceTool,
)


class TestFaceRole:
    """Tests for the FaceRole enum and RegisterFaceTool integration."""

    def test_all_roles_are_valid_strings(self) -> None:
        assert FaceRole.ADMIN.value == "Admin"
        assert FaceRole.TEAM_MEMBER.value == "Team member"
        assert FaceRole.VIP.value == "VIP"

    @pytest.mark.parametrize("role", list(FaceRole))
    def test_register_face_tool_parses_role_from_json(self, role: FaceRole) -> None:
        """Simulate LLM tool call JSON and verify it parses correctly."""
        tool_call_json = json.dumps({"name": "Jane Doe", "role": role.value, "description": "Test person"})
        tool = RegisterFaceTool.model_validate_json(tool_call_json)
        assert tool.role == role
        assert tool.name == "Jane Doe"

    def test_register_face_tool_rejects_invalid_role(self) -> None:
        tool_call_json = json.dumps({"name": "Jane Doe", "role": "SuperAdmin", "description": "Test person"})
        with pytest.raises(ValueError, match="Input should be"):
            RegisterFaceTool.model_validate_json(tool_call_json)

    def test_tool_schema_includes_role_enum_values(self) -> None:
        """Verify the generated tool schema lists the enum values for the LLM."""
        schema: dict = openai.pydantic_function_tool(RegisterFaceTool, name="register_face")  # type: ignore[assignment]
        face_role_def = schema["function"]["parameters"]["$defs"]["FaceRole"]
        assert set(face_role_def["enum"]) == {"Admin", "Team member", "VIP"}
