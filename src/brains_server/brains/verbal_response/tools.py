import enum
from typing import Final

import openai
import pydantic


class MotionControlTool(pydantic.BaseModel):
    """Request a motion control action with supporting reasoning."""

    #: The action to perform in natural language.
    instruction: str
    #: The reasoning and conversational history for the action.
    reasoning: str


class SwitchPersonalityTool(pydantic.BaseModel):
    """Switch to a different character."""

    #: The ID of the character to switch to.
    id: str


class GetCameraImageSummary(pydantic.BaseModel):
    """Get a description of what your camera currently sees."""


class FaceRole(enum.StrEnum):
    """Role assigned to a registered face."""

    ADMIN = "Admin"
    TEAM_MEMBER = "Team member"
    VIP = "VIP"


class RegisterFaceTool(pydantic.BaseModel):
    """Register a new person's face for future recognition."""

    #: The person's full name.
    name: str
    #: The person's role.
    role: FaceRole
    #: A description of the person — who they are, what they do, how you should treat them.
    description: str


class WebSearchTool(pydantic.BaseModel):
    """Search the web for current information."""

    #: The search query. Use a focused, specific phrase.
    query: str


SWITCH_PERSONALITY_TOOL_NAME: Final = "switch_character"
SWITCH_PERSONALITY_TOOL_SCHEMA: Final = openai.pydantic_function_tool(
    SwitchPersonalityTool, name=SWITCH_PERSONALITY_TOOL_NAME
)
GET_CAMERA_IMAGE_SUMMARY_TOOL_NAME: Final = "get_camera_image"
GET_CAMERA_IMAGE_SUMMARY_TOOL_SCHEMA: Final = openai.pydantic_function_tool(
    GetCameraImageSummary, name=GET_CAMERA_IMAGE_SUMMARY_TOOL_NAME
)

REGISTER_FACE_TOOL_NAME: Final = "register_face"
REGISTER_FACE_TOOL_SCHEMA: Final = openai.pydantic_function_tool(RegisterFaceTool, name=REGISTER_FACE_TOOL_NAME)
REGISTER_FACE_TOOL_INSTRUCTIONS: Final = (
    f"You can register new faces for recognition using the `{REGISTER_FACE_TOOL_NAME}` tool. "
    "Only use this tool when explicitly asked to register a face by someone with an 'admin' or 'dev' role "
    "who is currently nearby. If someone without the admin or dev role asks to register a face, "
    "politely explain that only admins and developers can register new faces. "
    "Before calling the tool, you MUST ask the user for all three required pieces of information: "
    "1) The person's full name, 2) Their role — must be exactly one of: 'Admin', 'Team member', or 'VIP', and "
    "3) A description of who they are. Do NOT auto-populate these fields — always ask."
)

WEB_SEARCH_TOOL_NAME: Final = "web_search"
WEB_SEARCH_TOOL_SCHEMA: Final = openai.pydantic_function_tool(WebSearchTool, name=WEB_SEARCH_TOOL_NAME)
WEB_SEARCH_TOOL_INSTRUCTIONS: Final = (
    f"You can search the web for current information using the `{WEB_SEARCH_TOOL_NAME}` tool. "
    "Use it when the user asks about recent events, real-time facts (news, weather, sports scores, prices), "
    "or specific information you don't have. Do NOT use it for general knowledge you already know, for "
    "opinions, or for things you can answer from the conversation context. Keep the query short and focused; "
    "the tool returns titles, URLs, and short highlights. Summarize the findings conversationally — never "
    "read URLs aloud. Try passing several possible spellings, since what you get is a transcription."
    "Also pass in relevant context to the query, such as locations or themes you might be aware of,"
    "e.g.: we are at the CHAMPS conference in Las Vegas, the companies here are smoke shops, vape shops and adult stores."
)

#: Instructions for how to use the motor cortex.
MOTION_CONTROL_INSTRUCTIONS: Final = """
In your response always emit a Markdown-style section at the bottom of your response called '# Actions' \
containing a natural language description of the full sequence of actions to perform. If you don't want to perform any actions (for example if you're staying still and just talking), \
you can leave the Actions section empty.

Write the actions as a single flowing instruction that describes all the movements in order and a separate paragraph to provide context.

Here is an example of a well written actions section:
```
# Actions
Walk forward a meter, then turn right.

The user asked me to come a little closer and turn to my right.
```

Here's a description of your capabilities:
"""
