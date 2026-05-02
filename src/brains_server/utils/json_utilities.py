import json
import re
from typing import cast

from pydantic import BaseModel

type JsonValue = dict[str, JsonValue] | list[JsonValue] | str | int | float | bool | None

_MARKDOWN_JSON_BLOCK_PATTERN = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.IGNORECASE | re.DOTALL)


def parse_flexible_json(raw: str) -> JsonValue:
    """Parse JSON from a raw string or fenced markdown JSON block.

    Args:
        raw: Raw JSON text, optionally wrapped in a markdown fenced block.

    Returns:
        Parsed JSON object.

    Raises:
        JSONDecodeError: If parsing fails.
    """
    cleaned = raw.strip()
    if markdown_match := _MARKDOWN_JSON_BLOCK_PATTERN.match(cleaned):
        cleaned = markdown_match.group(1).strip()
    return cast(JsonValue, json.loads(cleaned))


def parse_flexible_json_with_schema[T: BaseModel](schema: type[T], raw: str) -> T:
    """Parse JSON from a raw string or fenced markdown JSON block into a Pydantic model.

    Args:
        schema: The Pydantic model to parse the JSON into.
        raw: Raw JSON text, optionally wrapped in a markdown fenced block.

    Returns:
        Parsed Pydantic model.

    Raises:
        JSONDecodeError: If parsing fails.
        ValidationError: If the JSON does not match the schema.
    """
    return schema.model_validate(parse_flexible_json(raw))
