import json

import pydantic
import pytest

from brains_server.utils.json_utilities import parse_flexible_json, parse_flexible_json_with_schema


class ExampleSchema(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    a: int
    b: str


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"a": 1, "b": "x"}', {"a": 1, "b": "x"}),
        ('```json\n{"a": 1, "b": "x"}\n```', {"a": 1, "b": "x"}),
        ('```\n{"a": 1, "b": "x"}\n```', {"a": 1, "b": "x"}),
        ('```\n{"a": 1, "b": "x"}```', {"a": 1, "b": "x"}),
    ],
)
def test_parse_flexible_json(raw: str, expected: dict[str, object]) -> None:
    assert parse_flexible_json(raw) == expected


def test_parse_flexible_json_raises_on_invalid_json() -> None:
    with pytest.raises(json.JSONDecodeError):
        parse_flexible_json("not json")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"a": 1, "b": "x"}', {"a": 1, "b": "x"}),
        ('```json\n{"a": 1, "b": "x"}\n```', {"a": 1, "b": "x"}),
        ('```\n{"a": 1, "b": "x"}\n```', {"a": 1, "b": "x"}),
        ('```\n{"a": 1, "b": "x"}```', {"a": 1, "b": "x"}),
    ],
)
def test_parse_flexible_json_with_schema(raw: str, expected: dict[str, object]) -> None:
    assert parse_flexible_json_with_schema(ExampleSchema, raw) == ExampleSchema(a=1, b="x")


def test_parse_flexible_json_with_schema_raises_on_invalid_json() -> None:
    with pytest.raises(json.JSONDecodeError):
        parse_flexible_json_with_schema(ExampleSchema, "not json")
    with pytest.raises(pydantic.ValidationError):
        parse_flexible_json_with_schema(ExampleSchema, '{"a": 1, "b": "x", "c": "y"}')
