# Guidance for AI agents

## After making a change

After you make a change run `./scripts/fix FILE_1 FILES_2 ...` to run linters, formatters, and automatic fixes.

## Naming variables, methods, and classes

Avoid abbreviations and prefer descriptive names.

## Writing documentation

- Be short and concise when writing documentation.
- Document classes in noun phrases, e.g. "Square root calculator."
- Document methods in imperative voice, e.g. "Compute the square root of a value."

## Simple code

Small functions that are only used once should be inlined into their call site.

## Python

- Do not use conditional imports. Never wrap imports in a try/except block.
- Use type hints. Make sure to use modern type hints like `list[int]` instead of `List[int]` and `int | float` instead of `Union[int, float]`.
- Use modern Python features like `:=` assignment operations and `match` statements.
- Use the `Final` type for constants.
- Keep comments short.
- Use pytest when writing unit tests.
- Use Google-style docstrings with Markdown content for public classes and methods, for example:

```python
def compute_ssim(image: Image) -> None:
    """Compute the Structural Similarity Index Measure (SSIM) of `image`.

    Args:
        image: The image to compute the SSIM of.

    Returns:
        The Structural Similarity Index Measure of `image`.
    """
```

- Use Sphinx-style doc comments when documenting variables, for example:

```python
#: Description of member_variable goes here.
member_variable: int
```

### Unit Testing Python

- Use `@pytest.mark.parametrize` for multiple unit-test cases that share the same structure.

**Example**:

```python
import pytest

@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.10, "critical"),
        (0.25, "low"),
        (0.75, "high"),
    ],
)
def test_my_function(value: float, expected: str) -> None:
    assert my_function(value) == expected
```
