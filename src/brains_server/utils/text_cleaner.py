"""Remove unicode characters from text strings."""


def replace_unicode_characters(text: str) -> str:
    """Cleans the input text by removing a subset of unicode characters which can be represented in ASCII.

    Args:
        text: The input text string.

    Returns:
        The cleaned text string.
    """
    return text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
