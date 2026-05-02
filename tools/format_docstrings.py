import argparse
import re
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from ast_grep_py import Config, SgRoot

ATTRIBUTE_SECTION_PATTERN: Final[re.Pattern[str]] = re.compile(r"(?m)^[ \t]*Attributes:[ \t]*$")
DOCSTRING_EXAMPLE_SECTION_PATTERN: Final[re.Pattern[str]] = re.compile(r"^([ \t]*)Example:([ \t]*)$")
DOCSTRING_METHOD_ROLE_PATTERN: Final[re.Pattern[str]] = re.compile(r":meth:`([^`]+)`")
DOCSTRING_RST_INLINE_LITERAL_PATTERN: Final[re.Pattern[str]] = re.compile(r"(?<!`)``([^`\n]+?)``(?!`)")
MULTIPLE_SPACES_AFTER_PERIOD_PATTERN: Final[re.Pattern[str]] = re.compile(r"(?<![.])([.])(?![.])[ \t]{2,}(?=\S)")
FENCED_CODE_BLOCK_PREFIXES: Final[tuple[str, ...]] = ("```", "~~~")
EXCLUDED_DIRECTORY_NAMES: Final[frozenset[str]] = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
    }
)
PYTHON_DOCSTRING_CONFIG: Final[Config] = {
    "rule": {
        "all": [
            {"kind": "expression_statement"},
            {"nthChild": 1},
            {"has": {"kind": "string", "stopBy": "end"}},
            {
                "any": [
                    {"inside": {"kind": "module", "stopBy": "neighbor"}},
                    {
                        "inside": {
                            "kind": "block",
                            "stopBy": "neighbor",
                            "inside": {
                                "any": [
                                    {"kind": "function_definition"},
                                    {"kind": "class_definition"},
                                ],
                                "stopBy": "neighbor",
                            },
                        }
                    },
                ]
            },
        ]
    }
}


@dataclass(frozen=True)
class DocstringFormattingError:
    """Docstring formatting error."""

    path: Path
    line_number: int
    message: str


@dataclass(frozen=True)
class FormattedFile:
    """Formatted file."""

    path: Path
    source: str


def parse_arguments(arguments: Sequence[str]) -> argparse.Namespace:
    """Parse command-line arguments."""
    argument_parser = argparse.ArgumentParser(description="Normalize Python docstring markup.")
    argument_parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[Path()],
        help="Python files or directories to format.",
    )
    argument_parser.add_argument(
        "--check",
        action="store_true",
        help="Report files that would change without writing them.",
    )
    return argument_parser.parse_args(arguments)


def iter_python_files(paths: Iterable[Path]) -> Iterator[Path]:
    """Yield Python files from paths."""
    for path in paths:
        if path.is_file():
            if path.suffix == ".py":
                yield path
            continue

        if path.is_dir():
            for python_file in path.rglob("*.py"):
                if not EXCLUDED_DIRECTORY_NAMES.intersection(python_file.parts):
                    yield python_file
            continue

        raise FileNotFoundError(f"Path does not exist: {path}")


def split_line_ending(line: str) -> tuple[str, str]:
    """Split a line from its ending."""
    if line.endswith("\n"):
        return line[:-1], "\n"
    return line, ""


def is_fenced_code_block_boundary(line: str) -> bool:
    """Return whether a line opens or closes a fenced code block."""
    return line.lstrip().startswith(FENCED_CODE_BLOCK_PREFIXES)


def is_doctest_prompt_line(line: str) -> bool:
    """Return whether a line starts with a doctest prompt."""
    stripped_line = line.lstrip()
    if stripped_line.startswith("#:"):
        stripped_line = stripped_line.removeprefix("#:").lstrip()
    return stripped_line.startswith((">>>", "..."))


def normalize_inline_rst_markup(text: str) -> str:
    """Normalize RST inline markup."""
    normalized_text = DOCSTRING_METHOD_ROLE_PATTERN.sub(r"`\1`", text)
    return DOCSTRING_RST_INLINE_LITERAL_PATTERN.sub(r"`\1`", normalized_text)


def normalize_sentence_spacing(text: str) -> str:
    """Normalize spacing after sentence periods."""
    return MULTIPLE_SPACES_AFTER_PERIOD_PATTERN.sub(r"\1 ", text)


def format_docstring_text(text: str) -> str:
    """Normalize Python docstring text."""
    formatted_lines: list[str] = []
    inside_fenced_code_block = False

    for line in text.splitlines(keepends=True):
        line_body, line_ending = split_line_ending(line)
        if not line_body.strip():
            formatted_lines.append(line_ending)
            continue

        if is_fenced_code_block_boundary(line_body):
            formatted_lines.append(line)
            inside_fenced_code_block = not inside_fenced_code_block
            continue

        if inside_fenced_code_block:
            formatted_lines.append(line)
            continue

        formatted_line_body = normalize_inline_rst_markup(line_body)
        if not is_doctest_prompt_line(line_body):
            formatted_line_body = normalize_sentence_spacing(formatted_line_body)
        formatted_line_body = DOCSTRING_EXAMPLE_SECTION_PATTERN.sub(r"\1Examples:\2", formatted_line_body)
        formatted_lines.append(f"{formatted_line_body}{line_ending}")

    return "".join(formatted_lines)


def format_sphinx_doc_comments(source: str) -> str:
    """Normalize Sphinx-style doc comments."""
    formatted_lines: list[str] = []
    for line in source.splitlines(keepends=True):
        line_body, line_ending = split_line_ending(line)
        if line_body.lstrip().startswith("#:"):
            line_body = normalize_inline_rst_markup(line_body)
            if not is_doctest_prompt_line(line_body):
                line_body = normalize_sentence_spacing(line_body)
        formatted_lines.append(f"{line_body}{line_ending}")
    return "".join(formatted_lines)


def format_source(source: str) -> tuple[str, list[int]]:
    """Normalize Python documentation strings and comments."""
    root_node = SgRoot(source, "python").root()
    edits = []
    attribute_section_line_numbers: list[int] = []

    for docstring_node in root_node.find_all(PYTHON_DOCSTRING_CONFIG):
        old_docstring = docstring_node.text()
        line_number = docstring_node.range().start.line + 1
        attribute_section_line_numbers.extend(
            line_number + old_docstring.count("\n", 0, match.start())
            for match in ATTRIBUTE_SECTION_PATTERN.finditer(old_docstring)
        )

        new_docstring = format_docstring_text(old_docstring)
        if new_docstring != old_docstring:
            edits.append(docstring_node.replace(new_docstring))

    formatted_source = root_node.commit_edits(edits) if edits else source

    return format_sphinx_doc_comments(formatted_source), attribute_section_line_numbers


def format_file(path: Path) -> tuple[FormattedFile | None, list[DocstringFormattingError]]:
    """Format a Python file."""
    source = path.read_text()
    formatted_source, attribute_section_line_numbers = format_source(source)
    if errors := [
        DocstringFormattingError(
            path=path,
            line_number=line_number,
            message="Replace the `Attributes:` docstring section with Sphinx-style doc comments, e.g. `#: My variable`.",
        )
        for line_number in attribute_section_line_numbers
    ]:
        return None, errors

    if formatted_source == source:
        return None, []

    return FormattedFile(path=path, source=formatted_source), []


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the docstring formatter."""
    parsed_arguments = parse_arguments(sys.argv[1:] if arguments is None else arguments)
    formatted_files: list[FormattedFile] = []
    errors: list[DocstringFormattingError] = []

    for path in iter_python_files(parsed_arguments.paths):
        formatted_file, file_errors = format_file(path)
        if formatted_file is not None:
            formatted_files.append(formatted_file)
        errors.extend(file_errors)

    for error in errors:
        sys.stderr.write(f"{error.path}:{error.line_number}: {error.message}\n")

    if errors:
        return 1

    if not parsed_arguments.check:
        for formatted_file in formatted_files:
            formatted_file.path.write_text(formatted_file.source)

    for formatted_file in formatted_files:
        sys.stdout.write(f"{formatted_file.path}\n")

    return 1 if parsed_arguments.check and formatted_files else 0


if __name__ == "__main__":
    raise SystemExit(main())
