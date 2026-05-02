import argparse
import importlib
import inspect
import json
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal, Protocol, Self, cast

from ast_grep_py import SgRoot

from brains_server.task_system.system import SystemBuilder
from brains_server.task_system.task import Task

NodeKind = Literal["method", "task", "system_input", "system_output"]

DOT_TASK_LABEL_PATTERN: Final[re.Pattern[str]] = re.compile(r'^label="(?P<task>[^"]+) \((?P<class>[^"]+)\)";$')
DOT_NODE_PATTERN: Final[re.Pattern[str]] = re.compile(r"^(?P<node_id>node_[A-Za-z0-9_]+) \[(?P<attrs>.*)\];$")
DOT_EDGE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^(?P<source>node_[A-Za-z0-9_]+) -> (?P<target>node_[A-Za-z0-9_]+)(?: \[(?P<attrs>[^\]]+)\])?;$"
)
DOT_ATTR_STYLE_DASHED_PATTERN: Final[re.Pattern[str]] = re.compile(r'style="dashed"')
DOT_ATTR_KV_PATTERN: Final[re.Pattern[str]] = re.compile(r'([A-Za-z0-9_]+)="((?:\\.|[^"\\])*)"')
DOT_METHOD_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^node_(?P<task>[A-Za-z0-9_]+)__(?P<method>[A-Za-z0-9_]+)$")
DOT_TASK_NODE_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^node_(?P<task>[A-Za-z0-9_]+)$")
DOT_SYSTEM_INPUT_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^node_system_input__([A-Za-z0-9_]+)$")
DOT_SYSTEM_OUTPUT_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^node_system_output__([A-Za-z0-9_]+)$")
TIMER_SUFFIX: Final[str] = " (timer)"
DEFAULT_DOT_PATH: Final[Path] = Path("src/brains_server/agents/thinking_agent.dot")
DEFAULT_AGENT_MODULE: Final[str] = "brains_server.agents.thinking_agent"
DEFAULT_SYSTEM_BUILDER_ATTR: Final[str] = "system_builder"


@dataclass(frozen=True)
class TaskInfo:
    """Task metadata from DOT subgraph labels."""

    name: str
    class_name: str
    source_file: str | None = None
    source_line: int | None = None


@dataclass(frozen=True)
class GraphNode:
    """A node in the task graph."""

    node_id: str
    kind: NodeKind
    label: str
    task_name: str | None = None
    method_name_normalized: str | None = None
    source_file: str | None = None
    source_line: int | None = None
    method_docstring: str | None = None
    subscription_signatures: tuple[str, ...] = ()
    publisher_signatures: tuple[str, ...] = ()


@dataclass(frozen=True)
class GraphEdge:
    """An edge in the task graph."""

    source_node_id: str
    target_node_id: str
    channel_name: str | None
    source_channel_name: str | None
    is_dashed: bool


@dataclass(frozen=True)
class _SourceLocation:
    """Source file path and line number of a Python definition."""

    source_file: str
    source_line: int


@dataclass
class _DotParseState:
    tasks: dict[str, TaskInfo]
    nodes: dict[str, GraphNode]
    outgoing_edges: dict[str, list[GraphEdge]]
    incoming_edges: dict[str, list[GraphEdge]]
    current_cluster_task: str | None = None


class _SgRangeStart(Protocol):
    line: int


class _SgRange(Protocol):
    start: _SgRangeStart


class _SgMatch(Protocol):
    def range(self) -> _SgRange: ...


class _SgNode(Protocol):
    def find(self, rule: dict[str, object]) -> _SgMatch | None: ...


def _normalize_source_path(path: Path) -> str:
    if (source_marker := "/src/") in path.as_posix():
        return f"src/{path.as_posix().split(source_marker, maxsplit=1)[1]}"
    return path.as_posix()


def _build_ast_grep_rule(*, kind: str, identifier: str, class_identifier: str | None = None) -> dict[str, object]:
    escaped_identifier = re.escape(identifier)
    identifier_rule: dict[str, object] = {"kind": "identifier", "regex": f"^{escaped_identifier}$", "stopBy": "end"}
    if class_identifier is None:
        return {"rule": {"kind": kind, "has": identifier_rule}}

    escaped_class_identifier = re.escape(class_identifier)
    class_identifier_rule: dict[str, object] = {
        "kind": "identifier",
        "regex": f"^{escaped_class_identifier}$",
        "stopBy": "end",
    }
    return {
        "rule": {
            "all": [
                {"kind": kind},
                {"has": identifier_rule},
                {
                    "inside": {
                        "kind": "class_definition",
                        "has": class_identifier_rule,
                        "stopBy": "end",
                    }
                },
            ]
        }
    }


def _find_definition_line(
    source_root: _SgNode, *, kind: str, identifier: str, class_identifier: str | None = None
) -> int | None:
    match = source_root.find(_build_ast_grep_rule(kind=kind, identifier=identifier, class_identifier=class_identifier))
    return None if match is None else match.range().start.line + 1


def _collect_source_locations_for_task(
    task_class: type[Task],
) -> tuple[_SourceLocation | None, dict[str, _SourceLocation]]:
    source_file = inspect.getsourcefile(task_class)
    if source_file is None:
        return None, {}

    source_path = Path(source_file)
    source_root = cast(_SgNode, SgRoot(source_path.read_text(), "python").root())
    task_class_name = task_class.__name__
    normalized_source_path = _normalize_source_path(source_path)

    class_line = _find_definition_line(source_root, kind="class_definition", identifier=task_class_name)
    task_location = (
        None if class_line is None else _SourceLocation(source_file=normalized_source_path, source_line=class_line)
    )

    method_locations: dict[str, _SourceLocation] = {}
    for method, _ in task_class.get_task_methods():
        method_name = method.__name__
        if method_name in method_locations:
            continue
        if (
            method_line := _find_definition_line(
                source_root,
                kind="function_definition",
                identifier=method_name,
                class_identifier=task_class_name,
            )
        ) is not None:
            method_locations[method_name] = _SourceLocation(
                source_file=normalized_source_path,
                source_line=method_line,
            )

    if (
        getattr(task_class, "on_start_publishers", None)
        and "on_start" not in method_locations
        and (
            on_start_line := _find_definition_line(
                source_root,
                kind="function_definition",
                identifier="on_start",
                class_identifier=task_class_name,
            )
        )
        is not None
    ):
        method_locations["on_start"] = _SourceLocation(
            source_file=normalized_source_path,
            source_line=on_start_line,
        )

    return task_location, method_locations


def _load_system_builder(module_name: str, attribute_name: str) -> SystemBuilder:
    module = importlib.import_module(module_name)
    builder = getattr(module, attribute_name)
    if not isinstance(builder, SystemBuilder):
        raise TypeError(f"{module_name}.{attribute_name} is not a SystemBuilder (got {type(builder).__name__}).")
    return builder


def _resolve_source_locations(
    system_builder: SystemBuilder,
) -> tuple[dict[str, _SourceLocation], dict[tuple[str, str], _SourceLocation]]:
    """Inspect task classes in `system_builder` to find source locations of tasks and their methods."""
    task_locations: dict[str, _SourceLocation] = {}
    method_locations: dict[tuple[str, str], _SourceLocation] = {}
    for task_instance_name, task_class in system_builder.get_tasks():
        task_location, methods = _collect_source_locations_for_task(task_class)
        if task_location is not None:
            task_locations[task_instance_name] = task_location
        for method_name, method_location in methods.items():
            method_locations[(task_instance_name, method_name)] = method_location
    return task_locations, method_locations


@dataclass
class TaskGraph:
    """A task graph."""

    tasks: dict[str, TaskInfo]
    nodes: dict[str, GraphNode]
    outgoing_edges: dict[str, list[GraphEdge]]
    incoming_edges: dict[str, list[GraphEdge]]

    @staticmethod
    def _parse_attributes(attributes: str) -> dict[str, str]:
        return dict(DOT_ATTR_KV_PATTERN.findall(attributes))

    @staticmethod
    def _decode_dot_attribute_value(value: str | None) -> str | None:
        if value is None:
            return None
        return value.replace("\\n", "\n").replace('\\"', '"').replace("\\\\", "\\")

    @classmethod
    def _parse_signature_list(cls, *, json_value: str | None) -> tuple[str, ...]:
        decoded_json = cls._decode_dot_attribute_value(json_value)
        if decoded_json is None:
            return ()
        parsed = json.loads(decoded_json)
        return tuple(str(entry) for entry in parsed) if isinstance(parsed, list) else ()

    @staticmethod
    def _is_ignored_line(line: str) -> bool:
        return (
            not line
            or line in {"digraph thinking_agent {", "}"}
            or line.startswith(("rankdir=", "graph [", "node [", "edge ["))
        )

    @classmethod
    def _handle_task_metadata(cls, line: str, state: _DotParseState) -> bool:
        if label_match := DOT_TASK_LABEL_PATTERN.match(line):
            task_name = label_match.group("task")
            state.tasks[task_name] = TaskInfo(name=task_name, class_name=label_match.group("class"))
            state.current_cluster_task = task_name
            return True
        return False

    @classmethod
    def _handle_node(cls, line: str, state: _DotParseState) -> bool:
        node_match = DOT_NODE_PATTERN.match(line)
        if node_match is None:
            return False
        node_id = node_match.group("node_id")
        attributes = cls._parse_attributes(node_match.group("attrs"))
        label = attributes.get("label")
        if label is None:
            raise ValueError(f"DOT node missing label: {node_id}")
        shape = attributes.get("shape")
        if shape == "oval":
            node_kind: NodeKind = "system_input" if DOT_SYSTEM_INPUT_ID_PATTERN.match(node_id) else "system_output"
            state.nodes[node_id] = GraphNode(node_id=node_id, kind=node_kind, label=label)
            return True
        if shape != "box":
            return True
        if method_match := DOT_METHOD_ID_PATTERN.match(node_id):
            state.nodes[node_id] = GraphNode(
                node_id=node_id,
                kind="method",
                label=label,
                task_name=method_match.group("task"),
                method_name_normalized=method_match.group("method"),
                method_docstring=cls._decode_dot_attribute_value(attributes.get("docstring")),
                subscription_signatures=cls._parse_signature_list(json_value=attributes.get("subscriptions_json")),
                publisher_signatures=cls._parse_signature_list(json_value=attributes.get("publishers_json")),
            )
            return True
        if task_match := DOT_TASK_NODE_ID_PATTERN.match(node_id):
            state.nodes[node_id] = GraphNode(
                node_id=node_id,
                kind="task",
                label=label,
                task_name=task_match.group("task"),
            )
            return True
        return True

    @classmethod
    def _handle_edge(cls, line: str, state: _DotParseState) -> bool:
        edge_match = DOT_EDGE_PATTERN.match(line)
        if edge_match is None:
            return False
        attrs = cls._parse_attributes(edge_match.group("attrs") or "")
        edge = GraphEdge(
            source_node_id=edge_match.group("source"),
            target_node_id=edge_match.group("target"),
            channel_name=attrs.get("label"),
            source_channel_name=attrs.get("source_channel"),
            is_dashed=DOT_ATTR_STYLE_DASHED_PATTERN.search(edge_match.group("attrs") or "") is not None,
        )
        state.outgoing_edges.setdefault(edge.source_node_id, []).append(edge)
        state.incoming_edges.setdefault(edge.target_node_id, []).append(edge)
        return True

    @classmethod
    def from_dot(cls, dot_source: str) -> Self:
        state = _DotParseState(tasks={}, nodes={}, outgoing_edges={}, incoming_edges={})
        for raw_line in dot_source.splitlines():
            line = raw_line.strip()
            if cls._is_ignored_line(line):
                continue
            if line.startswith("subgraph cluster_") or line == "}":
                state.current_cluster_task = None
                continue
            if cls._handle_task_metadata(line, state):
                continue
            if cls._handle_node(line, state):
                continue
            cls._handle_edge(line, state)
        return cls(
            tasks=state.tasks,
            nodes=state.nodes,
            outgoing_edges=state.outgoing_edges,
            incoming_edges=state.incoming_edges,
        )

    def with_resolved_source_locations(
        self,
        task_locations: dict[str, _SourceLocation],
        method_locations: dict[tuple[str, str], _SourceLocation],
    ) -> Self:
        """Return a copy of the graph with source file and line populated from runtime inspection."""
        enriched_tasks = {
            name: (
                replace(task_info, source_file=location.source_file, source_line=location.source_line)
                if (location := task_locations.get(name)) is not None
                else task_info
            )
            for name, task_info in self.tasks.items()
        }
        enriched_nodes = {
            node_id: self._apply_location_to_node(node, method_locations, task_locations)
            for node_id, node in self.nodes.items()
        }
        return type(self)(
            tasks=enriched_tasks,
            nodes=enriched_nodes,
            outgoing_edges=self.outgoing_edges,
            incoming_edges=self.incoming_edges,
        )

    @staticmethod
    def _apply_location_to_node(
        node: GraphNode,
        method_locations: dict[tuple[str, str], _SourceLocation],
        task_locations: dict[str, _SourceLocation],
    ) -> GraphNode:
        if (
            node.kind == "method"
            and node.task_name is not None
            and node.method_name_normalized is not None
            and (method_location := method_locations.get((node.task_name, node.method_name_normalized))) is not None
        ):
            return replace(node, source_file=method_location.source_file, source_line=method_location.source_line)
        if node.kind == "task" and node.task_name is not None:
            # Task nodes stand in for `on_start`-emitted dynamic publishers.
            on_start_location = method_locations.get((node.task_name, "on_start"))
            fallback_location = task_locations.get(node.task_name)
            if (chosen_location := on_start_location or fallback_location) is not None:
                return replace(node, source_file=chosen_location.source_file, source_line=chosen_location.source_line)
        return node

    def list_tasks_and_methods(self) -> dict[str, object]:
        tasks_payload: list[dict[str, object]] = []
        for task_name, task_info in sorted(self.tasks.items()):
            method_nodes = sorted(
                (node for node in self.nodes.values() if node.kind == "method" and node.task_name == task_name),
                key=lambda node: node.method_name_normalized or "",
            )
            methods_payload = [
                {
                    "method_name": node.method_name_normalized,
                    "source_file": node.source_file,
                    "source_line": node.source_line,
                    "docstring": node.method_docstring,
                    "subscription_signatures": list(node.subscription_signatures),
                    "publisher_signatures": list(node.publisher_signatures),
                }
                for node in method_nodes
            ]
            instance_connections: set[str] = set()
            for method_node in method_nodes:
                for edge in self.incoming_edges.get(method_node.node_id, []):
                    source_node = self.nodes[edge.source_node_id]
                    if source_node.kind == "system_input":
                        source_reference = f"{source_node.label} (system input)"
                    elif source_node.task_name is not None and edge.source_channel_name is not None:
                        source_reference = f"{source_node.task_name}.{edge.source_channel_name}"
                    else:
                        source_reference = source_node.label
                    instance_connections.add(f"{source_reference} -> {edge.channel_name or 'unknown_channel'}")
            tasks_payload.append(
                {
                    "task": task_name,
                    "task_class_name": task_info.class_name,
                    "source_file": task_info.source_file,
                    "source_line": task_info.source_line,
                    "methods": methods_payload,
                    "instance_connections": sorted(instance_connections),
                }
            )
        return {"tasks": tasks_payload}


def render_text_summary(summary: dict[str, object]) -> str:
    tasks = cast(list[dict[str, Any]], summary["tasks"])
    lines: list[str] = []
    for task in tasks:
        lines.append(
            f"# Defined in {task['source_file']}:{task['source_line']}"
            if task["source_file"] and task["source_line"]
            else "# Defined in unknown"
        )
        lines.append(f"class {task['task_class_name']}:")
        methods = cast(list[dict[str, Any]], task["methods"])
        if not methods:
            lines.append("    pass")
        for method in methods:
            lines.append(
                f"    # Defined at: {method['source_file']}:{method['source_line']}"
                if method["source_file"] and method["source_line"]
                else "    # Defined at: unknown"
            )
            signature = ", ".join(
                cast(list[str], method["subscription_signatures"]) + cast(list[str], method["publisher_signatures"])
            )
            lines.append(f"    def {method['method_name']}({signature}):")
            docstring = cast(str | None, method.get("docstring"))
            if docstring:
                doc_lines = docstring.splitlines()
                if len(doc_lines) == 1:
                    lines.append(f'        """{doc_lines[0]}"""')
                else:
                    lines.append('        """')
                    lines.extend(f"        {doc_line}" for doc_line in doc_lines)
                    lines.append('        """')
            else:
                lines.append('        """No docstring."""')
            lines.append("")
        lines.extend(f"#: {connection}" for connection in cast(list[str], task["instance_connections"]))
        lines.append(f"{task['task']} = {task['task_class_name']}()")
        lines.append("")
    return "\n".join(lines) + "\n"


def parse_arguments(arguments: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a text summary of task graph methods and connections.")
    parser.add_argument(
        "--dot-path",
        type=Path,
        default=DEFAULT_DOT_PATH,
        help="Path to the task graph DOT file.",
    )
    parser.add_argument(
        "--agent-module",
        default=DEFAULT_AGENT_MODULE,
        help="Dotted module path exporting the SystemBuilder used to resolve source locations at runtime.",
    )
    parser.add_argument(
        "--system-builder-attr",
        default=DEFAULT_SYSTEM_BUILDER_ATTR,
        help="Attribute name on the agent module that holds the SystemBuilder instance.",
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    parsed_arguments = parse_arguments(sys.argv[1:] if arguments is None else arguments)
    try:
        graph = TaskGraph.from_dot(parsed_arguments.dot_path.read_text())
    except FileNotFoundError:
        sys.stderr.write(f"DOT file not found: {parsed_arguments.dot_path}\n")
        return 1
    system_builder = _load_system_builder(parsed_arguments.agent_module, parsed_arguments.system_builder_attr)
    task_locations, method_locations = _resolve_source_locations(system_builder)
    graph = graph.with_resolved_source_locations(task_locations, method_locations)
    sys.stdout.write(render_text_summary(graph.list_tasks_and_methods()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
