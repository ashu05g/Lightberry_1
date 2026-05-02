"""Tools for visualizing systems of tasks."""

import inspect
import json
import re
from dataclasses import dataclass
from typing import Final, cast

from brains_server.task_system.system import (
    Connection,
    SystemBuilder,
    SystemInputHandle,
    SystemOutputHandle,
    TaskInputHandle,
    TaskOutputHandle,
)
from brains_server.task_system.task import MethodTimerTrigger, SubscriptionType, Task, TaskMeta


@dataclass(frozen=True)
class _NodeInfo:
    """Information about a node in the Mermaid diagram."""

    #: The name of the task instance this node is associated with.
    task_instance_name: str
    #: The name of the method this node represents, or `None` for the task instance itself.
    method_name: str | None
    #: The Mermaid node ID.
    node_id: str
    #: The method docstring.
    method_docstring: str | None = None
    #: Subscription signatures for method arguments.
    subscription_signatures: tuple[str, ...] = ()
    #: Publisher signatures for method outputs.
    publisher_signatures: tuple[str, ...] = ()


_NON_IDENTIFIER_RE: Final = re.compile(r"[^0-9A-Za-z_]")


def _mermaid_id(value: str) -> str:
    value = _NON_IDENTIFIER_RE.sub("_", value)
    if not value:
        raise ValueError("Cannot create mermaid ID from empty string")
    return f"_{value}" if value[0].isdigit() else value


def _system_input_node_id(input_name: str) -> str:
    return f"system_input__{_mermaid_id(input_name)}"


def _system_output_node_id(output_name: str) -> str:
    return f"system_output__{_mermaid_id(output_name)}"


def _method_node_id(task_instance_name: str, method_name: str) -> str:
    return f"{_mermaid_id(task_instance_name)}__{_mermaid_id(method_name)}"


def _dot_id(value: str) -> str:
    return f"node_{_mermaid_id(value)}"


def _create_edge(source_id: str, sink_id: str, *, label: str | None = None, dotted: bool = False) -> str:
    if dotted:
        text = f"{source_id} -. {label} .-> {sink_id}" if label else f"{source_id} -.-> {sink_id}"
    else:
        text = f"{source_id} -- {label} --> {sink_id}" if label else f"{source_id} --> {sink_id}"
    return " " * 4 + text


def generate_mermaid_flowchart(system: SystemBuilder) -> str:
    """Generate a Mermaid flowchart diagram for a SystemBuilder."""
    task_list = system.get_tasks()

    # Per-task method nodes
    method_nodes_by_task: dict[str, list[_NodeInfo]] = {name: [] for name, _ in task_list}
    # Channel -> producing methods (for TaskOutputHandle sources)
    producers_by_output: dict[tuple[str, str], list[_NodeInfo]] = {}
    # Channel -> consuming methods with subscription type (for TaskInputHandle sinks)
    consumers_by_input: dict[tuple[str, str], list[tuple[_NodeInfo, SubscriptionType]]] = {}

    for task_instance_name, task_class in task_list:
        # Task methods with channel metadata
        for method, channel_data in task_class.get_task_methods():
            node = _NodeInfo(
                task_instance_name=task_instance_name,
                method_name=method.__name__
                + (" (timer)" if isinstance(channel_data.method_trigger, MethodTimerTrigger) else ""),
                node_id=_method_node_id(task_instance_name, method.__name__),
            )

            method_nodes_by_task[task_instance_name].append(node)

            for sub in channel_data.subscriptions.values():
                consumers_by_input.setdefault((task_instance_name, sub.channel_name), []).append(
                    (node, sub.subscription_type)
                )

            for out in channel_data.outputs.values():
                producers_by_output.setdefault((task_instance_name, out.channel_name), []).append(node)

        # Represent the task instance itself if there are dynamic publishers.
        if getattr(task_class, "on_start_publishers", None):
            node = _NodeInfo(
                task_instance_name=task_instance_name, method_name=None, node_id=_mermaid_id(task_instance_name)
            )
            method_nodes_by_task[task_instance_name].append(node)
            for out in task_class.on_start_publishers.values():
                producers_by_output.setdefault((task_instance_name, out.channel_name), []).append(node)

    connections = system.get_connections()
    lines: list[str] = ["flowchart TD"]

    # Nodes for inputs and outputs
    lines.extend(
        f"    {_system_input_node_id(name)}[{name}]@{{ shape: stadium }}"
        for name in sorted({c.source.name for c in connections if isinstance(c.source, SystemInputHandle)})
    )
    lines.extend(
        f"    {_system_output_node_id(name)}[{name}]@{{ shape: stadium }}"
        for name in sorted({c.sink.name for c in connections if isinstance(c.sink, SystemOutputHandle)})
    )

    # Task subgraphs
    for task_instance_name, task_class in task_list:
        lines.append(f"    subgraph {task_instance_name}")
        lines.append(f'        {task_instance_name}__doc["`**{task_class.__qualname__}**`"]@{{ shape: text }}')
        lines.extend(
            f'        {node.node_id}["{node.method_name}"]'
            for node in sorted(
                (x for x in method_nodes_by_task[task_instance_name] if x.method_name is not None),
                key=lambda n: n.method_name or "",
            )
        )
        lines.append("    end")

    # Wire connections in the diagram
    data_edges: list[str] = []
    for connection in connections:
        source_nodes: list[str] = []
        match connection.source:
            case SystemInputHandle(name=name):
                source_nodes = [_system_input_node_id(name)]
            case TaskOutputHandle(task_name=task_name, channel_name=channel_name):
                source_nodes = [n.node_id for n in producers_by_output.get((task_name, channel_name), [])]

        match connection.sink:
            case SystemOutputHandle(name=out_name):
                data_edges.extend(
                    _create_edge(source_node, _system_output_node_id(out_name), label=out_name)
                    for source_node in source_nodes
                )
            case TaskInputHandle(task_name=sink_task, channel_name=sink_channel):
                for consumer_node, subscription_type in consumers_by_input.get((sink_task, sink_channel), []):
                    data_edges.extend(
                        _create_edge(
                            source_node,
                            consumer_node.node_id,
                            label=sink_channel,
                            dotted=subscription_type is not SubscriptionType.EVERY_MESSAGE,
                        )
                        for source_node in source_nodes
                    )

    lines.extend(sorted(set(data_edges)))
    return "\n".join(lines) + "\n"


def _create_dot_edge(
    source_id: str,
    sink_id: str,
    *,
    label: str | None = None,
    source_channel: str | None = None,
    dotted: bool = False,
) -> str:
    attributes: list[str] = []
    if label is not None:
        attributes.append(f'label="{label}"')
    if source_channel is not None:
        attributes.append(f'source_channel="{source_channel}"')
    if dotted:
        attributes.append('style="dashed"')
    return (
        f"    {source_id} -> {sink_id};"
        if not attributes
        else f"    {source_id} -> {sink_id} [{', '.join(attributes)}];"
    )


def _sanitize_dot_attribute_value(value: str) -> str:
    """Sanitize text for a DOT quoted attribute value."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_type_name(data_type: type) -> str:
    """Format a type name for DOT metadata."""
    module_name = getattr(data_type, "__module__", None)
    qualified_name = getattr(data_type, "__qualname__", None)
    if module_name is not None and qualified_name is not None:
        if module_name == "builtins":
            return qualified_name
        return f"{module_name}.{qualified_name}"
    return name if (name := getattr(data_type, "__name__", None)) is not None else str(data_type)


def _format_subscription_signature(subscription_type: SubscriptionType, data_type: type, argument_name: str) -> str:
    """Format a method subscription argument as a pseudo type annotation."""
    subscription_wrapper = {
        SubscriptionType.EVERY_MESSAGE: "Subscribe",
        SubscriptionType.LATEST_MESSAGE: "SubscribeLatest",
        SubscriptionType.LATEST_MESSAGE_OPTIONAL: "SubscribeOptional",
    }[subscription_type]
    return f"{argument_name}: {subscription_wrapper}[{_format_type_name(data_type)}]"


def _format_publisher_signature(data_type: type, argument_name: str) -> str:
    """Format a method output as a pseudo publisher annotation."""
    return f"{argument_name}: Publisher[{_format_type_name(data_type)}]"


def _build_dot_node_indexes(
    task_list: list[tuple[str, type[Task]]],
) -> tuple[
    dict[str, list[_NodeInfo]],
    dict[tuple[str, str], list[_NodeInfo]],
    dict[tuple[str, str], list[tuple[_NodeInfo, SubscriptionType]]],
]:
    method_nodes_by_task: dict[str, list[_NodeInfo]] = {name: [] for name, _ in task_list}
    producers_by_output: dict[tuple[str, str], list[_NodeInfo]] = {}
    consumers_by_input: dict[tuple[str, str], list[tuple[_NodeInfo, SubscriptionType]]] = {}

    for task_instance_name, task_class in task_list:
        task_meta = cast(TaskMeta, task_class)

        for method, channel_data in task_meta.get_task_methods():
            method_name = method.__name__
            label_method_name = method_name + (
                " (timer)" if isinstance(channel_data.method_trigger, MethodTimerTrigger) else ""
            )
            node = _NodeInfo(
                task_instance_name=task_instance_name,
                method_name=label_method_name,
                node_id=_dot_id(_method_node_id(task_instance_name, method_name)),
                method_docstring=inspect.getdoc(method),
                subscription_signatures=tuple(
                    _format_subscription_signature(
                        subscription.subscription_type, subscription.data_type, argument_name
                    )
                    for argument_name, subscription in sorted(channel_data.subscriptions.items())
                ),
                publisher_signatures=tuple(
                    _format_publisher_signature(output.data_type, argument_name)
                    for argument_name, output in sorted(channel_data.outputs.items())
                ),
            )

            method_nodes_by_task[task_instance_name].append(node)

            for sub in channel_data.subscriptions.values():
                consumers_by_input.setdefault((task_instance_name, sub.channel_name), []).append(
                    (node, sub.subscription_type)
                )

            for out in channel_data.outputs.values():
                producers_by_output.setdefault((task_instance_name, out.channel_name), []).append(node)

        if task_meta.on_start_publishers:
            node = _NodeInfo(
                task_instance_name=task_instance_name,
                method_name=task_instance_name,
                node_id=_dot_id(task_instance_name),
            )
            method_nodes_by_task[task_instance_name].append(node)
            for out in task_meta.on_start_publishers.values():
                producers_by_output.setdefault((task_instance_name, out.channel_name), []).append(node)

    return method_nodes_by_task, producers_by_output, consumers_by_input


def _create_dot_header_lines(connections: list[Connection]) -> list[str]:
    lines: list[str] = [
        "digraph thinking_agent {",
        '    rankdir="TB";',
        '    graph [fontname="Arial"];',
        '    node [fontname="Arial"];',
        '    edge [fontname="Arial"];',
    ]
    lines.extend(
        f'    {_dot_id(_system_input_node_id(name))} [label="{name}", shape="oval"];'
        for name in sorted({c.source.name for c in connections if isinstance(c.source, SystemInputHandle)})
    )
    lines.extend(
        f'    {_dot_id(_system_output_node_id(name))} [label="{name}", shape="oval"];'
        for name in sorted({c.sink.name for c in connections if isinstance(c.sink, SystemOutputHandle)})
    )
    return lines


def _append_dot_task_subgraphs(
    *,
    lines: list[str],
    task_list: list[tuple[str, type[Task]]],
    method_nodes_by_task: dict[str, list[_NodeInfo]],
) -> None:
    for task_instance_name, task_class in task_list:
        lines.append(f"    subgraph cluster_{_mermaid_id(task_instance_name)} {{")
        lines.append(f'        label="{task_instance_name} ({task_class.__qualname__})";')
        for node in sorted(
            method_nodes_by_task[task_instance_name],
            key=lambda node_info: node_info.method_name or "",
        ):
            if node.method_name is None:
                continue
            attributes = [f'label="{node.method_name}"', 'shape="box"']
            if node.method_docstring:
                attributes.append(f'docstring="{_sanitize_dot_attribute_value(node.method_docstring)}"')
            if node.subscription_signatures:
                attributes.append(
                    f'subscriptions_json="{_sanitize_dot_attribute_value(json.dumps(node.subscription_signatures))}"'
                )
            if node.publisher_signatures:
                attributes.append(
                    f'publishers_json="{_sanitize_dot_attribute_value(json.dumps(node.publisher_signatures))}"'
                )
            lines.append(f"        {node.node_id} [{', '.join(attributes)}];")
        lines.append("    }")


def _create_dot_data_edges(
    *,
    connections: list[Connection],
    producers_by_output: dict[tuple[str, str], list[_NodeInfo]],
    consumers_by_input: dict[tuple[str, str], list[tuple[_NodeInfo, SubscriptionType]]],
) -> set[str]:
    data_edges: set[str] = set()
    for connection in connections:
        source_nodes: list[str] = []
        match connection.source:
            case SystemInputHandle(name=name):
                source_nodes = [_dot_id(_system_input_node_id(name))]
            case TaskOutputHandle(task_name=task_name, channel_name=channel_name):
                source_nodes = [node.node_id for node in producers_by_output.get((task_name, channel_name), [])]

        match connection.sink:
            case SystemOutputHandle(name=output_name):
                for source_node in source_nodes:
                    data_edges.add(
                        _create_dot_edge(
                            source_node,
                            _dot_id(_system_output_node_id(output_name)),
                            label=output_name,
                        )
                    )
            case TaskInputHandle(task_name=sink_task, channel_name=sink_channel):
                for consumer_node, subscription_type in consumers_by_input.get((sink_task, sink_channel), []):
                    for source_node in source_nodes:
                        data_edges.add(
                            _create_dot_edge(
                                source_node,
                                consumer_node.node_id,
                                label=sink_channel,
                                source_channel=(
                                    connection.source.channel_name
                                    if isinstance(connection.source, TaskOutputHandle)
                                    else None
                                ),
                                dotted=subscription_type is not SubscriptionType.EVERY_MESSAGE,
                            )
                        )
    return data_edges


def generate_dot_digraph(system: SystemBuilder) -> str:
    """Generate a Graphviz DOT graph for a SystemBuilder."""
    task_list = system.get_tasks()
    method_nodes_by_task, producers_by_output, consumers_by_input = _build_dot_node_indexes(task_list)
    connections = system.get_connections()
    lines = _create_dot_header_lines(connections)
    _append_dot_task_subgraphs(
        lines=lines,
        task_list=task_list,
        method_nodes_by_task=method_nodes_by_task,
    )
    lines.extend(
        sorted(
            _create_dot_data_edges(
                connections=connections,
                producers_by_output=producers_by_output,
                consumers_by_input=consumers_by_input,
            )
        )
    )

    lines.append("}")
    return "\n".join(lines) + "\n"
