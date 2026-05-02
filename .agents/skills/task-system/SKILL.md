---
name: tasks
description: Summarize task classes, methods, signatures, and instance wiring from the generated task graph. Use when working with the task system, creating new tasks, changing task connections, or discovering how data flows.
---

# Tasks

## Overview

This repository uses a task graph defined declaratively in `src/brains_server/agents/thinking_agent.py`. Use this skill inspect that task graph via the `tools/task_graph_summary.py` tool.

Before interpreting the tool's output, review [the task system documentation](references/the-task-system.md) for task-system semantics.

## Command

When using this skill you MUST run this command before making or planning any changes:

```bash
uv run --dev python tools/task_graph_summary.py
```

Consider also running it after you have made your changes to validate that they are correctly wired up.

## Output interpretation

The script prints a Python-like summary:

- Source code locations (`# Defined in ...`)
- method signature including subscription and publisher types
- method docstring content
- task instance wiring comments (`#: source -> input_channel`)
- explicit `(system input)` marker for external system-input channels

Use this output to answer questions such as:

- what methods exist on each task
- what data subscriptions each method consumes
- what publisher handles each method can emit through
- which upstream sources feed each task instance input channel
