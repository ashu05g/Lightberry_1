"""Motor cortex task for executing tool actions based on context.

This task:
- Takes a full instruction string as input (e.g., "Go forward then turn right and wave")
- Uses LLM to determine which tools to execute in sequence
- Publishes tool invocation requests and waits for results
- Continues executing until all steps are complete
"""

import asyncio
import json
from datetime import UTC, datetime
from typing import Any, ClassVar, Final, cast

from openai import AsyncOpenAI
from openai.types.chat import (
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageParam,
    ChatCompletionUserMessageParam,
)
from opentelemetry import trace

from brains_server.brains.message_types import ActionRequest, ActionResult
from brains_server.external_services.openai import OpenAiConfig
from brains_server.task_system.task import Publisher, Subscribe, Task, TaskConfig, dont_instrument
from lightberry.v1 import cloud_interface_pb2

#: Maximum number of tool call iterations to prevent infinite loops
MAX_TOOL_ITERATIONS: Final = 10
#: Timeout for waiting for tool invocation results
TOOL_RESULT_TIMEOUT_S: Final = 30.0
#: Maximum duration for the built-in wait tool
MAX_WAIT_DURATION_S: Final = 10.0
#: Name of the built-in wait tool
WAIT_TOOL_NAME: Final = "wait"
#: OpenAI function tool schema for the built-in wait tool
WAIT_TOOL_SCHEMA: Final[ChatCompletionFunctionToolParam] = {
    "type": "function",
    "function": {
        "name": WAIT_TOOL_NAME,
        "description": f"Wait for a specified duration before continuing. Maximum {MAX_WAIT_DURATION_S:.0f} seconds.",
        "parameters": {
            "type": "object",
            "properties": {
                "duration_seconds": {
                    "type": "number",
                    "description": f"Duration to wait in seconds (0 to {MAX_WAIT_DURATION_S:.0f}).",
                },
            },
            "required": ["duration_seconds"],
        },
    },
}


class MotorCortexTaskConfig(TaskConfig):
    """Configuration for motor cortex task."""

    model_config: ClassVar[dict[str, bool]] = {"arbitrary_types_allowed": True}

    #: Tool definitions from the robot
    tool_descriptions: list[cloud_interface_pb2.ToolDescription]
    #: LLM configuration
    llm_config: OpenAiConfig
    #: System prompt for the LLM
    system_prompt: str = """\
You are an action execution assistant that controls a robot.
Based on the instructions provided, execute the required actions step by step.
Call tools one at a time and wait for the result before proceeding to the next step.
When all steps are complete, respond with text saying 'Done' without making any tool calls.
"""
    #: Model to use
    model: str = "gpt-oss-120b"


def _tool_description_to_openai_schema(tool: cloud_interface_pb2.ToolDescription) -> ChatCompletionFunctionToolParam:
    """Convert protobuf ToolDescription to OpenAI function tool format.

    Args:
        tool: Protobuf tool description from the robot.

    Returns:
        OpenAI-compatible tool schema for chat completions.
    """
    properties: dict[str, dict[str, Any]] = {}
    required: list[str] = []

    for param in tool.input_parameters:
        prop: dict[str, Any] = {"type": param.type, "description": param.description}
        if param.enum_values:
            prop["enum"] = list(param.enum_values)
        properties[param.name] = prop

        if param.is_required:
            required.append(param.name)

    return {
        "type": "function",
        "function": {
            "name": tool.tool_name,
            "description": tool.description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


class MotorCortexTask(Task):
    """Executes tool actions based on context."""

    slog_channel = "tool"

    config: MotorCortexTaskConfig

    #: OpenAI client instance
    _openai_client: AsyncOpenAI
    #: Converted tool schemas for OpenAI
    _tools: list[ChatCompletionFunctionToolParam]
    #: OpenTelemetry attributes for tracing
    _telemetry_attributes: dict[str, str]
    #: Map of invocation IDs to futures awaiting results
    _pending_results: dict[str, asyncio.Future[ActionResult]]
    #: Counter to detect when a newer request has interrupted the current one
    _current_request_id: int

    async def on_start(self) -> None:
        """Initialize LLM client and convert tool definitions."""
        self._openai_client = self.config.llm_config.make_client()
        self._token_counter = self.config.llm_config.make_token_counter(self.meter, self.config.model)
        self._tools = [_tool_description_to_openai_schema(tool) for tool in self.config.tool_descriptions]
        self._tools.append(WAIT_TOOL_SCHEMA)
        self._telemetry_attributes = self.config.llm_config.make_open_telemetry_attributes(self.config.model)
        self._pending_results = {}
        self._current_request_id = 0
        self.logger.debug("MotorCortexTask initialized with %d tools", len(self._tools))

    async def on_stop(self) -> None:
        """Close LLM client and cancel pending futures."""
        for future in self._pending_results.values():
            if not future.done():
                future.cancel()
        self._pending_results.clear()
        await self._openai_client.close()

    @dont_instrument
    async def process_tool_call_result(
        self,
        tool_invocation_response: Subscribe[cloud_interface_pb2.ToolInvocationResponse],
        tool_invocation_result: Publisher[ActionResult],
    ) -> None:
        """Process tool invocation results and resolve pending futures.

        Args:
            tool_invocation_response: Tool invocation response from the robot.
            tool_invocation_result: Publisher for tool invocation results.
        """
        if error_message := tool_invocation_response.error_message:
            self.logger.warning("Failed: %s — %s", tool_invocation_response.invocation_id, error_message)
            action_result = ActionResult(
                invocation_id=tool_invocation_response.invocation_id, content=error_message, success=False
            )
        else:
            self.logger.info("Success: %s", tool_invocation_response.invocation_id)
            action_result = ActionResult(
                invocation_id=tool_invocation_response.invocation_id, content="Success", success=True
            )

        await tool_invocation_result.publish(action_result)

        # Resolve the pending future if one exists
        if (future := self._pending_results.pop(tool_invocation_response.invocation_id, None)) and not future.done():
            future.set_result(action_result)

    async def handle_action_request(  # noqa: PLR0915
        self,
        requested_action: Subscribe[ActionRequest],
        tool_invocation: Publisher[cloud_interface_pb2.CloudToRobotData],
    ) -> None:
        """Execute a series of actions to fulfill the instruction.

        Takes a full instruction (e.g., "Go forward then turn right and wave") and executes multiple tool calls in
        sequence, waiting for each result before proceeding to the next step.

        Args:
            requested_action: The requested action containing instruction and reasoning.
            tool_invocation: Publisher for tool invocation requests.
        """
        current_span = trace.get_current_span()
        current_span.set_attribute("lightberry.action", requested_action.instruction)

        # Increment the request ID to signal any in-progress request to stop
        self._current_request_id += 1
        request_id = self._current_request_id

        # Cancel pending futures from any previous request
        for future in self._pending_results.values():
            if not future.done():
                future.cancel()
        self._pending_results.clear()

        if not self._tools:
            self.logger.warning("No tools available, cannot execute action: %s", requested_action.instruction)
            return

        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": self.config.system_prompt},
            {
                "role": "user",
                "content": f"Execute the following instructions step by step:\n{requested_action.instruction}",
            },
        ]

        for iteration in range(MAX_TOOL_ITERATIONS):
            if self._current_request_id != request_id:
                self.logger.debug("Action request interrupted by newer request: %s", requested_action.instruction)
                return

            with self.tracer.start_as_current_span(
                "Motor Cortex Query", attributes={**self._telemetry_attributes, "iteration": str(iteration)}
            ) as span:
                span.set_attribute("gen_ai.request.body", json.dumps(messages, default=str))
                response = await self._openai_client.chat.completions.create(
                    model=self.config.model,
                    messages=messages,
                    tools=self._tools,
                )
                self._token_counter.add_openai_usage(response.usage)

                assistant_message = response.choices[0].message
                self.logger.debug("Message: %s", assistant_message)
                # Add assistant message to conversation history
                messages.append(
                    cast(
                        ChatCompletionUserMessageParam,
                        {
                            "role": "assistant",
                            "content": assistant_message.content,
                            "tool_calls": assistant_message.tool_calls,
                        },
                    )
                )

                # If no tool calls, the LLM has finished executing all steps
                if not assistant_message.tool_calls:
                    self.logger.debug(
                        "Motor cortex completed after %d iterations for: %s",
                        iteration + 1,
                        requested_action.instruction,
                    )
                    return

                # Process each tool call sequentially
                for raw_tool_call in assistant_message.tool_calls:
                    if raw_tool_call.type != "function":
                        self.logger.warning("Received tool call without function type")
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": raw_tool_call.id,
                                "content": "Error: Invalid tool call type",
                            }
                        )
                        continue
                    tool_call = cast(ChatCompletionMessageFunctionToolCall, raw_tool_call)

                    # Handle built-in wait tool locally
                    if tool_call.function.name == WAIT_TOOL_NAME:
                        with self.tracer.start_as_current_span("MotorCortex sleep"):
                            try:
                                arguments = json.loads(tool_call.function.arguments)
                                duration = min(float(arguments["duration_seconds"]), MAX_WAIT_DURATION_S)
                                duration = max(duration, 0.0)
                            except (json.JSONDecodeError, KeyError, ValueError) as error:
                                self.logger.exception("Invalid wait tool arguments")
                                messages.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tool_call.id,
                                        "content": f"Error: Invalid arguments - {error}",
                                    }
                                )
                                continue
                            self.logger.debug("Waiting for %.1f seconds", duration)
                            await asyncio.sleep(duration)
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tool_call.id,
                                    "content": f"Waited for {duration:.1f} seconds",
                                }
                            )
                            continue

                    # Create the tool invocation request
                    cloud_to_robot_message = cloud_interface_pb2.CloudToRobotData(
                        tool_invocation_request=cloud_interface_pb2.ToolInvocationRequest(
                            invocation_id=tool_call.id, tool_name=tool_call.function.name
                        )
                    )
                    cloud_to_robot_message.tool_invocation_request.timestamp.FromDatetime(datetime.now(UTC))

                    try:
                        arguments = json.loads(tool_call.function.arguments)
                        for key, value in arguments.items():
                            cloud_to_robot_message.tool_invocation_request.parameters[key] = json.dumps(value)
                    except json.JSONDecodeError as error:
                        self.logger.exception("Failed to parse tool arguments")
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": f"Error: Invalid arguments - {error}",
                            }
                        )
                        continue

                    # Create a future to wait for the result
                    result_future: asyncio.Future[ActionResult] = asyncio.get_running_loop().create_future()
                    self._pending_results[tool_call.id] = result_future

                    # Publish the tool invocation
                    self.logger.info("Invoking: %s(%s)", tool_call.function.name, tool_call.function.arguments)

                    with self.tracer.start_as_current_span(f"MotorCortex: {tool_call.function.name}"):
                        await tool_invocation.publish(cloud_to_robot_message)

                        # Wait for the result
                        try:
                            result = await asyncio.wait_for(result_future, timeout=TOOL_RESULT_TIMEOUT_S)
                            result_content = result.content
                        except TimeoutError:
                            self.logger.warning("Timeout waiting for tool result: %s", tool_call.id)
                            self._pending_results.pop(tool_call.id, None)
                            result_content = "Error: Timeout waiting for tool result"
                        except asyncio.CancelledError:
                            self.logger.warning("Tool invocation cancelled: %s", tool_call.id)
                            self._pending_results.pop(tool_call.id, None)
                            result_content = "Error: Tool invocation cancelled"

                    # Check for interruption after awaiting tool result
                    if self._current_request_id != request_id:
                        self.logger.debug(
                            "Action request interrupted by newer request: %s", requested_action.instruction
                        )
                        return

                    # Add tool result to conversation
                    messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": result_content})
                    self.logger.debug("Tool %s result: %s", tool_call.function.name, result_content)

        self.logger.warning(
            "Motor cortex reached max iterations (%d) for: %s", MAX_TOOL_ITERATIONS, requested_action.instruction
        )
