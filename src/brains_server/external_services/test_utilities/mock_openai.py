"""Test utilities to mock OpenAI-compatible APIs."""

from collections.abc import AsyncIterator

from openai.types.chat.chat_completion_chunk import (
    ChatCompletionChunk,
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)


def create_content_chunk(content: str, chunk_id: str = "chatcmpl-test") -> ChatCompletionChunk:
    """Create a ChatCompletionChunk with content."""
    return ChatCompletionChunk(
        id=chunk_id,
        choices=[Choice(delta=ChoiceDelta(content=content), finish_reason=None, index=0)],
        created=1234567890,
        model="gpt-4",
        object="chat.completion.chunk",
    )


def create_stop_chunk(chunk_id: str = "chatcmpl-test") -> ChatCompletionChunk:
    """Create a ChatCompletionChunk signaling completion."""
    return ChatCompletionChunk(
        id=chunk_id,
        choices=[Choice(delta=ChoiceDelta(), finish_reason="stop", index=0)],
        created=1234567890,
        model="gpt-4",
        object="chat.completion.chunk",
    )


def create_tool_call_chunk(
    tool_call_id: str,
    name: str,
    arguments: str = "{}",
    index: int = 0,
    chunk_id: str = "chatcmpl-test",
) -> ChatCompletionChunk:
    """Create a ChatCompletionChunk with a tool call."""
    return ChatCompletionChunk(
        id=chunk_id,
        choices=[
            Choice(
                delta=ChoiceDelta(
                    tool_calls=[
                        ChoiceDeltaToolCall(
                            index=index,
                            id=tool_call_id,
                            function=ChoiceDeltaToolCallFunction(name=name, arguments=arguments),
                        )
                    ]
                ),
                finish_reason=None,
                index=0,
            )
        ],
        created=1234567890,
        model="gpt-4",
        object="chat.completion.chunk",
    )


def create_tool_calls_stop_chunk(chunk_id: str = "chatcmpl-test") -> ChatCompletionChunk:
    """Create a ChatCompletionChunk signaling tool call completion."""
    return ChatCompletionChunk(
        id=chunk_id,
        choices=[Choice(delta=ChoiceDelta(), finish_reason="tool_calls", index=0)],
        created=1234567890,
        model="gpt-4",
        object="chat.completion.chunk",
    )


async def mock_streaming_response(chunks: list[ChatCompletionChunk]) -> AsyncIterator[ChatCompletionChunk]:
    """Create an async iterator that yields chunks."""
    for chunk in chunks:
        yield chunk
