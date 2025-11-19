"""Tests for streaming chunk helper responses."""

import pytest

from app.api.endpoints import create_response_chunk
from app.schemas.openai import ChatCompletionChunk


@pytest.mark.parametrize(
    "chunk,is_final,expected_finish",
    [
        ({"content": "hello world"}, False, None),
        ({"content": "done"}, True, "stop"),
    ],
)
def test_create_response_chunk_with_content_dict(
    chunk: dict[str, str], is_final: bool, expected_finish: str | None
) -> None:
    """Ensure content-only dict chunks stream assistant text."""
    response = create_response_chunk(
        chunk,
        model="test-model",
        chat_id="chat-1",
        created_time=1,
        is_final=is_final,
        finish_reason="stop",
    )

    assert isinstance(response, ChatCompletionChunk)
    delta = response.choices[0].delta
    assert delta is not None
    assert delta.content == chunk["content"]
    assert delta.role == "assistant"
    assert response.choices[0].finish_reason == expected_finish
