"""Tests for parser factory defaults and overrides."""

from app.handler.parser import (
    Glm4MoEToolParser,
    ParserFactory,
    Qwen3CoderThinkingParser,
    Qwen3CoderToolParser,
    Qwen3ThinkingParser,
)


def test_create_parsers_uses_defaults_for_model_type() -> None:
    """Default parsers should match the model type mapping."""
    thinking_parser, tool_parser = ParserFactory.create_parsers(model_type="qwen3_coder")

    assert isinstance(thinking_parser, Qwen3CoderThinkingParser)
    assert isinstance(tool_parser, Qwen3CoderToolParser)


def test_create_parsers_preserves_manual_reasoning_and_default_tool() -> None:
    """Manual reasoning parser should not override default tool parser."""
    thinking_parser, tool_parser = ParserFactory.create_parsers(
        model_type="glm4_moe", manual_reasoning_parser="qwen3"
    )

    assert isinstance(thinking_parser, Qwen3ThinkingParser)
    assert isinstance(tool_parser, Glm4MoEToolParser)
