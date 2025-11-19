"""
Qwen3-Coder XML-style tool parser
<tool_call>
  <function=name>
  <parameter=key>value</parameter>
  ...
  </function>
</tool_call>

This parser is "defensive" and handles models that
omit closing </parameter> or </function> tags.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseToolParser, BaseThinkingParser

TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
 
# Qwen3-Coder doesn't use a dedicated <think> tag,
# but we can provide a placeholder for consistency if needed.
THINKING_OPEN = "<think>"
THINKING_CLOSE = "</think>"

class Qwen3CoderThinkingParser(BaseThinkingParser):
    """Parser for Qwen3-Coder model's thinking response format."""

    def __init__(self):
        super().__init__(
            thinking_open=THINKING_OPEN,
            thinking_close=THINKING_CLOSE
        )

class Qwen3CoderToolParser(BaseToolParser):
    """Parser for the native XML tool format produced by Qwen3-Coder."""

    def __init__(self):
        super().__init__(tool_open=TOOL_OPEN, tool_close=TOOL_CLOSE)

        # ---------- helpers ------------------------------------------------------
        # This regex finds the function block.
        # It matches <function=...>...</function> (group 1)
        # OR <function=...>[to end of string] (group 2)
        # This handles a missing </function> tag.
        self._FN_RE = re.compile(
            r"<function=(.*?)</function>|<function=(.*)$", re.DOTALL
        )

        # This regex finds a parameter.
        # It matches <parameter=...>...</parameter> (explicit close)
        # OR <parameter=...>(?=) (implicit close by next tag)
        self._PRM_RE = re.compile(
            # group 1: key>value
            r"<parameter=(.*?)"
            # Non-capturing group for "stop" condition
            r"(?:</parameter>|(?=<parameter=)|(?=</function>)|$)",
            re.DOTALL,
        )

    # ---------- public API ---------------------------------------------------
    def _parse_tool_content(self, tool_content: str) -> Optional[Dict[str, Any]]:
        """
        Converts Qwen-Coder's XML format to an OpenAI-compatible dict.
        """
        
        # 1. Find the function block (handles missing </function>)
        m_fn = self._FN_RE.search(tool_content)
        if not m_fn:
            print(f"Qwen-Coder: No <function=...> block found in: {tool_content}")
            return None

        # Use group 1 if </function> exists, otherwise use group 2
        function_call_str = m_fn.group(1) or m_fn.group(2)
        if not function_call_str:
            print(f"Qwen-Coder: Empty function block in: {tool_content}")
            return None

        # 2. Extract function name
        try:
            # Name is everything up to the *first* '>'
            end_index = function_call_str.index(">")
            name = function_call_str[:end_index].strip()
            # Body is everything after
            body = function_call_str[end_index + 1 :]
        except ValueError:
            print(f"Qwen-Coder: Malformed function block, no '>': {function_call_str}")
            return None

        # 3. Extract parameters
        args: Dict[str, Any] = {}
        
        # Use findall for the defensive parameter regex
        for match_text in self._PRM_RE.findall(body):
            if not match_text:
                continue

            try:
                # The match_text is "key>value"
                idx = match_text.index(">")
                key = match_text[:idx].strip()
                val_str = match_text[idx + 1 :].strip()
                val: Any = val_str  # Default to string

                # Rudimentary type coercion
                if val_str.lower() in ("true", "false"):
                    val = val_str.lower() == "true"
                else:
                    try:
                        val = int(val_str)
                    except ValueError:
                        try:
                            val = float(val_str)
                        except ValueError:
                            pass  # leave as string
                args[key] = val

            except ValueError:
                # Malformed parameter, e.g., "key_no_value"
                print(f"Qwen-Coder: Skipping malformed parameter: {match_text}")
                continue

        return {"name": name, "arguments": args}

    # We do NOT override parse_stream.
    # The BaseToolParser's default implementation will buffer
    # everything between TOOL_OPEN and TOOL_CLOSE and pass the
    # resulting string to our _parse_tool_content method.
