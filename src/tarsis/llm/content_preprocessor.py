"""
Shared content preprocessing for LLM providers.

Provides tool-result truncation logic that all providers can use to keep
message payloads within reasonable token budgets.
"""

import logging
from typing import Any

from ..utils.content_fixes import (
    fix_model_html_escaping,
    remove_invalid_chars,
    remove_markdown_artifacts,
    unescape_model_content,
)

logger = logging.getLogger(__name__)

# Default truncation limits (chars)
DEFAULT_CODE_FILE_LIMIT = 50_000
DEFAULT_SEARCH_LIMIT = 20_000
DEFAULT_OUTPUT_LIMIT = 5_000

# Tools that produce large code/search output
CODE_FILE_TOOLS = frozenset({"read_file"})
SEARCH_TOOLS = frozenset(
    {"search_code", "grep_pattern", "search_files", "list_files", "list_directory"}
)


def truncate_tool_result(
    content: str,
    tool_name: str,
    *,
    code_file_limit: int = DEFAULT_CODE_FILE_LIMIT,
    search_limit: int = DEFAULT_SEARCH_LIMIT,
    output_limit: int = DEFAULT_OUTPUT_LIMIT,
) -> str:
    """
    Truncate a tool result string to a reasonable size.

    Different limits are applied depending on the tool:
    - ``read_file``: uses *code_file_limit* (large — code needs context)
    - Search tools: uses *search_limit*
    - Everything else: uses *output_limit*

    Args:
        content: Raw tool result text.
        tool_name: Name of the tool that produced the result.
        code_file_limit: Max chars for code-file tools.
        search_limit: Max chars for search tools.
        output_limit: Max chars for all other tools.

    Returns:
        Possibly-truncated content.
    """
    if not isinstance(content, str):
        return content

    if tool_name in CODE_FILE_TOOLS:
        max_chars = code_file_limit
    elif tool_name in SEARCH_TOOLS:
        max_chars = search_limit
    else:
        max_chars = output_limit

    if len(content) <= max_chars:
        return content

    original_length = len(content)
    if tool_name in CODE_FILE_TOOLS:
        notice = (
            f"\n\n[... Content truncated at {max_chars} chars "
            f"(file is {original_length} chars). "
            "Use search_code or grep_pattern to find specific sections "
            "you need to edit.]"
        )
    else:
        notice = (
            f"\n\n[... Output truncated. Showing first {max_chars} chars only.]"
        )

    truncated = content[:max_chars] + notice
    logger.info(
        f"Truncated {tool_name} result: {original_length} -> {len(truncated)} chars "
        f"(saved ~{(original_length - len(truncated)) // 4} tokens)"
    )
    return truncated


def clean_tool_arguments(raw_args: dict[str, Any]) -> dict[str, Any]:
    """
    Clean tool call arguments produced by an LLM.

    Applies content-fix transforms (markdown artifact removal, HTML unescaping,
    invalid-char removal) to every string value in *raw_args*.
    """
    cleaned: dict[str, Any] = {}
    for key, value in raw_args.items():
        if isinstance(value, str):
            value = remove_markdown_artifacts(value)
            value = unescape_model_content(value)
            value = fix_model_html_escaping(value)
            value = remove_invalid_chars(value)
        cleaned[key] = value
    return cleaned


def build_tool_use_id_map(messages: list[dict[str, Any]]) -> dict[str, str]:
    """
    Scan assistant messages and build a mapping of tool_use_id -> tool_name.

    This is needed because tool_result blocks only reference the tool_use_id,
    not the tool name.
    """
    id_to_name: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                uid = block.get("id")
                name = block.get("name")
                if uid and name:
                    id_to_name[uid] = name
            elif hasattr(block, "type") and block.type == "tool_use":
                uid = getattr(block, "id", None)
                name = getattr(block, "name", None)
                if uid and name:
                    id_to_name[uid] = name
    return id_to_name


def preprocess_messages(
    messages: list[dict[str, Any]],
    *,
    code_file_limit: int = DEFAULT_CODE_FILE_LIMIT,
    search_limit: int = DEFAULT_SEARCH_LIMIT,
    output_limit: int = DEFAULT_OUTPUT_LIMIT,
) -> list[dict[str, Any]]:
    """
    Preprocess a list of messages by truncating large tool results.

    Operates on Anthropic-format messages (list of content blocks).
    Returns a new list; original messages are not mutated.
    """
    id_to_name = build_tool_use_id_map(messages)
    logger.debug(f"Mapped {len(id_to_name)} tool use IDs to names")

    processed: list[dict[str, Any]] = []
    for msg in messages:
        processed_msg = msg.copy()
        content = msg.get("content")

        if isinstance(content, list):
            processed_content = []
            for block in content:
                if isinstance(block, dict):
                    block_copy = block.copy()
                    if block.get("type") == "tool_result":
                        tool_use_id = block.get("tool_use_id", "")
                        tool_name = id_to_name.get(tool_use_id, "unknown")
                        result_content = block.get("content", "")
                        if isinstance(result_content, str):
                            block_copy["content"] = truncate_tool_result(
                                result_content,
                                tool_name,
                                code_file_limit=code_file_limit,
                                search_limit=search_limit,
                                output_limit=output_limit,
                            )
                    processed_content.append(block_copy)
                else:
                    processed_content.append(block)
            processed_msg["content"] = processed_content

        processed.append(processed_msg)

    logger.debug(f"Preprocessing complete: {len(processed)} messages ready")
    return processed
