"""
Model-specific content fixes.

Some LLMs (especially Gemini) have quirks that require post-processing of generated content.
This module provides fixes to ensure tool inputs work correctly.
"""


def remove_invalid_chars(text: str) -> str:
    """
    Remove invalid characters (like the replacement character �) from a string.

    Some models may generate invalid UTF-8 characters that cause issues.
    This removes the Unicode replacement character U+FFFD.

    Args:
        text: Text potentially containing invalid characters

    Returns:
        Text with invalid characters removed
    """
    return text.replace("\ufffd", "")


def fix_model_html_escaping(text: str) -> str:
    """
    Fix HTML entity escaping that some models (Gemini) incorrectly add.

    Problem: Gemini sometimes escapes special characters in generated content:
    - &lt; instead of <
    - &gt; instead of >
    - &quot; instead of "
    - &amp; instead of &
    - &apos; instead of '
    - &#39; instead of '
    - &#x27; instead of '

    This causes SEARCH blocks to fail to match file content since the actual
    file contains unescaped characters.

    Args:
        text: Text potentially containing HTML entities

    Returns:
        Text with HTML entities replaced with actual characters
    """
    # Order matters: decode &amp; last to avoid double-decoding
    return (
        text.replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&quot;", '"')
        .replace("&apos;", "'")
        .replace("&#39;", "'")  # Decimal entity for apostrophe
        .replace("&#x27;", "'")  # Hex entity for apostrophe
        .replace("&amp;", "&")  # Must be last to avoid double-decoding
    )


def unescape_model_content(content: str) -> str:
    """
    Unescape content that models sometimes double-escape.

    Some models (Gemini, Ollama/local models) double-escape special characters
    in function call arguments and file content. This function reverses that.
    """
    if not isinstance(content, str):
        return content

    return (
        content.replace("\\n", "\n")
        .replace("\\'", "'")
        .replace('\\"', '"')
        .replace("\\r", "\r")
        .replace("\\t", "\t")
    )


def remove_markdown_artifacts(content: str) -> str:
    """
    Remove markdown code block markers that models sometimes add.

    Models may wrap content in ```language or ``` markers.
    This is common in file content or SEARCH/REPLACE blocks.
    """
    if not isinstance(content, str):
        return content

    # Remove leading code block marker
    if content.startswith("```"):
        lines = content.split("\n")
        # Remove first line (```language or just ```)
        content = "\n".join(lines[1:])

    # Remove trailing code block marker
    if content.endswith("```"):
        lines = content.split("\n")
        # Remove last line (```)
        content = "\n".join(lines[:-1])

    return content.strip()


def apply_model_content_fixes(text: str, model_id: str = "", file_path: str = "") -> str:
    """
    Apply model-specific fixes to content.

    Different models have different quirks. This function applies appropriate
    fixes based on the model being used.

    Args:
        text: Content to fix
        model_id: Model identifier (e.g., "gemini-2.5-flash", "claude-3-5-sonnet")
        file_path: Path to file being edited (some fixes are file-type specific)

    Returns:
        Fixed content
    """
    # Claude doesn't have HTML escaping issues - skip fixes
    if "claude" in model_id.lower():
        return text

    # Don't fix XML/HTML files - they use these entities legitimately
    # But always remove invalid characters
    uses_escaped_characters = file_path.lower().endswith((".xml", ".html", ".htm", ".svg"))

    processed = text

    # Apply HTML escaping fixes for non-XML/HTML files
    if not uses_escaped_characters:
        processed = fix_model_html_escaping(processed)

    processed = remove_invalid_chars(processed)

    return processed
