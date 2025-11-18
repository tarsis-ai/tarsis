"""
Diff editor for SEARCH/REPLACE block-based file editing.

This module implements a reliable diff-based editing system using SEARCH/REPLACE blocks.

Format:
------- SEARCH
[exact content to find]
=======
[replacement content]
+++++++ REPLACE

Features:
- Three-tier matching strategy (exact, line-trimmed, block-anchor)
- Handles out-of-order replacements
- Clear error messages when search blocks don't match
"""

import re
import logging
from typing import List, Tuple, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Block markers
SEARCH_BLOCK_START = re.compile(r'^[-]{3,}\s*SEARCH>?$', re.IGNORECASE)
SEARCH_BLOCK_END = re.compile(r'^[=]{3,}$')
REPLACE_BLOCK_END = re.compile(r'^[+]{3,}\s*REPLACE>?$', re.IGNORECASE)


@dataclass
class SearchReplaceBlock:
    """Represents a single SEARCH/REPLACE block"""
    search_content: str
    replace_content: str
    search_start_index: int = -1
    search_end_index: int = -1


class DiffParseError(Exception):
    """Raised when diff content cannot be parsed"""
    pass


class SearchBlockNotFoundError(Exception):
    """Raised when a SEARCH block doesn't match the original content"""
    def __init__(self, search_content: str, message: str = None):
        self.search_content = search_content
        super().__init__(message or f"SEARCH block not found in file:\n{search_content}")


def parse_diff_blocks(diff_content: str, is_final: bool = True) -> List[SearchReplaceBlock]:
    """
    Parse SEARCH/REPLACE blocks from diff content.

    Args:
        diff_content: The diff content containing SEARCH/REPLACE blocks
        is_final: Whether this is the final content (no partial streaming)

    Returns:
        List of SearchReplaceBlock objects

    Raises:
        DiffParseError: If the diff format is invalid
    """
    blocks = []
    lines = diff_content.split('\n')

    # Remove partial markers at end if not final
    if not is_final and lines:
        # Check if last line looks like a partial marker
        if lines[-1] and not (
            SEARCH_BLOCK_START.match(lines[-1]) or
            SEARCH_BLOCK_END.match(lines[-1]) or
            REPLACE_BLOCK_END.match(lines[-1])
        ):
            if lines[-1].startswith(('-', '=', '+')):
                lines.pop()

    current_search = ""
    current_replace = ""
    in_search = False
    in_replace = False

    for i, line in enumerate(lines):
        # Check for SEARCH block start
        if SEARCH_BLOCK_START.match(line):
            # If we were already building a block, that's an error
            if in_search or in_replace:
                raise DiffParseError(
                    f"Unexpected SEARCH marker at line {i+1}. "
                    f"Previous block was not completed."
                )

            in_search = True
            current_search = ""
            current_replace = ""
            continue

        # Check for SEARCH block end (start of REPLACE)
        if SEARCH_BLOCK_END.match(line):
            if not in_search:
                raise DiffParseError(
                    f"Unexpected === marker at line {i+1}. "
                    f"No matching SEARCH block."
                )

            in_search = False
            in_replace = True
            continue

        # Check for REPLACE block end
        if REPLACE_BLOCK_END.match(line):
            if not in_replace:
                raise DiffParseError(
                    f"Unexpected REPLACE marker at line {i+1}. "
                    f"No matching === marker."
                )

            # Complete the block
            # Remove trailing newline from search/replace content
            if current_search.endswith('\n'):
                current_search = current_search[:-1]
            if current_replace.endswith('\n'):
                current_replace = current_replace[:-1]

            blocks.append(SearchReplaceBlock(
                search_content=current_search,
                replace_content=current_replace
            ))

            in_search = False
            in_replace = False
            current_search = ""
            current_replace = ""
            continue

        # Accumulate content
        if in_search:
            current_search += line + '\n'
        elif in_replace:
            current_replace += line + '\n'

    # Check for incomplete blocks (only error if is_final)
    if is_final:
        if in_search:
            raise DiffParseError(
                "Incomplete SEARCH block: missing === marker"
            )
        if in_replace:
            raise DiffParseError(
                "Incomplete REPLACE block: missing +++ REPLACE marker"
            )

    return blocks


def find_exact_match(original: str, search: str, start_index: int = 0) -> Optional[Tuple[int, int]]:
    """
    Find exact character-for-character match.

    Returns:
        Tuple of (start_index, end_index) or None if not found
    """
    index = original.find(search, start_index)
    if index != -1:
        return (index, index + len(search))
    return None


def find_line_trimmed_match(original: str, search: str, start_index: int = 0) -> Optional[Tuple[int, int]]:
    """
    Find match by comparing lines with trimmed whitespace.

    This is more forgiving than exact match - it ignores leading/trailing
    whitespace on each line.

    Returns:
        Tuple of (start_index, end_index) or None if not found
    """
    orig_lines = original.split('\n')
    search_lines = [line for line in search.split('\n') if line]  # Remove empty trailing

    if not search_lines:
        return None

    # Find starting line number in original
    start_line_num = 0
    current_index = 0
    while current_index < start_index and start_line_num < len(orig_lines):
        current_index += len(orig_lines[start_line_num]) + 1  # +1 for newline
        start_line_num += 1

    # Try to match from each position
    for i in range(start_line_num, len(orig_lines) - len(search_lines) + 1):
        matches = True

        for j in range(len(search_lines)):
            if orig_lines[i + j].strip() != search_lines[j].strip():
                matches = False
                break

        if matches:
            # Calculate character positions
            match_start = sum(len(orig_lines[k]) + 1 for k in range(i))
            match_end = sum(len(orig_lines[k]) + 1 for k in range(i + len(search_lines)))
            return (match_start, match_end)

    return None


def find_block_anchor_match(original: str, search: str, start_index: int = 0) -> Optional[Tuple[int, int]]:
    """
    Find match using first and last line as anchors.

    This is the most forgiving strategy - it only checks that the first
    and last lines match (with trimmed whitespace).
    Only used for blocks with 3+ lines.

    Returns:
        Tuple of (start_index, end_index) or None if not found
    """
    search_lines = [line for line in search.split('\n') if line]

    # Only use this strategy for blocks with 3+ lines
    if len(search_lines) < 3:
        return None

    orig_lines = original.split('\n')
    first_line = search_lines[0].strip()
    last_line = search_lines[-1].strip()

    # Find starting line number
    start_line_num = 0
    current_index = 0
    while current_index < start_index and start_line_num < len(orig_lines):
        current_index += len(orig_lines[start_line_num]) + 1
        start_line_num += 1

    # Try to match from each position
    for i in range(start_line_num, len(orig_lines)):
        if orig_lines[i].strip() != first_line:
            continue

        # Found first line match, look for last line
        for j in range(i + len(search_lines) - 1, min(i + len(search_lines) + 5, len(orig_lines))):
            if orig_lines[j].strip() == last_line:
                # Found both anchors
                match_start = sum(len(orig_lines[k]) + 1 for k in range(i))
                match_end = sum(len(orig_lines[k]) + 1 for k in range(j + 1))

                logger.warning(
                    f"Using block-anchor fallback match (first/last line only). "
                    f"Lines {i+1}-{j+1} matched."
                )
                return (match_start, match_end)

    return None


def apply_search_replace_blocks(
    original_content: str,
    blocks: List[SearchReplaceBlock],
    is_final: bool = True
) -> str:
    """
    Apply SEARCH/REPLACE blocks to original content using three-tier matching.

    Matching strategy (in order):
    1. Exact match - character-for-character
    2. Line-trimmed match - ignores leading/trailing whitespace per line
    3. Block-anchor match - matches first and last line only (3+ line blocks)

    Args:
        original_content: The original file content
        blocks: List of SearchReplaceBlock objects
        is_final: Whether this is the final application (no partial streaming)

    Returns:
        The modified content

    Raises:
        SearchBlockNotFoundError: If a search block cannot be matched
    """
    result = ""
    last_processed_index = 0

    for block in blocks:
        # Debug: Check if SEARCH and REPLACE are identical (would result in +0 changes)
        if block.search_content == block.replace_content:
            logger.warning(
                f"SEARCH and REPLACE blocks are identical! This will result in no changes. "
                f"SEARCH content (first 200 chars): {block.search_content[:200]}"
            )

        # Empty search = new file or full replacement
        if not block.search_content:
            if len(original_content) == 0:
                block.search_start_index = 0
                block.search_end_index = 0
            else:
                block.search_start_index = 0
                block.search_end_index = len(original_content)
        else:
            # Try exact match first
            match = find_exact_match(original_content, block.search_content, last_processed_index)

            # Try line-trimmed fallback
            if match is None:
                match = find_line_trimmed_match(original_content, block.search_content, last_processed_index)
                if match:
                    logger.info("Using line-trimmed fallback match (whitespace-insensitive)")

            # Try block-anchor fallback for larger blocks
            if match is None:
                match = find_block_anchor_match(original_content, block.search_content, last_processed_index)

            # No match found - error
            if match is None:
                # Show a preview of what was being searched for
                search_preview = block.search_content[:200]
                if len(block.search_content) > 200:
                    search_preview += "..."

                raise SearchBlockNotFoundError(
                    block.search_content,
                    f"SEARCH block does not match file content:\n{search_preview}\n\n"
                    f"Tried:\n"
                    f"1. Exact match - no match found\n"
                    f"2. Line-trimmed match (ignores whitespace) - no match found\n"
                    f"3. Block-anchor match (first/last line) - no match found\n\n"
                    f"**Common causes:**\n"
                    f"- File was truncated (large files shown partially in read_file)\n"
                    f"- Whitespace/indentation doesn't match exactly\n"
                    f"- Content has changed since you last read it\n\n"
                    f"**RECOMMENDED FIX:**\n"
                    f"1. Use `search_code` to find the code you want to change\n"
                    f"   Example: search_code(query=\"your search pattern\")\n"
                    f"2. The search result will show exact line numbers and content\n"
                    f"3. Copy the EXACT content from search_code into your SEARCH block\n"
                    f"4. Pay careful attention to indentation and whitespace\n\n"
                    f"Do NOT re-read the file with read_file - use search_code instead!"
                )

            block.search_start_index, block.search_end_index = match

        # Add content before this match
        result += original_content[last_processed_index:block.search_start_index]

        # Add replacement content
        result += block.replace_content

        # Update last processed index
        last_processed_index = block.search_end_index

    # Add remaining content
    if is_final:
        result += original_content[last_processed_index:]

    return result


def construct_new_file_content(
    diff_content: str,
    original_content: str,
    is_final: bool = True
) -> str:
    """
    Main entry point: construct new file content from SEARCH/REPLACE blocks.

    Args:
        diff_content: The diff content containing SEARCH/REPLACE blocks
        original_content: The original file content
        is_final: Whether this is the final content (no partial streaming)

    Returns:
        The modified file content

    Raises:
        DiffParseError: If the diff format is invalid
        SearchBlockNotFoundError: If a search block cannot be matched
    """
    blocks = parse_diff_blocks(diff_content, is_final)

    if not blocks:
        raise DiffParseError("No SEARCH/REPLACE blocks found in diff content")

    return apply_search_replace_blocks(original_content, blocks, is_final)
