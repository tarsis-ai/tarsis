"""
File editing tools using SEARCH/REPLACE blocks.

These tools provide reliable file editing using diff-based SEARCH/REPLACE blocks
instead of full file replacement.
"""

import logging
from typing import Dict, Any
from pathlib import Path

from .base import BaseToolHandler, ToolDefinition, ToolResponse, ToolCategory
from .diff_editor import (
    construct_new_file_content,
    DiffParseError,
    SearchBlockNotFoundError
)
from ..utils.content_fixes import apply_model_content_fixes

logger = logging.getLogger(__name__)


class EditFileHandler(BaseToolHandler):
    """Tool to edit files using SEARCH/REPLACE blocks"""

    @property
    def name(self) -> str:
        return "edit_file"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.FILE

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Request to replace sections of content in an existing file using SEARCH/REPLACE blocks "
                "that define exact changes to specific parts of the file. This tool should be used when "
                "you need to make targeted changes to specific parts of a file."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to file relative to repository root (e.g., 'src/main.py')"
                    },
                    "diff_content": {
                        "type": "string",
                        "description": (
                            "One or more SEARCH/REPLACE blocks following this exact format:\n"
                            "```\n"
                            "------- SEARCH\n"
                            "[exact content to find]\n"
                            "=======\n"
                            "[new content to replace with]\n"
                            "+++++++ REPLACE\n"
                            "```\n"
                            "Critical rules:\n"
                            "1. SEARCH content must match the file section EXACTLY:\n"
                            "   * Match character-for-character including whitespace, indentation, line endings\n"
                            "   * Include all comments, docstrings, etc.\n"
                            "2. SEARCH/REPLACE blocks will ONLY replace the first match occurrence:\n"
                            "   * Include multiple unique SEARCH/REPLACE blocks if you need to make multiple changes\n"
                            "   * Include *just* enough lines in each SEARCH section to uniquely match each set of lines that need to change\n"
                            "   * When using multiple SEARCH/REPLACE blocks, list them in the order they appear in the file\n"
                            "3. Keep SEARCH/REPLACE blocks concise:\n"
                            "   * Break large SEARCH/REPLACE blocks into a series of smaller blocks that each change a small portion of the file\n"
                            "   * Include just the changing lines, and a few surrounding lines if needed for uniqueness\n"
                            "   * Do not include long runs of unchanging lines in SEARCH/REPLACE blocks\n"
                            "   * Each line must be complete. Never truncate lines mid-way through as this can cause matching failures\n"
                            "4. Special operations:\n"
                            "   * To move code: Use two SEARCH/REPLACE blocks (one to delete from original + one to insert at new location)\n"
                            "   * To delete code: Use empty REPLACE section"
                        )
                    },
                    "create_if_missing": {
                        "type": "boolean",
                        "description": "Create file if it doesn't exist (default: false)",
                        "default": False
                    }
                },
                "required": ["file_path", "diff_content"]
            },
            category=self.category
        )

    async def execute(self, input_data: Dict[str, Any], context: Any) -> ToolResponse:
        """Execute: Edit file with SEARCH/REPLACE blocks"""
        try:
            file_path = input_data["file_path"]
            diff_content = input_data["diff_content"]
            create_if_missing = input_data.get("create_if_missing", False)

            # Get repository path from context
            if not context or not hasattr(context, 'clone_manager') or not context.clone_manager:
                return self._error_response(
                    Exception("edit_file requires clone manager context")
                )

            # Ensure clone exists
            clone_path = await context.clone_manager.ensure_clone()
            full_path = Path(clone_path) / file_path

            # Check if file exists
            if not full_path.exists():
                if create_if_missing:
                    # For new file, use empty original content
                    original_content = ""
                    logger.info(f"Creating new file: {file_path}")
                else:
                    return self._error_response(
                        FileNotFoundError(
                            f"File not found: {file_path}. "
                            f"Set create_if_missing=true to create it."
                        )
                    )
            else:
                # Read original content
                original_content = full_path.read_text(encoding='utf-8', errors='replace')

            # Apply model-specific content fixes (e.g., Gemini HTML escaping)
            model_id = ""
            if hasattr(context, 'llm_provider') and hasattr(context.llm_provider, 'model_id'):
                model_id = context.llm_provider.model_id

            # Debug logging for Gemini issues
            if 'gemini' in model_id.lower():
                logger.debug(f"[GEMINI DEBUG] Raw diff_content (first 500 chars): {diff_content[:500]}")

            diff_content = apply_model_content_fixes(
                text=diff_content,
                model_id=model_id,
                file_path=file_path
            )

            # Debug logging after fixes
            if 'gemini' in model_id.lower():
                logger.debug(f"[GEMINI DEBUG] Fixed diff_content (first 500 chars): {diff_content[:500]}")

            # Apply SEARCH/REPLACE blocks
            try:
                new_content = construct_new_file_content(
                    diff_content=diff_content,
                    original_content=original_content,
                    is_final=True
                )
            except DiffParseError as e:
                return self._error_response(
                    Exception(
                        f"Invalid SEARCH/REPLACE format: {str(e)}\n\n"
                        f"Make sure you use the correct format:\n"
                        f"------- SEARCH\n"
                        f"[exact content]\n"
                        f"=======\n"
                        f"[replacement]\n"
                        f"+++++++ REPLACE"
                    )
                )
            except SearchBlockNotFoundError as e:
                return self._error_response(
                    Exception(
                        f"SEARCH block not found in file:\n{str(e)}\n\n"
                        f"Tips:\n"
                        f"1. Make sure SEARCH content exactly matches file content\n"
                        f"2. Read the file first to see current content\n"
                        f"3. Use search_code to find the exact text to replace\n"
                        f"4. Whitespace matters (but leading/trailing space is flexible)"
                    )
                )

            # Check if content actually changed
            content_changed = new_content != original_content

            # Write new content
            full_path.write_text(new_content, encoding='utf-8')

            # Calculate diff stats
            original_lines = original_content.split('\n') if original_content else []
            new_lines = new_content.split('\n')
            lines_added = len(new_lines) - len(original_lines)

            logger.info(
                f"Edited file: {file_path} "
                f"({len(original_lines)} → {len(new_lines)} lines, "
                f"{'+' if lines_added >= 0 else ''}{lines_added})"
            )

            result = f"""Successfully edited: {file_path}

Changes:
- Original: {len(original_lines)} lines
- New: {len(new_lines)} lines
- Diff: {'+' if lines_added >= 0 else ''}{lines_added} lines

The file has been updated. Use read_file to verify the changes."""

            return self._success_response(
                result,
                metadata={
                    "file_path": file_path,
                    "original_lines": len(original_lines),
                    "new_lines": len(new_lines),
                    "lines_added": lines_added,
                    "created": not full_path.existed() if hasattr(full_path, 'existed') else False,
                    "content_changed": content_changed
                }
            )

        except Exception as e:
            logger.error(f"Failed to edit file: {e}", exc_info=True)
            return self._error_response(e)
