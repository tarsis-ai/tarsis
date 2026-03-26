"""
Context tracking for agent task execution.

Tracks files accessed/modified, branch names, PR URLs, tool usage,
and validation state during task execution.
"""

import logging
from typing import Any

from ..llm.provider import Message

logger = logging.getLogger(__name__)


class ContextTracker:
    """Tracks execution context for an agent task."""

    def __init__(self) -> None:
        self.files_accessed: set[str] = set()
        self.files_modified: set[str] = set()
        self.branch_name: str | None = None
        self.pr_url: str | None = None
        self.tools_used_count: dict[str, int] = {}

        # Validation tracking
        self.validation_performed: bool = False
        self.validation_passed: bool = False
        self.last_validation_iteration: int | None = None

    def update_from_tool_result(self, tool_name: str, result: Any) -> None:
        """
        Update context based on tool execution results.

        Args:
            tool_name: Name of the tool that was executed
            result: ToolResponse from the tool execution
        """
        metadata = getattr(result, "metadata", None)
        if not metadata:
            return

        if tool_name == "create_branch" and "branch_name" in metadata:
            old_branch = self.branch_name
            self.branch_name = metadata["branch_name"]
            logger.info(
                f"Context updated: branch_name = '{self.branch_name}' (was: '{old_branch}')"
            )

        if tool_name == "modify_file" and "file_path" in metadata:
            file_path = metadata["file_path"]
            self.files_modified.add(file_path)
            logger.info(
                f"Context updated: added '{file_path}' to files_modified "
                f"(total: {len(self.files_modified)})"
            )

        if tool_name == "commit_changes":
            files = metadata.get("files") or metadata.get("files_modified")
            if files and isinstance(files, list):
                for file_path in files:
                    self.files_modified.add(file_path)
                logger.info(
                    f"Context updated: added {len(files)} files to files_modified "
                    f"(total: {len(self.files_modified)})"
                )

        if tool_name == "modify_files_local" and "files_modified" in metadata:
            files = metadata["files_modified"]
            if isinstance(files, list):
                for file_path in files:
                    self.files_modified.add(file_path)
                logger.info(
                    f"Context updated: added {len(files)} files to files_modified "
                    f"(total: {len(self.files_modified)})"
                )

        if tool_name == "create_pull_request" and "pr_url" in metadata:
            self.pr_url = metadata["pr_url"]
            logger.info(f"Context updated: pr_url = '{self.pr_url}'")

        if tool_name == "read_file" and "file_path" in metadata:
            file_path = metadata["file_path"]
            self.files_accessed.add(file_path)
            logger.debug(f"Context updated: added '{file_path}' to files_accessed")

    def record_tool_use(self, tool_name: str) -> None:
        """Increment the usage count for a tool."""
        self.tools_used_count[tool_name] = self.tools_used_count.get(tool_name, 0) + 1

    def format_tools_used(self, conversation_history: list[Message]) -> str:
        """Format tool usage counts for reflection context."""
        tool_counts: dict[str, int] = {}

        for msg in conversation_history:
            if hasattr(msg, "content") and isinstance(msg.content, list):
                for block in msg.content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        name = block.get("name", "unknown")
                        tool_counts[name] = tool_counts.get(name, 0) + 1

        if not tool_counts:
            return "No tools used yet"

        formatted = []
        for name, count in sorted(tool_counts.items(), key=lambda x: x[1], reverse=True):
            formatted.append(f"{name}: {count} times")
        return "\n".join(formatted)

    @staticmethod
    def get_recent_errors(conversation_history: list[Message]) -> list[str]:
        """Extract recent errors from conversation history for reflection."""
        errors = []
        for msg in conversation_history[-10:]:
            content_str = str(msg.content).lower()
            if any(
                keyword in content_str
                for keyword in ["error", "failed", "exception", "traceback"]
            ):
                error_snippet = str(msg.content)[:200]
                errors.append(error_snippet)
        return errors if errors else ["No specific error messages captured"]

    def reset(self) -> None:
        """Reset all tracking state (used between trials)."""
        self.files_accessed = set()
        self.files_modified = set()
        self.branch_name = None
        self.pr_url = None
        self.validation_performed = False
        self.validation_passed = False
        self.last_validation_iteration = None
