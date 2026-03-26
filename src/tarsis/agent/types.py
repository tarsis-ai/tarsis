"""
Agent type definitions - Data classes and enums used across the agent module.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any


class TaskStatus(Enum):
    """Task execution status"""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"


@dataclass
class TaskConfig:
    """Configuration for a task execution"""

    issue_number: int
    repo_owner: str
    repo_name: str
    default_branch: str
    max_iterations: int = 25
    max_consecutive_mistakes: int = 3
    auto_approve: bool = False


@dataclass
class ToolUse:
    """Represents a tool use request from the LLM"""

    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ToolResult:
    """Represents the result of a tool execution"""

    tool_use_id: str
    content: Any
    is_error: bool = False
