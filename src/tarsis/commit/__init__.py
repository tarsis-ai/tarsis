"""
Commit message generation and validation module.

Provides conventional commits support with AI-powered message generation,
validation, and formatting utilities.

**Key Features:**
- Conventional Commits specification compliance
- AI-powered commit message generation
- Comprehensive message validation
- Support for multiple commit types and scopes

**Main Components:**
- **conventional**: Conventional commits format and parsing
- **validator**: Message validation and linting
- **message_generator**: AI-powered message generation
"""

from .conventional import (
    CommitType,
    ConventionalCommit,
    detect_commit_type_from_content,
    detect_commit_type_from_files,
    detect_scope_from_files,
    format_conventional_commit,
    is_valid_description,
    parse_conventional_commit,
)
from .message_generator import (
    CommitContext,
    FileChange,
    GeneratedCommitMessage,
    extract_changes_from_git_status,
    generate_commit_message,
    generate_with_retry,
)
from .validator import (
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
    get_commit_type,
    is_conventional_commit,
    suggest_improvements,
    validate_commit_message,
)

__all__ = [
    # Conventional commits
    "CommitType",
    "ConventionalCommit",
    "detect_commit_type_from_files",
    "detect_commit_type_from_content",
    "detect_scope_from_files",
    "parse_conventional_commit",
    "format_conventional_commit",
    "is_valid_description",
    # Validation
    "ValidationSeverity",
    "ValidationIssue",
    "ValidationResult",
    "validate_commit_message",
    "suggest_improvements",
    "is_conventional_commit",
    "get_commit_type",
    # Message generation
    "FileChange",
    "CommitContext",
    "GeneratedCommitMessage",
    "generate_commit_message",
    "generate_with_retry",
    "extract_changes_from_git_status",
]
