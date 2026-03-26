"""
Tools module - Provides all tool handlers for the agent.
"""

from .base import BaseToolHandler, IToolHandler, ToolCategory, ToolDefinition, ToolResponse
from .discovery_tools import DiscoverRelevantFilesHandler
from .edit_tools import EditFileHandler
from .executor import ToolExecutor
from .file_tools import (
    GetRepositoryOverviewHandler,
    ListFilesHandler,
    ReadFileHandler,
    SearchFilesHandler,
)
from .git_local import (
    CreateBranchLocalHandler,
    CreateSymlinkHandler,
    GetBranchesLocalHandler,
    GetDiffLocalHandler,
    ModifyFilesLocalHandler,
    RenameFileHandler,
)
from .github import (
    CommitChangesHandler,
    CreateBranchHandler,
    CreatePullRequestHandler,
    ModifyFileHandler,
    PostCommentHandler,
    ReadIssueHandler,
)
from .search_tools import FindSymbolHandler, GrepPatternHandler, SearchCodeHandler
from .task_tools import AskFollowupQuestionHandler, AttemptCompletionHandler, CreatePlanHandler
from .validation_tools import RunValidationHandler


def create_default_tool_executor(app_context=None) -> ToolExecutor:
    """
    Create a ToolExecutor with all default tools registered.

    Args:
        app_context: Shared AppContext with GitHub client and config.

    Returns:
        ToolExecutor with all standard tools
    """
    executor = ToolExecutor()

    # Register GitHub tools
    executor.register(ReadIssueHandler(app_context=app_context))
    executor.register(CreateBranchHandler(app_context=app_context))
    executor.register(ModifyFileHandler(app_context=app_context))
    executor.register(CommitChangesHandler(app_context=app_context))
    executor.register(CreatePullRequestHandler(app_context=app_context))
    executor.register(PostCommentHandler(app_context=app_context))

    # Register file tools
    executor.register(ReadFileHandler(app_context=app_context))
    executor.register(ListFilesHandler(app_context=app_context))
    executor.register(SearchFilesHandler(app_context=app_context))
    executor.register(GetRepositoryOverviewHandler(app_context=app_context))

    # Register file editing tools (SEARCH/REPLACE blocks)
    executor.register(EditFileHandler())

    # Register code search tools
    executor.register(SearchCodeHandler())
    executor.register(FindSymbolHandler())
    executor.register(GrepPatternHandler())

    # Register discovery tools
    executor.register(DiscoverRelevantFilesHandler())

    # Register task tools
    executor.register(AttemptCompletionHandler())
    # NOTE: ask_followup_question is disabled for webhook-based execution
    # It's designed for interactive CLI sessions where a user can respond
    # In webhook mode, the agent just loops infinitely waiting for answers that never come
    # ask_followup_handler = AskFollowupQuestionHandler()
    # executor.register(ask_followup_handler)
    executor.register(CreatePlanHandler())

    # Register validation tools (no user interaction in webhook mode)
    executor.register(RunValidationHandler(ask_followup_handler=None))

    # Register local git operation tools
    executor.register(RenameFileHandler())
    executor.register(CreateSymlinkHandler())
    executor.register(ModifyFilesLocalHandler())
    executor.register(CreateBranchLocalHandler())
    executor.register(GetBranchesLocalHandler())
    executor.register(GetDiffLocalHandler())

    return executor


__all__ = [
    # Base classes
    "IToolHandler",
    "BaseToolHandler",
    "ToolDefinition",
    "ToolResponse",
    "ToolCategory",
    # Executor
    "ToolExecutor",
    "create_default_tool_executor",
    # GitHub tools
    "ReadIssueHandler",
    "CreateBranchHandler",
    "ModifyFileHandler",
    "CommitChangesHandler",
    "CreatePullRequestHandler",
    "PostCommentHandler",
    # File tools
    "ReadFileHandler",
    "ListFilesHandler",
    "SearchFilesHandler",
    "GetRepositoryOverviewHandler",
    # File editing tools
    "EditFileHandler",
    # Code search tools
    "SearchCodeHandler",
    "FindSymbolHandler",
    "GrepPatternHandler",
    # Discovery tools
    "DiscoverRelevantFilesHandler",
    # Task tools
    "AttemptCompletionHandler",
    "AskFollowupQuestionHandler",
    "CreatePlanHandler",
    # Validation tools
    "RunValidationHandler",
    # Local git tools
    "RenameFileHandler",
    "CreateSymlinkHandler",
    "ModifyFilesLocalHandler",
    "CreateBranchLocalHandler",
    "GetBranchesLocalHandler",
    "GetDiffLocalHandler",
]
