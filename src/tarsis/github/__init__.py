"""
GitHub API integration for Tarsis.

Provides a clean interface for GitHub operations needed for issue implementation.
"""

from .client import (
    GitHubAPIError,
    GitHubClient,
    GitHubConfig,
    GitHubNotFoundError,
    IssueDetails,
    PullRequestDetails,
)

__all__ = [
    "GitHubAPIError",
    "GitHubClient",
    "GitHubConfig",
    "GitHubNotFoundError",
    "IssueDetails",
    "PullRequestDetails",
]
