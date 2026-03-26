"""
Application context for dependency injection.

Holds shared dependencies that are created once at startup and passed to
components that need them (tool handlers, etc.).
"""

from dataclasses import dataclass

from .github import GitHubClient, GitHubConfig


@dataclass
class AppContext:
    """Shared application-level dependencies."""

    github_client: GitHubClient
    github_config: GitHubConfig
    repo_owner: str
    repo_name: str
