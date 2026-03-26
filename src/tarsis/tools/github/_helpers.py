"""Shared helpers for GitHub tool handlers."""

from ...github import GitHubClient
from ..base import BaseToolHandler


def _get_github_client_from_context(handler: BaseToolHandler) -> GitHubClient:
    """Get the GitHub client from handler's app_context."""
    if handler.app_context is None:
        raise RuntimeError("app_context not set on tool handler; cannot access GitHub client")
    return handler.app_context.github_client
