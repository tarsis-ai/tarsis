"""GitHub branch tool handler."""

from typing import Any

from ..base import BaseToolHandler, ToolCategory, ToolDefinition, ToolResponse
from ._helpers import _get_github_client_from_context


class CreateBranchHandler(BaseToolHandler):
    """Tool to create a new Git branch"""

    @property
    def name(self) -> str:
        return "create_branch"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.GITHUB

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="Create a new branch for implementing the issue. The branch will be based on the default branch. If the branch already exists with no commits, it will be reused. If it has commits (from another user or previous work), you'll get an error and must use a different branch name.",
            input_schema={
                "type": "object",
                "properties": {
                    "branch_name": {
                        "type": "string",
                        "description": "Name for the new branch (e.g., 'feat/add-login-page')",
                    }
                },
                "required": ["branch_name"],
            },
            category=self.category,
        )

    async def execute(self, input_data: dict[str, Any], context: Any) -> ToolResponse:
        """Execute: Create a new branch"""
        github = _get_github_client_from_context(self)

        try:
            branch_name = input_data["branch_name"]

            # Get default branch SHA
            default_branch = await github.get_default_branch()
            base_sha = await github.get_branch_sha(default_branch)

            # Check if branch already exists
            try:
                existing_sha = await github.get_branch_sha(branch_name)

                # Branch exists - check if it's safe to reuse
                # Safe = branch points to the same commit as base (no new commits)
                if existing_sha == base_sha:
                    # Branch exists but has no commits beyond base - safe to reuse
                    return self._success_response(
                        f"Branch '{branch_name}' already exists and has no commits (reusing empty branch)",
                        metadata={
                            "branch_name": branch_name,
                            "base_branch": default_branch,
                            "already_existed": True,
                            "safe_to_reuse": True,
                        },
                    )
                else:
                    # Branch has diverged - NOT safe to reuse (might have someone else's work)
                    return self._error_response(
                        Exception(
                            f"Branch '{branch_name}' already exists and has commits. "
                            f"This branch may contain work from another user or a previous implementation. "
                            f"Please use a different branch name (e.g., '{branch_name}-v2') to avoid conflicts."
                        )
                    )
            except Exception:
                # Branch doesn't exist, proceed with creation
                pass

            # Create branch
            await github.create_branch(branch_name, base_sha)

            return self._success_response(
                f"Successfully created branch '{branch_name}' from '{default_branch}'",
                metadata={
                    "branch_name": branch_name,
                    "base_branch": default_branch,
                    "already_existed": False,
                },
            )

        except Exception as e:
            return self._error_response(e)
