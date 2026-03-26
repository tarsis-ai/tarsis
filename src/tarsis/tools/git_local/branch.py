"""Branch creation handler - creates branches via local git operations."""

import asyncio
import logging
from typing import Any

from ..base import BaseToolHandler, ToolCategory, ToolDefinition, ToolResponse

logger = logging.getLogger(__name__)


class CreateBranchLocalHandler(BaseToolHandler):
    """
    Tool to create a new branch via local git operations.

    Creates branches locally using git checkout -b, which is much faster than
    the GitHub API and works offline.
    """

    @property
    def name(self) -> str:
        return "create_branch_local"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.GIT

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="""Create a new branch via local git operations.

**Advantages over GitHub API:**
- ⚡ Faster (no network calls)
- 🔌 Works offline
- 🔄 More reliable (no rate limits)
- 🎯 Direct git operations

**How it works:**
1. Ensures repository is cloned locally
2. Creates branch from specified base (or current HEAD)
3. Optionally pushes branch to remote

**When to use:**
- Creating feature branches for implementation
- Creating hotfix branches
- Any branch creation that doesn't require immediate GitHub visibility
- Batch operations where speed matters

**Branch naming:**
- Use descriptive names (e.g., 'feature/add-auth', 'fix/memory-leak')
- Avoid special characters except dash and underscore
- Branch names are case-sensitive

**Example:**
Create branch 'feature/new-api' from 'main' and push to remote.""",
            input_schema={
                "type": "object",
                "properties": {
                    "branch_name": {
                        "type": "string",
                        "description": "Name of the branch to create (e.g., 'feature/add-login', 'fix/bug-123')",
                    },
                    "base_ref": {
                        "type": "string",
                        "description": "Base branch or commit SHA to create from (default: current HEAD). Examples: 'main', 'develop', or a commit SHA",
                    },
                    "push_to_remote": {
                        "type": "boolean",
                        "description": "Whether to push the new branch to remote after creation (default: false)",
                        "default": False,
                    },
                    "force": {
                        "type": "boolean",
                        "description": "If true and branch exists, reset it to base_ref. If false and branch exists, return error (default: false)",
                        "default": False,
                    },
                },
                "required": ["branch_name"],
            },
            category=self.category,
        )

    async def execute(self, input_data: dict[str, Any], context: Any) -> ToolResponse:
        """Execute local branch creation."""

        try:
            # 1. Extract parameters
            branch_name = input_data["branch_name"]
            base_ref = input_data.get("base_ref")
            push_to_remote = input_data.get("push_to_remote", False)
            force = input_data.get("force", False)

            # Validate branch name
            if not branch_name or not branch_name.strip():
                return self._error_response(Exception("branch_name cannot be empty"))

            branch_name = branch_name.strip()

            # 2. Validate clone manager
            if not hasattr(context, "clone_manager") or not context.clone_manager:
                return self._error_response(
                    Exception(
                        "Clone manager not available. "
                        "Local git operations require CloneManager initialization."
                    )
                )

            # 3. Ensure repository is cloned
            logger.info("Ensuring clone for branch creation")
            repo_path = await context.clone_manager.ensure_clone(shallow=False)

            # 4. Get GitPython Repo instance
            repo = context.clone_manager._repo
            if not repo:
                return self._error_response(Exception("Repository not available after clone"))

            # 5. Check if branch already exists
            branch_exists = False
            try:
                # Check local branches
                existing_branches = [ref.name for ref in repo.heads]
                branch_exists = branch_name in existing_branches
            except Exception as e:
                logger.warning(f"Failed to check existing branches: {e}")

            if branch_exists and not force:
                return self._error_response(
                    Exception(
                        f"Branch '{branch_name}' already exists locally. "
                        f"Use force=true to reset it to the base reference, "
                        f"or choose a different branch name."
                    )
                )

            # 6. Checkout base reference if specified
            if base_ref:
                logger.info(f"Checking out base reference: {base_ref}")
                try:
                    loop = asyncio.get_event_loop()
                    await loop.run_in_executor(None, repo.git.checkout, base_ref)
                except Exception as e:
                    return self._error_response(
                        Exception(
                            f"Failed to checkout base reference '{base_ref}': {e}. "
                            f"Ensure the reference exists in the repository."
                        )
                    )

            # 7. Get the current commit SHA (will be the base of new branch)
            base_commit_sha = repo.head.commit.hexsha

            # 8. Create or reset branch
            logger.info(f"Creating branch '{branch_name}' from {base_commit_sha[:8]}")
            try:
                loop = asyncio.get_event_loop()
                if branch_exists and force:
                    # Reset existing branch to base
                    await loop.run_in_executor(
                        None,
                        repo.git.checkout,
                        "-B",  # Create or reset branch
                        branch_name,
                    )
                    action = "reset"
                else:
                    # Create new branch
                    await loop.run_in_executor(None, repo.git.checkout, "-b", branch_name)
                    action = "created"
            except Exception as e:
                return self._error_response(Exception(f"Failed to create branch: {e}"))

            # Update clone manager's current branch tracker
            context.clone_manager._current_branch = branch_name

            # 9. Push to remote if requested
            push_status = "local only (not pushed)"
            if push_to_remote:
                try:
                    logger.info(f"Pushing branch '{branch_name}' to remote")
                    loop = asyncio.get_event_loop()
                    await loop.run_in_executor(
                        None, lambda: repo.git.push("origin", branch_name, "--set-upstream")
                    )
                    push_status = "pushed to remote"
                except Exception as e:
                    return self._error_response(
                        Exception(
                            f"Branch '{branch_name}' created locally but push failed: {e}\n\n"
                            f"The branch exists in your local repository at {base_commit_sha[:8]}. "
                            f"You can push it manually later with: git push origin {branch_name}"
                        )
                    )

            # 10. Build success message
            success_message = f"""✅ Branch {action} successfully!

**Branch:** `{branch_name}`
**Base commit:** {base_commit_sha[:8]}
**Status:** {push_status}

You can now use this branch for your changes."""

            if base_ref:
                success_message += f"\n**Created from:** `{base_ref}`"

            return self._success_response(
                success_message,
                metadata={
                    "branch_name": branch_name,
                    "base_commit": base_commit_sha,
                    "base_ref": base_ref,
                    "pushed": push_to_remote,
                    "action": action,
                    "operation": "create_branch_local",
                },
            )

        except Exception as e:
            logger.exception("Unexpected error in create_branch_local")
            return self._error_response(e)
