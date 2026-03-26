"""Branch listing handler - lists and inspects branches via local git operations."""

import logging
from typing import Any

from ..base import BaseToolHandler, ToolCategory, ToolDefinition, ToolResponse

logger = logging.getLogger(__name__)


class GetBranchesLocalHandler(BaseToolHandler):
    """
    Tool to list and inspect branches via local git operations.

    Provides information about local and remote branches, including the current
    active branch and tracking information.
    """

    @property
    def name(self) -> str:
        return "get_branches_local"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.GIT

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="""List and inspect branches via local git operations.

**Information provided:**
- 📍 Current active branch
- 📋 All local branches
- 🌐 Remote branches (from origin)
- 🔗 Tracking relationships between local and remote branches
- 📊 Latest commit SHA for each branch

**When to use:**
- Verify which branch you're currently on
- List available branches before switching
- Check if a branch exists before creating
- Understand branch tracking relationships
- Inspect branch state before operations

**Advantages over GitHub API:**
- ⚡ Faster (no network calls for local branches)
- 📦 Shows both local and remote branches in one call
- 🎯 Includes tracking information

**Example:**
Check which branch you're on and what other branches are available.""",
            input_schema={
                "type": "object",
                "properties": {
                    "include_remote": {
                        "type": "boolean",
                        "description": "Whether to include remote branches from origin (default: true)",
                        "default": True,
                    }
                },
                "required": [],
            },
            category=self.category,
        )

    async def execute(self, input_data: dict[str, Any], context: Any) -> ToolResponse:
        """Execute branch listing."""

        try:
            # 1. Extract parameters
            include_remote = input_data.get("include_remote", True)

            # 2. Validate clone manager
            if not hasattr(context, "clone_manager") or not context.clone_manager:
                return self._error_response(
                    Exception(
                        "Clone manager not available. "
                        "Local git operations require CloneManager initialization."
                    )
                )

            # 3. Ensure repository is cloned
            logger.info("Ensuring clone for branch inspection")
            repo_path = await context.clone_manager.ensure_clone(shallow=False)

            # 4. Get GitPython Repo instance
            repo = context.clone_manager._repo
            if not repo:
                return self._error_response(Exception("Repository not available after clone"))

            # 5. Get current branch
            try:
                current_branch = repo.active_branch.name
            except Exception as e:
                # Might be in detached HEAD state
                current_branch = f"(detached at {repo.head.commit.hexsha[:8]})"
                logger.warning(f"Not on a branch: {e}")

            # 6. Get local branches
            local_branches = []
            for head in repo.heads:
                branch_info = {
                    "name": head.name,
                    "commit": head.commit.hexsha,
                    "is_current": head.name == current_branch,
                }

                # Add tracking information if available
                try:
                    tracking = head.tracking_branch()
                    if tracking:
                        branch_info["tracking"] = tracking.name
                except Exception:
                    pass

                local_branches.append(branch_info)

            # 7. Get remote branches if requested
            remote_branches = []
            if include_remote:
                try:
                    for ref in repo.remotes.origin.refs:
                        # Skip HEAD reference
                        if ref.name == "origin/HEAD":
                            continue
                        remote_branches.append({"name": ref.name, "commit": ref.commit.hexsha})
                except Exception as e:
                    logger.warning(f"Failed to get remote branches: {e}")

            # 8. Build success message
            success_message = f"""✅ Branch information retrieved!

**Current branch:** `{current_branch}`

**Local branches:** ({len(local_branches)} total)"""

            for branch in local_branches:
                marker = " ← current" if branch.get("is_current") else ""
                tracking_info = f" → tracks {branch['tracking']}" if branch.get("tracking") else ""
                success_message += (
                    f"\n- `{branch['name']}` @ {branch['commit'][:8]}{tracking_info}{marker}"
                )

            if include_remote and remote_branches:
                success_message += f"\n\n**Remote branches:** ({len(remote_branches)} total)"
                for branch in remote_branches[:10]:  # Limit to first 10 for readability
                    success_message += f"\n- `{branch['name']}` @ {branch['commit'][:8]}"
                if len(remote_branches) > 10:
                    success_message += f"\n- ... and {len(remote_branches) - 10} more"

            return self._success_response(
                success_message,
                metadata={
                    "current_branch": current_branch,
                    "local_branches": local_branches,
                    "remote_branches": remote_branches if include_remote else [],
                    "operation": "get_branches_local",
                },
            )

        except Exception as e:
            logger.exception("Unexpected error in get_branches_local")
            return self._error_response(e)
