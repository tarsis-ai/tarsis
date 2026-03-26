"""Git diff handler - retrieves diffs via local git operations."""

import asyncio
import logging
from typing import Any

from ..base import BaseToolHandler, ToolCategory, ToolDefinition, ToolResponse

logger = logging.getLogger(__name__)


class GetDiffLocalHandler(BaseToolHandler):
    """
    Tool to get git diff via local git operations.

    Shows differences between commits, branches, or the working directory,
    useful for code review and understanding changes.
    """

    @property
    def name(self) -> str:
        return "get_diff_local"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.GIT

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="""Get git diff via local git operations.

**Diff modes:**
1. **Between two refs** - Compare any two commits/branches/tags
   - Set both `ref1` and `ref2` (e.g., 'main' and 'feature-branch')
2. **Working directory vs HEAD** - Show unstaged changes
   - Leave both `ref1` and `ref2` empty
3. **Staged changes** - Show what would be committed
   - Set `staged=true`
4. **Single ref vs working directory** - Changes since a commit
   - Set only `ref1`

**When to use:**
- Review changes before committing
- Compare branches before merging
- Understand what changed between commits
- Verify modifications during implementation
- Generate patches for review

**Output format:**
- Unified diff format (standard git diff)
- Shows file paths, line numbers, additions (+), deletions (-)
- Color-coded in supported terminals

**Examples:**
- Compare branches: `ref1="main"`, `ref2="feature-x"`
- Show unstaged changes: (no parameters)
- Show staged changes: `staged=true`
- Changes since commit: `ref1="abc123"`""",
            input_schema={
                "type": "object",
                "properties": {
                    "ref1": {
                        "type": "string",
                        "description": "First reference (branch, commit, tag). If only ref1 provided, compares ref1 to working directory",
                    },
                    "ref2": {
                        "type": "string",
                        "description": "Second reference (branch, commit, tag). Compares ref1 to ref2",
                    },
                    "staged": {
                        "type": "boolean",
                        "description": "If true, show staged changes only (git diff --staged). Ignores ref1/ref2 (default: false)",
                        "default": False,
                    },
                    "paths": {
                        "type": "array",
                        "description": "Optional list of file paths to limit diff to specific files",
                        "items": {"type": "string"},
                    },
                    "context_lines": {
                        "type": "integer",
                        "description": "Number of context lines to show around changes (default: 3)",
                        "default": 3,
                    },
                },
                "required": [],
            },
            category=self.category,
        )

    async def execute(self, input_data: dict[str, Any], context: Any) -> ToolResponse:
        """Execute git diff operation."""

        try:
            # 1. Extract parameters
            ref1 = input_data.get("ref1")
            ref2 = input_data.get("ref2")
            staged = input_data.get("staged", False)
            paths = input_data.get("paths", [])
            context_lines = input_data.get("context_lines", 3)

            # 2. Validate clone manager
            if not hasattr(context, "clone_manager") or not context.clone_manager:
                return self._error_response(
                    Exception(
                        "Clone manager not available. "
                        "Local git operations require CloneManager initialization."
                    )
                )

            # 3. Ensure repository is cloned
            logger.info("Ensuring clone for diff operation")
            repo_path = await context.clone_manager.ensure_clone(shallow=False)

            # 4. Get GitPython Repo instance
            repo = context.clone_manager._repo
            if not repo:
                return self._error_response(Exception("Repository not available after clone"))

            # 5. Build diff command
            diff_args = [f"-U{context_lines}"]

            if staged:
                # Staged changes
                diff_args.append("--staged")
                diff_description = "staged changes"
            elif ref1 and ref2:
                # Between two refs
                diff_args.append(f"{ref1}..{ref2}")
                diff_description = f"{ref1} → {ref2}"
            elif ref1:
                # Single ref vs working directory
                diff_args.append(ref1)
                diff_description = f"{ref1} → working directory"
            else:
                # Working directory vs HEAD (unstaged changes)
                diff_description = "unstaged changes (working directory vs HEAD)"

            # Add paths if specified
            if paths:
                diff_args.append("--")
                diff_args.extend(paths)

            # 6. Execute diff
            logger.info(f"Getting diff: {diff_description}")
            try:
                loop = asyncio.get_event_loop()
                diff_output = await loop.run_in_executor(None, lambda: repo.git.diff(*diff_args))
            except Exception as e:
                return self._error_response(Exception(f"Failed to get diff: {e}"))

            # 7. Handle empty diff
            if not diff_output or diff_output.strip() == "":
                return self._success_response(
                    f"No differences found for: {diff_description}",
                    metadata={
                        "diff": "",
                        "ref1": ref1,
                        "ref2": ref2,
                        "staged": staged,
                        "has_changes": False,
                        "operation": "get_diff_local",
                    },
                )

            # 8. Build success message with diff
            # Truncate very large diffs for display
            max_display_lines = 500
            diff_lines = diff_output.split("\n")
            truncated = len(diff_lines) > max_display_lines

            if truncated:
                display_diff = "\n".join(diff_lines[:max_display_lines])
                display_diff += f"\n\n... (truncated {len(diff_lines) - max_display_lines} lines)"
            else:
                display_diff = diff_output

            success_message = f"""✅ Diff retrieved successfully!

**Comparing:** {diff_description}
**Context lines:** {context_lines}
**Total lines:** {len(diff_lines)}

**Diff:**
```diff
{display_diff}
```"""

            return self._success_response(
                success_message,
                metadata={
                    "diff": diff_output,  # Full diff in metadata
                    "ref1": ref1,
                    "ref2": ref2,
                    "staged": staged,
                    "paths": paths,
                    "line_count": len(diff_lines),
                    "truncated": truncated,
                    "has_changes": True,
                    "operation": "get_diff_local",
                },
            )

        except Exception as e:
            logger.exception("Unexpected error in get_diff_local")
            return self._error_response(e)
