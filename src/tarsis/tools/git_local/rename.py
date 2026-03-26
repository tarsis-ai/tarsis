"""Rename file handler - renames/moves files while preserving git history."""

import logging
from typing import Any

from ...commit.message_generator import CommitContext, FileChange, generate_commit_message
from ...repository import FileOperationError, rename_file, safe_push
from ..base import BaseToolHandler, ToolCategory, ToolDefinition, ToolResponse

logger = logging.getLogger(__name__)


class RenameFileHandler(BaseToolHandler):
    """
    Tool to rename or move files while preserving git history.

    Uses 'git mv' to ensure git blame, log --follow, and history work correctly
    across renames. This is far superior to delete+create which loses all history.
    """

    @property
    def name(self) -> str:
        return "rename_file"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.GIT

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="""Rename or move a file while preserving complete git history.

**Why use this instead of delete+create:**
- Preserves file history: `git log --follow` works across the rename
- Maintains git blame: authorship information preserved
- Git recognizes as rename, not separate delete+add
- Much better for code archaeology and blame tracking

**Requirements:**
- Requires local repository clone (handled automatically)
- Works on all platforms

**When to use:**
- Refactoring code organization
- Moving files to different directories
- Renaming files for clarity

**Example:**
Rename src/old_name.py to src/new_name.py with full history preservation.

🤖 **AI-Powered Commit Messages**: Set `auto_generate_message: true` to automatically generate a conventional commit message. When enabled, `commit_message` can be omitted.""",
            input_schema={
                "type": "object",
                "properties": {
                    "old_path": {
                        "type": "string",
                        "description": "Current file path relative to repo root (e.g., 'src/old.py')",
                    },
                    "new_path": {
                        "type": "string",
                        "description": "New file path relative to repo root (e.g., 'src/new.py')",
                    },
                    "commit_message": {
                        "type": "string",
                        "description": "Commit message. Optional if auto_generate_message is true. If omitted without auto-gen, defaults to 'Rename old_path to new_path'",
                    },
                    "auto_push": {
                        "type": "boolean",
                        "description": "Whether to automatically push changes to remote (default: true)",
                        "default": True,
                    },
                    "auto_generate_message": {
                        "type": "boolean",
                        "description": "If true, automatically generate a conventional commit message using AI. Default: false",
                        "default": False,
                    },
                },
                "required": ["old_path", "new_path"],
            },
            category=self.category,
        )

    async def execute(self, input_data: dict[str, Any], context: Any) -> ToolResponse:
        """Execute file rename operation."""

        try:
            # 1. Extract parameters
            old_path = input_data["old_path"]
            new_path = input_data["new_path"]
            commit_message = input_data.get("commit_message", "")
            auto_push = input_data.get("auto_push", True)
            auto_generate = input_data.get("auto_generate_message", False)

            # Generate commit message if requested
            if auto_generate and (not commit_message or commit_message.strip() == ""):
                llm_provider = getattr(context, "llm_provider", None)
                if not llm_provider:
                    return self._error_response(
                        Exception(
                            "AI commit message generation requires LLM provider. "
                            "Cannot auto-generate without LLM access."
                        )
                    )

                try:
                    # Create context for rename operation
                    file_change = FileChange(
                        path=new_path,
                        change_type="rename",
                        old_path=old_path,
                        additions=0,
                        deletions=0,
                    )

                    commit_context = CommitContext(
                        file_changes=[file_change],
                        branch_name=getattr(context, "branch_name", None),
                    )

                    logger.info(f"Generating commit message for rename: {old_path} → {new_path}")
                    generated = await generate_commit_message(
                        context=commit_context, llm_provider=llm_provider, temperature=0.3
                    )

                    commit_message = generated.message
                    logger.info(f"Generated commit message: {commit_message.split(chr(10))[0]}")

                except Exception as e:
                    logger.error(f"Failed to generate commit message: {e}")
                    return self._error_response(
                        Exception(f"Failed to generate commit message: {e}")
                    )

            # 2. Validate clone manager availability
            if not hasattr(context, "clone_manager") or not context.clone_manager:
                return self._error_response(
                    Exception(
                        "Clone manager not available. "
                        "Local git operations require CloneManager initialization."
                    )
                )

            # 3. Ensure repository is cloned
            # Note: Need full clone (not shallow) for complete git history
            branch = getattr(context, "branch_name", None)
            logger.info(f"Ensuring clone for rename operation (branch: {branch})")

            repo_path = await context.clone_manager.ensure_clone(
                branch=branch,
                shallow=False,  # Full clone needed for git mv history
            )

            # 4. Get GitPython Repo instance
            repo = context.clone_manager._repo
            if not repo:
                return self._error_response(Exception("Repository not available after clone"))

            # 5. Perform rename using helper function
            logger.info(f"Renaming {old_path} → {new_path}")
            commit_sha = await rename_file(
                old_path=old_path, new_path=new_path, repo=repo, commit_message=commit_message
            )

            # 6. Push if requested
            push_status = "committed locally (not pushed)"
            if auto_push and branch:
                try:
                    await safe_push(repo, branch)
                    push_status = "committed and pushed to remote"
                except FileOperationError as e:
                    # Commit succeeded but push failed
                    return self._error_response(
                        Exception(
                            f"File renamed and committed locally ({commit_sha[:8]}), "
                            f"but push failed: {e}\n\n"
                            f"The rename is saved in the local repository. "
                            f"You may need to resolve conflicts manually."
                        )
                    )

            # 7. Build success message
            success_message = f"""✅ File renamed successfully!

**Operation:** `{old_path}` → `{new_path}`
**Commit:** {commit_sha[:8]}
**Status:** {push_status}
**Git History:** Fully preserved

You can verify the rename preserved history with:
- `git log --follow {new_path}` - see complete file history across rename
- `git blame {new_path}` - see original authorship information"""

            return self._success_response(
                success_message,
                metadata={
                    "old_path": old_path,
                    "new_path": new_path,
                    "commit_sha": commit_sha,
                    "pushed": auto_push,
                    "history_preserved": True,
                    "operation": "rename",
                },
            )

        except FileOperationError as e:
            return self._error_response(Exception(f"Rename operation failed: {e}"))
        except Exception as e:
            logger.exception("Unexpected error in rename_file")
            return self._error_response(e)
