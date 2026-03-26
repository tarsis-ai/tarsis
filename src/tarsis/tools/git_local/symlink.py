"""Symlink creation handler - creates symbolic links in the repository."""

import logging
from typing import Any

from ...commit.message_generator import CommitContext, FileChange, generate_commit_message
from ...repository import FileOperationError, can_create_symlinks, create_symlink, safe_push
from ..base import BaseToolHandler, ToolCategory, ToolDefinition, ToolResponse

logger = logging.getLogger(__name__)


class CreateSymlinkHandler(BaseToolHandler):
    """
    Tool to create symbolic links in the repository.

    Symlinks are stored natively in git and work across platforms.
    """

    @property
    def name(self) -> str:
        return "create_symlink"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.GIT

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="""Create a symbolic link in the repository.

**What is a symlink:**
A symlink (symbolic link) is a file that points to another file or directory.
It's stored natively in git and works across all platforms when the repo is cloned.

**Platform Support:**
- ✅ Linux: Full native support
- ✅ macOS: Full native support
- ⚠️  Windows: Requires Developer Mode (Windows 10+) or admin privileges

**When to use:**
- Link configuration files to canonical locations
- Create shortcuts to frequently accessed files
- Maintain backwards compatibility when moving files
- Share common files across directories

**Important Notes:**
- The target path can be relative or absolute
- If using relative paths, they're relative to the symlink location
- Git stores symlinks as mode 120000
- On Windows without Developer Mode, this will fail with a clear error message

**Example:**
Create a symlink `config/settings.json` → `../shared/default-settings.json`

🤖 **AI-Powered Commit Messages**: Set `auto_generate_message: true` to automatically generate a conventional commit message. When enabled, `commit_message` can be omitted.""",
            input_schema={
                "type": "object",
                "properties": {
                    "link_path": {
                        "type": "string",
                        "description": "Path where symlink will be created (relative to repo root, e.g., 'config/link.txt')",
                    },
                    "target_path": {
                        "type": "string",
                        "description": "Path the symlink points to. Can be relative (e.g., '../target.txt') or absolute",
                    },
                    "commit_message": {
                        "type": "string",
                        "description": "Commit message. Optional if auto_generate_message is true. If omitted without auto-gen, defaults to 'Create symlink link_path → target_path'",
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
                "required": ["link_path", "target_path"],
            },
            category=self.category,
        )

    async def execute(self, input_data: dict[str, Any], context: Any) -> ToolResponse:
        """Execute symlink creation."""

        try:
            # 1. Extract parameters
            link_path = input_data["link_path"]
            target_path = input_data["target_path"]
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
                    # Create context for symlink creation
                    file_change = FileChange(
                        path=link_path,
                        change_type="create",
                        additions=1,  # Symlink is essentially one line
                        deletions=0,
                    )

                    commit_context = CommitContext(
                        file_changes=[file_change],
                        branch_name=getattr(context, "branch_name", None),
                        additional_context=f"Create symlink pointing to {target_path}",
                    )

                    logger.info(
                        f"Generating commit message for symlink: {link_path} → {target_path}"
                    )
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

            # 2. Check platform support first
            supported, error_msg = can_create_symlinks()
            if not supported:
                return self._error_response(
                    Exception(
                        f"Cannot create symlink: {error_msg}\n\n"
                        f"Symlink creation is not available on your system.\n"
                        f"Please enable the required features and try again."
                    )
                )

            # 3. Validate clone manager
            if not hasattr(context, "clone_manager") or not context.clone_manager:
                return self._error_response(
                    Exception(
                        "Clone manager not available. "
                        "Local git operations require CloneManager initialization."
                    )
                )

            # 4. Ensure repository is cloned
            branch = getattr(context, "branch_name", None)
            logger.info(f"Ensuring clone for symlink operation (branch: {branch})")

            repo_path = await context.clone_manager.ensure_clone(
                branch=branch,
                shallow=True,  # Shallow clone is fine for symlinks
            )

            # 5. Get GitPython Repo instance
            repo = context.clone_manager._repo
            if not repo:
                return self._error_response(Exception("Repository not available after clone"))

            # 6. Create symlink using helper function
            logger.info(f"Creating symlink {link_path} → {target_path}")
            commit_sha = await create_symlink(
                link_path=link_path,
                target_path=target_path,
                repo=repo,
                commit_message=commit_message,
            )

            # 7. Push if requested
            push_status = "committed locally (not pushed)"
            if auto_push and branch:
                try:
                    await safe_push(repo, branch)
                    push_status = "committed and pushed to remote"
                except FileOperationError as e:
                    return self._error_response(
                        Exception(
                            f"Symlink created and committed locally ({commit_sha[:8]}), "
                            f"but push failed: {e}\n\n"
                            f"The symlink is saved in the local repository."
                        )
                    )

            # 8. Build success message
            success_message = f"""✅ Symlink created successfully!

**Link:** `{link_path}`
**Target:** `{target_path}`
**Commit:** {commit_sha[:8]}
**Status:** {push_status}
**Git Mode:** 120000 (symlink)

The symlink is stored in git and will work correctly when others clone the repository."""

            return self._success_response(
                success_message,
                metadata={
                    "link_path": link_path,
                    "target_path": target_path,
                    "commit_sha": commit_sha,
                    "pushed": auto_push,
                    "git_mode": "120000",
                    "operation": "create_symlink",
                },
            )

        except FileOperationError as e:
            return self._error_response(Exception(f"Symlink creation failed: {e}"))
        except Exception as e:
            logger.exception("Unexpected error in create_symlink")
            return self._error_response(e)
