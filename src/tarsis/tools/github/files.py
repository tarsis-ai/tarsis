"""GitHub file modification tool handler."""

import logging
from typing import Any

from ...commit.message_generator import CommitContext, FileChange, generate_commit_message
from ..base import BaseToolHandler, ToolCategory, ToolDefinition, ToolResponse
from ._helpers import _get_github_client_from_context

logger = logging.getLogger(__name__)


class ModifyFileHandler(BaseToolHandler):
    """Tool to create or update a file and commit it to a branch"""

    @property
    def name(self) -> str:
        return "modify_file"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.GITHUB

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="""Create or update a single file on a branch and commit the change. Use this to implement code changes, create new files, or update existing ones.

💡 **Reminder**: After modifying files, use `run_validation` to check for errors before creating a pull request.

🤖 **AI-Powered Commit Messages**: Set `auto_generate_message: true` to automatically generate a conventional commit message based on the file changes. When enabled, `commit_message` can be omitted or empty.""",
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file relative to repository root (e.g., 'src/main.py')",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete file content (not a diff - the full file)",
                    },
                    "branch": {
                        "type": "string",
                        "description": "Branch to commit to (must already exist)",
                    },
                    "commit_message": {
                        "type": "string",
                        "description": "Commit message describing the change. Optional if auto_generate_message is true.",
                    },
                    "operation": {
                        "type": "string",
                        "enum": ["create", "update", "auto"],
                        "description": "Operation type: 'create' (file must not exist), 'update' (file must exist), 'auto' (detect automatically). Default: auto",
                        "default": "auto",
                    },
                    "auto_generate_message": {
                        "type": "boolean",
                        "description": "If true, automatically generate a conventional commit message using AI. When enabled, commit_message can be omitted. Default: false",
                        "default": False,
                    },
                },
                "required": ["file_path", "content", "branch"],
            },
            category=self.category,
        )

    async def execute(self, input_data: dict[str, Any], context: Any) -> ToolResponse:
        """Execute: Modify a file and commit"""
        github = _get_github_client_from_context(self)

        try:
            file_path = input_data["file_path"]
            content = input_data["content"]
            branch = input_data["branch"]
            commit_message = input_data.get("commit_message", "")
            operation = input_data.get("operation", "auto")
            auto_generate = input_data.get("auto_generate_message", False)

            # Generate commit message if requested
            if auto_generate and (not commit_message or commit_message.strip() == ""):
                # Check if we have LLM provider in context
                llm_provider = getattr(context, "llm_provider", None)
                if not llm_provider:
                    return self._error_response(
                        Exception(
                            "AI commit message generation requires LLM provider. "
                            "Cannot auto-generate without LLM access."
                        )
                    )

                try:
                    # Determine operation type first for better message generation
                    branch_sha = await github.get_branch_sha(branch)
                    file_exists = await github.get_file_content(file_path, ref=branch) is not None
                    actual_operation = "update" if file_exists else "create"

                    # Create file change context
                    file_change = FileChange(
                        path=file_path,
                        change_type=actual_operation,
                        additions=len(content.split("\n")),
                        deletions=0,
                        diff_snippet=None,
                    )

                    commit_context = CommitContext(file_changes=[file_change], branch_name=branch)

                    # Generate message
                    logger.info(f"Generating commit message for {file_path} ({actual_operation})")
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

            # Validate commit message is present
            if not commit_message or commit_message.strip() == "":
                return self._error_response(
                    Exception(
                        "commit_message is required. Either provide a message or set auto_generate_message=true."
                    )
                )

            # Get branch HEAD
            try:
                branch_sha = await github.get_branch_sha(branch)
            except Exception:
                return self._error_response(
                    Exception(
                        f"Branch '{branch}' not found. Create it first using create_branch tool."
                    )
                )

            # Get current tree
            tree_data = await github.get_git_tree(branch_sha, recursive=False)
            base_tree_sha = tree_data["sha"]

            # Check if file exists (for operation validation)
            file_exists = await github.get_file_content(file_path, ref=branch) is not None

            # Validate operation
            if operation == "create" and file_exists:
                return self._error_response(
                    Exception(
                        f"File '{file_path}' already exists on branch '{branch}'. Use operation='update' or 'auto'."
                    )
                )
            elif operation == "update" and not file_exists:
                return self._error_response(
                    Exception(
                        f"File '{file_path}' does not exist on branch '{branch}'. Use operation='create' or 'auto'."
                    )
                )

            # Determine actual operation
            actual_operation = "update" if file_exists else "create"

            # Create blob for file content
            blob_sha = await github.create_blob(content)

            # Create tree with the file change
            file_changes = [
                {
                    "path": file_path,
                    "mode": "100644",  # Regular file
                    "type": "blob",
                    "sha": blob_sha,
                }
            ]

            new_tree_sha = await github.create_tree(base_tree_sha, file_changes)

            # Create commit
            new_commit_sha = await github.create_commit(
                tree_sha=new_tree_sha, parent_sha=branch_sha, message=commit_message
            )

            # Update branch ref
            await github.update_branch_ref(branch, new_commit_sha)

            # Build success message
            action = "Created" if actual_operation == "create" else "Updated"
            result = f"{action} file '{file_path}' on branch '{branch}'\n"
            result += f"Commit: {new_commit_sha[:8]}\n"
            result += f"Message: {commit_message}\n\n"
            result += "💡 **Next step**: Run `run_validation` to check for errors before creating a pull request."

            return self._success_response(
                result,
                metadata={
                    "file_path": file_path,
                    "branch": branch,
                    "commit_sha": new_commit_sha,
                    "operation": actual_operation,
                    "file_size": len(content),
                },
            )

        except Exception as e:
            return self._error_response(e)
