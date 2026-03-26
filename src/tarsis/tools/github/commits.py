"""GitHub commit tool handler."""

import logging
from typing import Any

from ...commit.grouping import (
    CommitGrouper,
    DependencyAwareGrouping,
    SizeBasedGrouping,
    TypeBasedGrouping,
    should_use_multi_commit,
)
from ...commit.message_generator import CommitContext, FileChange, generate_commit_message
from ...github import GitHubClient
from ..base import BaseToolHandler, ToolCategory, ToolDefinition, ToolResponse
from ._helpers import _get_github_client_from_context

logger = logging.getLogger(__name__)


class CommitChangesHandler(BaseToolHandler):
    """Tool to commit multiple file changes atomically"""

    @property
    def name(self) -> str:
        return "commit_changes"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.GITHUB

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="""Commit multiple file changes (create/update/delete) atomically. Supports both single-commit and multi-commit modes.

**Single-commit mode** (default): All changes in one commit
**Multi-commit mode**: Intelligently groups changes into logical commits by type (feat/fix/test/docs)

💡 **Reminder**: After committing changes, use `run_validation` to check for errors before creating a pull request.

🤖 **AI-Powered Commit Messages**: Set `auto_generate_message: true` to automatically generate conventional commit messages.

📦 **Multi-commit Grouping**: Set `multi_commit: true` for large changesets (>5 files). Groups changes into logical commits:
- Separate commits for tests, docs, CI changes
- Ordered by dependencies (build → refactor → feat/fix → test → docs)
- Falls back to single commit when grouping adds no value""",
            input_schema={
                "type": "object",
                "properties": {
                    "branch": {
                        "type": "string",
                        "description": "Branch to commit to (must already exist)",
                    },
                    "commit_message": {
                        "type": "string",
                        "description": "Commit message (required for single-commit, optional for multi-commit with auto_generate_message)",
                    },
                    "files": {
                        "type": "array",
                        "description": "List of file changes to commit",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {
                                    "type": "string",
                                    "description": "File path relative to repository root",
                                },
                                "content": {
                                    "type": "string",
                                    "description": "Complete file content (required for create/update, omit for delete)",
                                },
                                "operation": {
                                    "type": "string",
                                    "enum": ["create", "update", "delete"],
                                    "description": "Operation: 'create' (new file), 'update' (modify existing), 'delete' (remove file)",
                                },
                            },
                            "required": ["path", "operation"],
                        },
                        "minItems": 1,
                    },
                    "auto_generate_message": {
                        "type": "boolean",
                        "description": "If true, automatically generate conventional commit message(s) using AI. Default: false",
                        "default": False,
                    },
                    "multi_commit": {
                        "type": "boolean",
                        "description": "If true, group changes into multiple logical commits. Recommended for >5 files. Default: false",
                        "default": False,
                    },
                    "max_commits": {
                        "type": "integer",
                        "description": "Maximum commits to create in multi-commit mode. Default: 5",
                        "default": 5,
                    },
                },
                "required": ["branch", "files"],
            },
            category=self.category,
        )

    async def execute(self, input_data: dict[str, Any], context: Any) -> ToolResponse:
        """Execute: Commit multiple file changes (single or multi-commit mode)"""
        github = _get_github_client_from_context(self)

        try:
            branch = input_data["branch"]
            commit_message = input_data.get("commit_message", "")
            files = input_data["files"]
            auto_generate = input_data.get("auto_generate_message", False)
            multi_commit = input_data.get("multi_commit", False)
            max_commits = input_data.get("max_commits", 5)

            # Validate at least one file
            if not files:
                return self._error_response(Exception("At least one file change is required"))

            # Multi-commit mode: Group changes into logical commits
            if multi_commit:
                return await self._multi_commit_flow(
                    github, branch, files, auto_generate, max_commits, context
                )

            # Single-commit mode (existing logic)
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
                    # Create file changes context
                    file_changes = []
                    for file_info in files:
                        path = file_info["path"]
                        operation = file_info["operation"]
                        content = file_info.get("content", "")

                        file_change = FileChange(
                            path=path,
                            change_type=operation,
                            additions=len(content.split("\n")) if content else 0,
                            deletions=0,
                            diff_snippet=None,
                        )
                        file_changes.append(file_change)

                    commit_context = CommitContext(file_changes=file_changes, branch_name=branch)

                    # Generate message
                    logger.info(f"Generating commit message for {len(files)} file(s)")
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

            # Build tree changes
            tree_changes = []
            file_summaries = []

            for file_change in files:
                path = file_change["path"]
                operation = file_change["operation"]
                content = file_change.get("content")

                if operation in ["create", "update"]:
                    if content is None:
                        return self._error_response(
                            Exception(
                                f"File '{path}': content is required for {operation} operation"
                            )
                        )

                    # Create blob for file content
                    blob_sha = await github.create_blob(content)

                    tree_changes.append(
                        {
                            "path": path,
                            "mode": "100644",  # Regular file
                            "type": "blob",
                            "sha": blob_sha,
                        }
                    )

                    file_summaries.append(f"  - {operation.upper()}: {path} ({len(content)} bytes)")

                elif operation == "delete":
                    # Delete: set sha to null
                    tree_changes.append(
                        {
                            "path": path,
                            "mode": "100644",
                            "type": "blob",
                            "sha": None,  # Null SHA means delete
                        }
                    )

                    file_summaries.append(f"  - DELETE: {path}")

                else:
                    return self._error_response(
                        Exception(f"Invalid operation '{operation}' for file '{path}'")
                    )

            # Create tree with all changes
            new_tree_sha = await github.create_tree(base_tree_sha, tree_changes)

            # Create commit
            new_commit_sha = await github.create_commit(
                tree_sha=new_tree_sha, parent_sha=branch_sha, message=commit_message
            )

            # Update branch ref
            await github.update_branch_ref(branch, new_commit_sha)

            # Build success message
            result = f"Committed {len(files)} file(s) to branch '{branch}'\n"
            result += f"Commit: {new_commit_sha[:8]}\n"
            result += f"Message: {commit_message}\n\n"
            result += "Files:\n"
            result += "\n".join(file_summaries)
            result += "\n\n💡 **Next step**: Run `run_validation` to check for errors before creating a pull request."

            return self._success_response(
                result,
                metadata={
                    "branch": branch,
                    "commit_sha": new_commit_sha,
                    "file_count": len(files),
                    "files": [f["path"] for f in files],
                },
            )

        except Exception as e:
            return self._error_response(e)

    async def _multi_commit_flow(
        self,
        github: GitHubClient,
        branch: str,
        files: list[dict[str, Any]],
        auto_generate: bool,
        max_commits: int,
        context: Any,
    ) -> ToolResponse:
        """
        Execute multi-commit flow with intelligent grouping.

        Groups file changes into logical commits based on type, dependencies, and size.
        Falls back to single commit when grouping adds no value.

        Args:
            github: GitHub client instance
            branch: Target branch name
            files: List of file changes (path, content, operation)
            auto_generate: Whether to auto-generate commit messages
            max_commits: Maximum number of commits to create
            context: Agent context (for LLM provider access)

        Returns:
            ToolResponse with commit details or error
        """
        try:
            # 1. Convert input files to FileChange objects
            file_changes = []
            for file_info in files:
                path = file_info["path"]
                operation = file_info["operation"]
                content = file_info.get("content", "")

                file_change = FileChange(
                    path=path,
                    change_type=operation,
                    additions=len(content.split("\n")) if content else 0,
                    deletions=0,
                    diff_snippet=None,
                )
                file_changes.append(file_change)

            # 2. Check if multi-commit is beneficial
            if not should_use_multi_commit(file_changes, min_files=5):
                logger.info("Multi-commit adds no value, falling back to single commit")
                # Fall back to single commit by calling parent logic
                single_files = files
                single_message = ""
                if auto_generate:
                    # Generate single commit message
                    llm_provider = getattr(context, "llm_provider", None)
                    if llm_provider:
                        commit_context = CommitContext(
                            file_changes=file_changes, branch_name=branch
                        )
                        generated = await generate_commit_message(
                            context=commit_context, llm_provider=llm_provider, temperature=0.3
                        )
                        single_message = generated.message

                # Re-route to single commit logic
                input_data = {
                    "branch": branch,
                    "files": single_files,
                    "commit_message": single_message,
                    "auto_generate_message": auto_generate,
                    "multi_commit": False,
                }
                return await self.execute(input_data, context)

            # 3. Validate LLM provider for auto-generation
            if not auto_generate:
                return self._error_response(
                    Exception(
                        "Multi-commit mode requires auto_generate_message=true. "
                        "Commit messages for each group must be generated automatically."
                    )
                )

            llm_provider = getattr(context, "llm_provider", None)
            if not llm_provider:
                return self._error_response(
                    Exception(
                        "AI commit message generation requires LLM provider. "
                        "Cannot use multi-commit mode without LLM access."
                    )
                )

            # 4. Group files using strategies
            logger.info(
                f"Grouping {len(file_changes)} files into logical commits (max: {max_commits})"
            )
            grouper = CommitGrouper(
                grouping_strategy=TypeBasedGrouping(min_files_per_group=2, merge_threshold=2),
                refinement_strategies=[
                    DependencyAwareGrouping(),
                    SizeBasedGrouping(max_files=15, max_loc=500),
                ],
                max_groups=max_commits,
            )

            commit_groups = grouper.group_and_order(file_changes)
            logger.info(f"Created {len(commit_groups)} commit groups")

            # 5. If only 1 group resulted, fall back to single commit
            if len(commit_groups) == 1:
                logger.info("Grouping resulted in 1 group, using single commit")
                input_data = {"branch": branch, "files": files, "auto_generate_message": True}
                return await self.execute(input_data, context)

            # 6. Get current branch SHA
            try:
                current_sha = await github.get_branch_sha(branch)
            except Exception:
                return self._error_response(
                    Exception(
                        f"Branch '{branch}' not found. Create it first using create_branch tool."
                    )
                )

            # 7. Create commits sequentially
            commit_shas = []
            commit_summaries = []

            for group_index, group in enumerate(commit_groups):
                logger.info(
                    f"Creating commit {group_index + 1}/{len(commit_groups)}: {group.commit_type.value} ({group.file_count} files)"
                )

                # 7a. Generate commit message for this group
                commit_context = CommitContext(
                    file_changes=group.files,
                    branch_name=branch,
                    additional_context=f"Part {group_index + 1} of {len(commit_groups)}: {group.commit_type.value} changes",
                )

                try:
                    generated = await generate_commit_message(
                        context=commit_context, llm_provider=llm_provider, temperature=0.3
                    )
                    message = generated.message

                    # Add footer to indicate multi-commit sequence
                    message += f"\n\n---\nCommit {group_index + 1} of {len(commit_groups)} ({group.commit_type.value})"

                except Exception as e:
                    logger.error(
                        f"Failed to generate commit message for group {group_index + 1}: {e}"
                    )
                    # Use fallback message
                    message = f"{group.commit_type.value}: {group.description_hint or 'update files'}\n\nCommit {group_index + 1} of {len(commit_groups)}"

                # 7b. Get current tree
                tree_data = await github.get_git_tree(current_sha, recursive=False)
                base_tree_sha = tree_data["sha"]

                # 7c. Build tree changes for this group
                tree_changes = []
                for file_change in group.files:
                    # Find original file info from input
                    original_file = next((f for f in files if f["path"] == file_change.path), None)
                    if not original_file:
                        logger.warning(f"File {file_change.path} not found in original input")
                        continue

                    path = original_file["path"]
                    operation = original_file["operation"]
                    content = original_file.get("content")

                    if operation in ["create", "update"]:
                        if content is None:
                            logger.error(
                                f"File '{path}': content is required for {operation} operation"
                            )
                            continue

                        # Create blob
                        blob_sha = await github.create_blob(content)

                        tree_changes.append(
                            {"path": path, "mode": "100644", "type": "blob", "sha": blob_sha}
                        )

                    elif operation == "delete":
                        tree_changes.append(
                            {
                                "path": path,
                                "mode": "100644",
                                "type": "blob",
                                "sha": None,  # Null SHA means delete
                            }
                        )

                # 7d. Create tree and commit
                new_tree_sha = await github.create_tree(base_tree_sha, tree_changes)
                new_commit_sha = await github.create_commit(
                    tree_sha=new_tree_sha, parent_sha=current_sha, message=message
                )

                # 7e. Update branch ref to point to new commit
                await github.update_branch_ref(branch, new_commit_sha)

                # 7f. Update current SHA for next iteration
                current_sha = new_commit_sha
                commit_shas.append(new_commit_sha)

                # 7g. Build summary for this commit
                commit_summaries.append(
                    {
                        "sha": new_commit_sha[:8],
                        "message": message.split("\n")[0],  # First line only
                        "type": group.commit_type.value,
                        "files": len(group.files),
                        "file_paths": [f.path for f in group.files],
                        "loc": group.total_loc,
                    }
                )

                logger.info(f"Created commit {new_commit_sha[:8]}: {message.split(chr(10))[0]}")

            # 8. Build success message
            result = f"✅ Created {len(commit_shas)} commits with intelligent grouping on branch '{branch}'\\n\\n"
            result += "**Commits Created:**\\n"

            for i, summary in enumerate(commit_summaries, 1):
                result += f"\\n{i}. **{summary['sha']}** ({summary['type']})\\n"
                result += f"   {summary['message']}\\n"
                result += f"   Files: {summary['files']}, LOC: {summary['loc']}\\n"
                result += f"   Changed: {', '.join(summary['file_paths'][:3])}"
                if len(summary["file_paths"]) > 3:
                    result += f" (+{len(summary['file_paths']) - 3} more)"
                result += "\\n"

            result += "\\n💡 **Next step**: Run `run_validation` to check for errors before creating a pull request."

            return self._success_response(
                result,
                metadata={
                    "branch": branch,
                    "commit_count": len(commit_shas),
                    "commit_shas": commit_shas,
                    "commits": commit_summaries,
                    "total_files": len(files),
                    "multi_commit": True,
                },
            )

        except Exception as e:
            logger.error(f"Multi-commit operation failed: {e}")
            return self._error_response(Exception(f"Multi-commit operation failed: {e}"))
