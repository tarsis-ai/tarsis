"""
File operation tool handlers.

These tools allow the agent to work with files in the repository.
"""

import os
import logging
from typing import Dict, Any, Optional
from pathlib import Path
from .base import BaseToolHandler, ToolDefinition, ToolResponse, ToolCategory
from ..github import GitHubClient, GitHubConfig
from ..repository import RepositoryScanner, FileCategory, Language

logger = logging.getLogger(__name__)

MAX_FILE_SIZE_BYTES = 256000  # 0.25MB - prevents context overflow with large files
GEMINI_FILE_SIZE_BYTES = 256000  # 256KB for Gemini models

# Global GitHub client instance
_github_client: Optional[GitHubClient] = None

# Global Repository scanner instance
_repo_scanner: Optional[RepositoryScanner] = None


def _get_file_size_limit(context: Any = None) -> int:
    """
    Get the appropriate file size limit based on the LLM provider.

    Gemini 3.0 Pro has a 1M token context window, same limit as other providers.
    (Note: Older Gemini models used 15KB limit, updated for Gemini 3.0 Pro)

    Args:
        context: AgentTask context containing llm_provider

    Returns:
        File size limit in bytes (256KB for all providers)
    """
    # Check if we're using Gemini provider
    if context and hasattr(context, 'llm_provider'):
        provider = context.llm_provider
        # Check if it's a Gemini provider by looking at the model ID
        if hasattr(provider, 'model_id') and provider.model_id and 'gemini' in provider.model_id.lower():
            logger.debug(f"Using Gemini file size limit: {GEMINI_FILE_SIZE_BYTES} bytes (256KB)")
            return GEMINI_FILE_SIZE_BYTES

    # Default limit for other providers (Claude, GPT-4, Ollama, etc.)
    return MAX_FILE_SIZE_BYTES


def _get_github_client(context: Any = None) -> GitHubClient:
    """
    Get or create the GitHub client instance.

    In evaluation mode, uses repository info from context instead of environment variables.
    """
    global _github_client

    # In evaluation mode, create a new client for the evaluation repository
    if context and hasattr(context, 'config') and context.config.evaluation_mode:
        config = GitHubConfig(
            token=os.getenv("GITHUB_TOKEN", ""),
            repo_owner=context.config.repo_owner,
            repo_name=context.config.repo_name
        )
        return GitHubClient(config)

    # Normal mode: use cached client with env vars
    if _github_client is None:
        config = GitHubConfig(
            token=os.getenv("GITHUB_TOKEN", ""),
            repo_owner=os.getenv("GITHUB_REPO_OWNER", ""),
            repo_name=os.getenv("GITHUB_REPO_NAME", "")
        )
        _github_client = GitHubClient(config)

    return _github_client


def _get_repo_scanner() -> RepositoryScanner:
    """Get or create the repository scanner instance."""
    global _repo_scanner

    if _repo_scanner is None:
        github = _get_github_client()
        _repo_scanner = RepositoryScanner(github)

    return _repo_scanner


class ReadFileHandler(BaseToolHandler):
    """Tool to read file contents from the repository"""

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.FILE

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="Read the contents of a file from the repository. Use this to understand existing code before making changes.",
            input_schema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file relative to repository root (e.g., 'src/main.py')"
                    },
                    "branch": {
                        "type": "string",
                        "description": "Branch to read from (defaults to default branch)",
                        "default": "main"
                    }
                },
                "required": ["file_path"]
            },
            category=self.category
        )

    async def execute(self, input_data: Dict[str, Any], context: Any) -> ToolResponse:
        """Execute: Read a file"""
        file_path = input_data["file_path"]

        # PREVENT RE-READING TRUNCATED FILES: Block if this file was previously truncated
        if context and hasattr(context, 'files_truncated') and file_path in context.files_truncated:
            logger.warning(f"🚫 Blocking read_file for {file_path} - file was previously truncated")
            return self._success_response(
                f"🚫 **BLOCKED**: You previously read `{file_path}` and it was TRUNCATED.\n\n"
                f"**You CANNOT use read_file for this file** - it will always be truncated and unusable for edits.\n\n"
                f"**YOU MUST use one of these tools instead:**\n\n"
                f"1. **search_code(query=\"your search pattern\")** - RECOMMENDED\n"
                f"   - Shows exact line numbers and surrounding context\n"
                f"   - Perfect for finding specific code to edit\n"
                f"   - Example: search_code(query=\"def my_function\")\n\n"
                f"2. **grep_pattern(pattern=\"your regex\")** - For advanced patterns\n"
                f"   - Full regex support\n"
                f"   - Example: grep_pattern(pattern=\"class .*Error\")\n\n"
                f"**These tools give you the EXACT content you need** for accurate SEARCH/REPLACE blocks.\n\n"
                f"Do NOT attempt to read this file again!",
                metadata={
                    "blocked": True,
                    "reason": "file_previously_truncated",
                    "file_path": file_path,
                    "recommended_tools": ["search_code", "grep_pattern"]
                }
            )

        # Read from local clone if available
        if context and hasattr(context, 'config') and context.config.evaluation_mode:
            if not context.clone_manager:
                return self._error_response(Exception("Evaluation mode enabled but no clone manager available"))

            try:
                # Ensure clone exists
                clone_path = await context.clone_manager.ensure_clone()
                full_path = Path(clone_path) / file_path

                if not full_path.exists():
                    return self._success_response(
                        f"File not found: {file_path}",
                        metadata={"exists": False, "file_path": file_path}
                    )

                # Read file from local clone
                content = full_path.read_text(encoding='utf-8', errors='replace')

                # Check file size and truncate if needed (provider-specific limits)
                max_size = _get_file_size_limit(context)
                content_bytes = content.encode('utf-8')
                original_size = len(content_bytes)
                was_truncated = False

                if original_size > max_size:
                    # Truncate to max size
                    truncated_bytes = content_bytes[:max_size]
                    # Decode, handling potential incomplete UTF-8 at boundary
                    content = truncated_bytes.decode('utf-8', errors='ignore')
                    was_truncated = True
                    logger.warning(
                        f"File {file_path} truncated from {original_size} to {max_size} bytes "
                        f"to prevent context overflow"
                    )

                    # Track truncated file to prevent future read_file calls
                    if context and hasattr(context, 'files_truncated'):
                        context.files_truncated.add(file_path)
                        logger.info(f"📝 Tracked {file_path} as truncated - future read_file calls will be blocked")

                logger.info(f"Read file from local clone: {file_path} ({len(content)} chars, {original_size} bytes{', TRUNCATED' if was_truncated else ''})")

                # Format response
                truncation_notice = ""
                if was_truncated:
                    limit_desc = "0.25MB"
                    truncation_notice = f"\n\n⚠️ **FILE TRUNCATED**: This file was truncated from {original_size} bytes to {max_size} bytes ({limit_desc} limit) to prevent context overflow.\n\n**IMPORTANT**: Do NOT use this truncated content for edit_file SEARCH blocks - they will fail!\n\n**Instead, use these tools to find the exact code you need:**\n1. `search_code(query=\"your search pattern\")` - Shows exact line numbers and content\n2. `grep_pattern(pattern=\"your regex\")` - Advanced pattern matching\n\nThese tools will give you the EXACT content needed for accurate SEARCH/REPLACE blocks."

                result = f"""File: {file_path}
Source: Local clone
Length: {len(content)} characters ({original_size} bytes)
{f'Status: TRUNCATED ({original_size} bytes → {max_size} bytes)' if was_truncated else 'Status: Complete'}

---
{content}
---{truncation_notice}"""

                return self._success_response(
                    result,
                    metadata={
                        "exists": True,
                        "length": len(content),
                        "size_bytes": original_size,
                        "truncated": was_truncated,
                        "file_path": file_path,
                        "source": "local_clone"
                    }
                )

            except Exception as e:
                logger.error(f"Failed to read file from local clone: {e}")
                return self._error_response(e)

        # NORMAL MODE: Use GitHub API
        github = _get_github_client(context)
        await github.connect()

        try:
            branch = input_data.get("branch") or await github.get_default_branch()

            # Read file from GitHub
            content = await github.get_file_content(file_path, ref=branch)

            if content is None:
                return self._success_response(
                    f"File not found: {file_path}",
                    metadata={"exists": False}
                )

            # Check file size and truncate if needed (provider-specific limits)
            max_size = _get_file_size_limit(context)
            content_bytes = content.encode('utf-8')
            original_size = len(content_bytes)
            was_truncated = False

            if original_size > max_size:
                # Truncate to max size
                truncated_bytes = content_bytes[:max_size]
                # Decode, handling potential incomplete UTF-8 at boundary
                content = truncated_bytes.decode('utf-8', errors='ignore')
                was_truncated = True
                logger.warning(
                    f"File {file_path} truncated from {original_size} to {max_size} bytes "
                    f"to prevent context overflow"
                )

                # Track truncated file to prevent future read_file calls
                if context and hasattr(context, 'files_truncated'):
                    context.files_truncated.add(file_path)
                    logger.info(f"📝 Tracked {file_path} as truncated - future read_file calls will be blocked")

            # Format response with file content
            truncation_notice = ""
            if was_truncated:
                limit_desc = "0.25MB"
                truncation_notice = f"\n\n⚠️ **FILE TRUNCATED**: This file was truncated from {original_size} bytes to {max_size} bytes ({limit_desc} limit) to prevent context overflow.\n\n**IMPORTANT**: Do NOT use this truncated content for edit_file SEARCH blocks - they will fail!\n\n**Instead, use these tools to find the exact code you need:**\n1. `search_code(query=\"your search pattern\")` - Shows exact line numbers and content\n2. `grep_pattern(pattern=\"your regex\")` - Advanced pattern matching\n\nThese tools will give you the EXACT content needed for accurate SEARCH/REPLACE blocks."

            result = f"""File: {file_path}
Branch: {branch}
Length: {len(content)} characters ({original_size} bytes)
{f'Status: TRUNCATED ({original_size} bytes → {max_size} bytes)' if was_truncated else 'Status: Complete'}

---
{content}
---{truncation_notice}"""

            return self._success_response(
                result,
                metadata={
                    "exists": True,
                    "length": len(content),
                    "size_bytes": original_size,
                    "truncated": was_truncated
                }
            )

        except Exception as e:
            return self._error_response(e)
        finally:
            await github.close()


class ListFilesHandler(BaseToolHandler):
    """Tool to list files in a directory"""

    @property
    def name(self) -> str:
        return "list_files"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.FILE

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="List files in the repository. Can filter by directory path, file extension, or category. Useful for exploring repository structure.",
            input_schema={
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Filter by directory path (e.g., 'src', 'tests'). Leave empty for all files.",
                    },
                    "extension": {
                        "type": "string",
                        "description": "Filter by file extension (e.g., '.py', '.js')"
                    },
                    "category": {
                        "type": "string",
                        "enum": [
                            "source_code", "test", "configuration", "documentation",
                            "build", "data", "asset", "script"
                        ],
                        "description": "Filter by file category"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of files to return (default: 50)",
                        "default": 50
                    }
                },
                "required": []
            },
            category=self.category
        )

    async def execute(self, input_data: Dict[str, Any], context: Any) -> ToolResponse:
        """Execute: List files"""
        directory = input_data.get("directory", "").strip("/")
        extension = input_data.get("extension")
        category_str = input_data.get("category")
        limit = input_data.get("limit", 50)

        # List files from local clone if available
        if context and hasattr(context, 'config') and context.config.evaluation_mode:
            if not context.clone_manager:
                return self._error_response(Exception("Evaluation mode enabled but no clone manager available"))

            try:
                # Ensure clone exists
                clone_path = await context.clone_manager.ensure_clone()
                repo_root = Path(clone_path)

                # Recursively find files
                all_files = []
                for file_path in repo_root.rglob('*'):
                    if file_path.is_file():
                        # Skip .git directory
                        if '.git' in file_path.parts:
                            continue

                        relative_path = file_path.relative_to(repo_root)

                        # Apply directory filter
                        if directory:
                            if not str(relative_path).startswith(directory + "/") and str(relative_path) != directory:
                                continue

                        # Apply extension filter
                        if extension:
                            if not extension.startswith('.'):
                                extension = '.' + extension
                            if not str(relative_path).endswith(extension):
                                continue

                        all_files.append(str(relative_path))

                        if len(all_files) >= limit:
                            break

                logger.info(f"Found {len(all_files)} files in local clone")

                if not all_files:
                    return self._success_response(
                        "No files found matching the criteria.",
                        metadata={"count": 0, "source": "local_clone"}
                    )

                # Format response
                result_lines = [f"Found {len(all_files)} files:\n"]
                for path in all_files:
                    result_lines.append(f"  - {path}")

                result = "\n".join(result_lines)

                return self._success_response(
                    result,
                    metadata={
                        "count": len(all_files),
                        "source": "local_clone"
                    }
                )

            except Exception as e:
                logger.error(f"Failed to list files from local clone: {e}")
                return self._error_response(e)

        # NORMAL MODE: Use GitHub API
        scanner = _get_repo_scanner()
        github = _get_github_client(context)
        await github.connect()

        try:
            # Get default branch
            default_branch = await github.get_default_branch()

            # Scan repository
            await scanner.scan_repository(ref=default_branch)

            # Get all files
            tree = await scanner.get_file_tree(default_branch)

            # Apply filters
            filtered_files = []
            for node in tree:
                # Only files, not directories
                if node.type != "blob":
                    continue

                # Directory filter
                if directory:
                    if not node.path.startswith(directory + "/") and node.path != directory:
                        continue

                # Extension filter
                if extension:
                    if not extension.startswith('.'):
                        extension = '.' + extension
                    if node.extension != extension.lower():
                        continue

                # Category filter
                if category_str:
                    try:
                        cat = FileCategory(category_str)
                        if node.category != cat:
                            continue
                    except ValueError:
                        pass

                filtered_files.append(node)

            # Limit results
            filtered_files = filtered_files[:limit]

            # Format response
            if not filtered_files:
                return self._success_response(
                    "No files found matching the criteria.",
                    metadata={"count": 0}
                )

            # Group by directory for better readability
            result_lines = [f"Found {len(filtered_files)} files:\n"]

            for node in filtered_files:
                size_str = f"{node.size} bytes" if node.size else "unknown size"
                cat_str = node.category.value if node.category else "unknown"
                result_lines.append(
                    f"  - {node.path} ({size_str}, {cat_str})"
                )

            result = "\n".join(result_lines)

            return self._success_response(
                result,
                metadata={
                    "count": len(filtered_files),
                    "truncated": len(tree) > limit
                }
            )

        except Exception as e:
            return self._error_response(e)
        finally:
            await github.close()


class SearchFilesHandler(BaseToolHandler):
    """Tool to search for files by name or content"""

    @property
    def name(self) -> str:
        return "search_files"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.CODE_ANALYSIS

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="Search for files by name pattern using glob syntax (e.g., '**/*.py', 'src/**/test_*.py'). Great for finding specific files.",
            input_schema={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern to search for (e.g., '**/*.py', 'src/**/*.js', '**/test_*')"
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "Whether search should be case-sensitive (default: false)",
                        "default": False
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 30)",
                        "default": 30
                    }
                },
                "required": ["pattern"]
            },
            category=self.category
        )

    async def execute(self, input_data: Dict[str, Any], context: Any) -> ToolResponse:
        """Execute: Search files"""
        pattern = input_data["pattern"]
        case_sensitive = input_data.get("case_sensitive", False)
        limit = input_data.get("limit", 30)

        # Search local clone if available
        if context and hasattr(context, 'config') and context.config.evaluation_mode:
            if not context.clone_manager:
                return self._error_response(Exception("Evaluation mode enabled but no clone manager available"))

            try:
                # Ensure clone exists
                clone_path = await context.clone_manager.ensure_clone()
                repo_root = Path(clone_path)

                # Use glob to search files
                import fnmatch
                matches = []

                for file_path in repo_root.rglob('*'):
                    if file_path.is_file():
                        relative_path = file_path.relative_to(repo_root)
                        # Match against pattern
                        if case_sensitive:
                            if fnmatch.fnmatch(str(relative_path), pattern):
                                matches.append(str(relative_path))
                        else:
                            if fnmatch.fnmatch(str(relative_path).lower(), pattern.lower()):
                                matches.append(str(relative_path))

                        if len(matches) >= limit:
                            break

                logger.info(f"Found {len(matches)} files matching '{pattern}' in local clone")

                if not matches:
                    return self._success_response(
                        f"No files found matching pattern: {pattern}",
                        metadata={"count": 0, "pattern": pattern, "source": "local_clone"}
                    )

                # Format response
                result_lines = [f"Found {len(matches)} files matching '{pattern}':\n"]
                for path in matches:
                    result_lines.append(f"  - {path}")

                result = "\n".join(result_lines)

                return self._success_response(
                    result,
                    metadata={
                        "count": len(matches),
                        "pattern": pattern,
                        "case_sensitive": case_sensitive,
                        "source": "local_clone"
                    }
                )

            except Exception as e:
                logger.error(f"Failed to search files in local clone: {e}")
                return self._error_response(e)

        # NORMAL MODE: Use GitHub API
        scanner = _get_repo_scanner()
        github = _get_github_client(context)
        await github.connect()

        try:
            # Get default branch
            default_branch = await github.get_default_branch()

            # Search files
            matches = await scanner.search_files(
                pattern=pattern,
                ref=default_branch,
                case_sensitive=case_sensitive
            )

            # Limit results
            matches = matches[:limit]

            if not matches:
                return self._success_response(
                    f"No files found matching pattern: {pattern}",
                    metadata={"count": 0, "pattern": pattern}
                )

            # Format response
            result_lines = [f"Found {len(matches)} files matching '{pattern}':\n"]

            for node in matches:
                lang_str = f", {node.language.value}" if node.language != Language.UNKNOWN else ""
                result_lines.append(
                    f"  - {node.path} ({node.category.value}{lang_str})"
                )

            result = "\n".join(result_lines)

            return self._success_response(
                result,
                metadata={
                    "count": len(matches),
                    "pattern": pattern,
                    "case_sensitive": case_sensitive
                }
            )

        except Exception as e:
            return self._error_response(e)
        finally:
            await github.close()

class GetRepositoryOverviewHandler(BaseToolHandler):
    """Tool to get a comprehensive repository overview"""

    @property
    def name(self) -> str:
        return "get_repository_overview"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.CODE_ANALYSIS

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="Get a comprehensive overview of the repository structure. Use this FIRST when working on a new repository to understand its organization, main directories, languages, and key files. This helps plan what files to read.",
            input_schema={
                "type": "object",
                "properties": {},
                "required": []
            },
            category=self.category
        )

    async def execute(self, input_data: Dict[str, Any], context: Any) -> ToolResponse:
        """Execute: Get repository overview"""

        # Generate overview from local clone if available
        if context and hasattr(context, 'config') and context.config.evaluation_mode:
            if not context.clone_manager:
                return self._error_response(Exception("Evaluation mode enabled but no clone manager available"))

            try:
                # Ensure clone exists
                clone_path = await context.clone_manager.ensure_clone()
                repo_root = Path(clone_path)

                # Count files by extension
                file_counts = {}
                total_files = 0
                directories = set()

                for file_path in repo_root.rglob('*'):
                    if '.git' in file_path.parts:
                        continue

                    if file_path.is_file():
                        total_files += 1
                        ext = file_path.suffix or '(no extension)'
                        file_counts[ext] = file_counts.get(ext, 0) + 1

                        # Track directories
                        if file_path.parent != repo_root:
                            directories.add(file_path.parent.relative_to(repo_root))

                # Sort by count
                sorted_extensions = sorted(file_counts.items(), key=lambda x: x[1], reverse=True)

                # Generate overview
                overview_lines = [
                    f"# Repository Overview",
                    f"",
                    f"**Total Files**: {total_files}",
                    f"**Directories**: {len(directories)}",
                    f"",
                    f"## File Types",
                    ""
                ]

                for ext, count in sorted_extensions[:20]:  # Top 20
                    overview_lines.append(f"  - {ext}: {count} files")

                # List top-level directories
                top_level = sorted([d.parts[0] for d in directories if len(d.parts) >= 1])
                if top_level:
                    top_level_unique = sorted(set(top_level))
                    overview_lines.extend([
                        "",
                        "## Top-Level Directories",
                        ""
                    ])
                    for dir_name in top_level_unique[:20]:  # Top 20
                        overview_lines.append(f"  - {dir_name}/")

                overview = "\n".join(overview_lines)

                logger.info(f"Generated repository overview from local clone ({total_files} files)")

                return self._success_response(
                    overview,
                    metadata={
                        "total_files": total_files,
                        "total_directories": len(directories),
                        "source": "local_clone"
                    }
                )

            except Exception as e:
                logger.error(f"Failed to generate overview from local clone: {e}")
                return self._error_response(e)

        # NORMAL MODE: Use GitHub API
        scanner = _get_repo_scanner()
        github = _get_github_client(context)
        await github.connect()

        try:
            # Get default branch
            default_branch = await github.get_default_branch()

            # Generate overview
            overview = await scanner.generate_overview(ref=default_branch)

            # Get cache stats
            cache_stats = scanner.get_cache_stats()

            return self._success_response(
                overview,
                metadata={
                    "branch": default_branch,
                    "cache_stats": cache_stats
                }
            )

        except Exception as e:
            return self._error_response(e)
        finally:
            await github.close()
