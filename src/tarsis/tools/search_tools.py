"""
Code search tool handlers.

These tools allow the agent to search within file contents,
find symbols (functions, classes), and perform advanced pattern matching.
"""

import os
from typing import Dict, Any, Optional
from pathlib import Path
import tempfile

from .base import BaseToolHandler, ToolDefinition, ToolResponse, ToolCategory
from ..repository import (
    CodeSearcher,
    SymbolFinder,
    SearchOptions,
    SearchType,
    SymbolType,
    Language
)
from ..github import GitHubClient, GitHubConfig
import subprocess

MAX_SEARCH_RESULTS = 300  # Maximum number of search results to return
MAX_OUTPUT_BYTES = 256000  # 0.25MB - prevents context overflow with large search results
GEMINI_OUTPUT_BYTES = 15000  # 15KB - Gemini-specific limit for better function calling performance

# Global instances (DEPRECATED - kept for backward compatibility)
_code_searcher: Optional[CodeSearcher] = None
_symbol_finder: Optional[SymbolFinder] = None
_repo_clone_path: Optional[str] = None


def _get_search_output_limit(context: Any = None) -> int:
    """
    Get the appropriate search output size limit based on the LLM provider.

    Gemini has a lower practical limit for function calling (~30-50K tokens total context),
    so we use a smaller output limit to leave room for conversation history and tool definitions.

    Args:
        context: AgentTask context containing llm_provider

    Returns:
        Output size limit in bytes (15KB for Gemini, 256KB for others)
    """
    # Check if we're using Gemini provider
    if context and hasattr(context, 'llm_provider'):
        provider = context.llm_provider
        # Check if it's a Gemini provider by looking at the model ID
        if hasattr(provider, 'model_id') and provider.model_id and 'gemini' in provider.model_id.lower():
            return GEMINI_OUTPUT_BYTES

    # Default limit for other providers (Claude, GPT-4, Ollama, etc.)
    return MAX_OUTPUT_BYTES


def _get_or_clone_repository() -> str:
    """
    DEPRECATED: Get or clone the repository locally for searching.

    This function is kept for backward compatibility but should not be used.
    Use CloneManager from context instead.

    Returns:
        Path to local repository
    """
    global _repo_clone_path

    if _repo_clone_path and Path(_repo_clone_path).exists():
        return _repo_clone_path

    # Create temporary directory for repo
    temp_dir = tempfile.mkdtemp(prefix="tarsis_repo_")

    # Get repo info from environment
    owner = os.getenv("GITHUB_REPO_OWNER", "")
    name = os.getenv("GITHUB_REPO_NAME", "")
    token = os.getenv("GITHUB_TOKEN", "")

    if not owner or not name:
        raise ValueError("GITHUB_REPO_OWNER and GITHUB_REPO_NAME must be set")

    # Clone repository
    repo_url = f"https://github.com/{owner}/{name}.git"
    if token:
        # Use token for authentication
        repo_url = f"https://{token}@github.com/{owner}/{name}.git"

    clone_path = os.path.join(temp_dir, name)

    try:
        # Shallow clone for speed (depth=1)
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, clone_path],
            check=True,
            capture_output=True,
            timeout=300  # 5 minute timeout
        )
        _repo_clone_path = clone_path
        return clone_path
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to clone repository: {e.stderr.decode()}")
    except subprocess.TimeoutExpired:
        raise RuntimeError("Repository clone timed out after 5 minutes")


def _get_code_searcher() -> CodeSearcher:
    """
    DEPRECATED: Get or create the code searcher instance.

    Kept for backward compatibility.
    """
    global _code_searcher

    if _code_searcher is None:
        repo_path = _get_or_clone_repository()
        _code_searcher = CodeSearcher(repo_path)

    return _code_searcher


def _get_symbol_finder() -> SymbolFinder:
    """
    DEPRECATED: Get or create the symbol finder instance.

    Kept for backward compatibility.
    """
    global _symbol_finder

    if _symbol_finder is None:
        searcher = _get_code_searcher()
        _symbol_finder = SymbolFinder(searcher)

    return _symbol_finder


async def _get_repo_path_from_context(context: Any) -> str:
    """
    Get repository path from context using clone manager.

    Args:
        context: Task context with clone_manager

    Returns:
        Repository path as string

    Raises:
        RuntimeError: If unable to get repository path
    """
    # Try to use clone manager
    if hasattr(context, "clone_manager") and context.clone_manager:
        try:
            # Ensure clone exists
            repo_path = await context.clone_manager.ensure_clone(shallow=True)
            return repo_path
        except Exception as e:
            # Clone failed - fall through to deprecated method
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to use clone manager: {e}, falling back to legacy method")

    # Fallback to deprecated global method (for backward compatibility)
    return _get_or_clone_repository()


class SearchCodeHandler(BaseToolHandler):
    """Tool to search within file contents"""

    @property
    def name(self) -> str:
        return "search_code"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.CODE_ANALYSIS

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Search for text or patterns within file contents across the repository. "
                "This is much more powerful than search_files which only searches filenames. "
                "Use this to find specific code snippets, variable usages, function calls, "
                "error messages, or any text within the code."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Text or pattern to search for in file contents"
                    },
                    "regex": {
                        "type": "boolean",
                        "description": "Whether to treat query as a regex pattern (default: false)",
                        "default": False
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "Whether search should be case-sensitive (default: false)",
                        "default": False
                    },
                    "file_pattern": {
                        "type": "string",
                        "description": "Filter by file pattern (e.g., '*.py', '*.{js,ts}'). Leave empty for all files."
                    },
                    "context_lines": {
                        "type": "integer",
                        "description": "Number of context lines to show before/after match (default: 2)",
                        "default": 2
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 30)",
                        "default": 30
                    }
                },
                "required": ["query"]
            },
            category=self.category
        )

    async def execute(self, input_data: Dict[str, Any], context: Any) -> ToolResponse:
        """Execute: Search code"""
        try:
            query = input_data["query"]
            is_regex = input_data.get("regex", False)
            case_sensitive = input_data.get("case_sensitive", False)
            file_pattern = input_data.get("file_pattern")
            context_lines = input_data.get("context_lines", 2)
            max_results = input_data.get("max_results", 30)

            # Get repository path (using clone manager if available)
            repo_path = await _get_repo_path_from_context(context)

            # Create searcher for this request
            searcher = CodeSearcher(repo_path)

            # Build search options
            options = SearchOptions(
                query=query,
                search_type=SearchType.REGEX if is_regex else SearchType.TEXT,
                case_sensitive=case_sensitive,
                file_pattern=file_pattern,
                context_lines=context_lines,
                max_results=max_results,
                sort_by="relevance"
            )

            # Execute search
            results = searcher.search(options)

            if not results:
                return self._success_response(
                    f"No matches found for: {query}",
                    metadata={"count": 0, "query": query}
                )

            # Limit total results
            total_results = len(results)
            results = results[:min(max_results, MAX_SEARCH_RESULTS)]

            # Group results by file for better readability
            from collections import defaultdict
            grouped_results = defaultdict(list)
            for result in results:
                grouped_results[result.file_path].append(result)

            # Build output with byte size tracking (provider-specific limits)
            max_output_size = _get_search_output_limit(context)
            output_parts = [f"Found {total_results} matches for '{query}'"]
            if total_results > len(results):
                output_parts[0] += f" (showing {len(results)})"
            output_parts.append("\n")

            current_size = len("\n".join(output_parts).encode('utf-8'))
            was_limit_reached = False

            for file_path, file_results in grouped_results.items():
                # File header with match count
                match_count = len(file_results)
                file_header = f"\n{file_path} ({match_count} match{'es' if match_count != 1 else ''})\n│----\n"
                file_header_bytes = len(file_header.encode('utf-8'))

                if current_size + file_header_bytes >= max_output_size:
                    was_limit_reached = True
                    break

                output_parts.append(file_header)
                current_size += file_header_bytes

                # Add results for this file
                for result in file_results:
                    # Build result block with line numbers
                    result_lines = []

                    # Calculate line numbers for context
                    match_line = result.line_number
                    context_before_count = len(result.context_before) if result.context_before else 0
                    start_line = match_line - context_before_count

                    # Context before (last 2 lines with line numbers)
                    if result.context_before:
                        for i, ctx_line in enumerate(result.context_before[-2:]):
                            # Calculate actual line number for this context line
                            line_num = match_line - len(result.context_before[-2:]) + i
                            result_lines.append(f"│{line_num:4d} │ {ctx_line}")

                    # Matched line (highlighted with >)
                    result_lines.append(f"│{match_line:4d} │> {result.line_content}")

                    # Context after (first 2 lines with line numbers)
                    if result.context_after:
                        for i, ctx_line in enumerate(result.context_after[:2], 1):
                            line_num = match_line + i
                            result_lines.append(f"│{line_num:4d} │ {ctx_line}")

                    # Add helpful hint for large files
                    # Calculate end line for the block
                    context_after_count = min(len(result.context_after) if result.context_after else 0, 2)
                    end_line = match_line + context_after_count
                    block_hint = f"│     └─ Lines {start_line}-{end_line}\n"

                    result_block = "\n".join(result_lines) + "\n" + block_hint
                    result_bytes = len(result_block.encode('utf-8'))

                    # Check if adding this would exceed limit
                    if current_size + result_bytes >= max_output_size:
                        was_limit_reached = True
                        break

                    output_parts.append(result_block)
                    current_size += result_bytes

                if was_limit_reached:
                    break

                output_parts.append("│----\n")

            if was_limit_reached:
                limit_desc = "15KB" if max_output_size == GEMINI_OUTPUT_BYTES else "0.25MB"
                output_parts.append(f"\n⚠️ Results truncated due to size limit ({limit_desc}). Use more specific queries or file_pattern to narrow results.")

            result_text = "".join(output_parts).strip()

            return self._success_response(
                result_text,
                metadata={
                    "count": len(results),
                    "total_found": total_results,
                    "query": query,
                    "is_regex": is_regex,
                    "files": list(grouped_results.keys()),
                    "truncated": was_limit_reached
                }
            )

        except Exception as e:
            return self._error_response(e)


class FindSymbolHandler(BaseToolHandler):
    """Tool to find symbol definitions (functions, classes, etc.)"""

    @property
    def name(self) -> str:
        return "find_symbol"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.CODE_ANALYSIS

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Find definitions of code symbols like functions, classes, methods, or interfaces. "
                "This is useful when you need to understand where something is defined or "
                "see the implementation of a specific function or class. "
                "Supports multiple programming languages."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "symbol_name": {
                        "type": "string",
                        "description": "Name of the symbol to find (e.g., 'login', 'UserClass', 'calculate_total')"
                    },
                    "symbol_type": {
                        "type": "string",
                        "enum": ["function", "class", "method", "interface", "type"],
                        "description": "Type of symbol to search for. Leave empty to search all types."
                    },
                    "language": {
                        "type": "string",
                        "enum": ["python", "javascript", "typescript", "go", "java", "rust", "csharp"],
                        "description": "Programming language to search in. Leave empty to search all languages."
                    },
                    "exact_match": {
                        "type": "boolean",
                        "description": "Whether to match exact symbol name only (default: true)",
                        "default": True
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 20)",
                        "default": 20
                    }
                },
                "required": ["symbol_name"]
            },
            category=self.category
        )

    async def execute(self, input_data: Dict[str, Any], context: Any) -> ToolResponse:
        """Execute: Find symbol"""
        try:
            symbol_name = input_data["symbol_name"]
            symbol_type_str = input_data.get("symbol_type")
            language_str = input_data.get("language")
            exact_match = input_data.get("exact_match", True)
            max_results = input_data.get("max_results", 20)

            # Parse symbol type
            symbol_type = None
            if symbol_type_str:
                try:
                    symbol_type = SymbolType(symbol_type_str.lower())
                except ValueError:
                    return self._error_response(
                        ValueError(f"Invalid symbol_type: {symbol_type_str}")
                    )

            # Parse language
            language = None
            if language_str:
                try:
                    # Access enum by name (e.g., "python" -> Language["PYTHON"])
                    language = Language[language_str.upper()]
                except (ValueError, KeyError):
                    return self._error_response(
                        ValueError(f"Invalid language: {language_str}")
                    )

            # Get repository path (using clone manager if available)
            repo_path = await _get_repo_path_from_context(context)

            # Create searcher and symbol finder for this request
            searcher = CodeSearcher(repo_path)
            finder = SymbolFinder(searcher)

            # Find symbols
            results = finder.find_symbol(
                symbol_name=symbol_name,
                symbol_type=symbol_type,
                language=language,
                exact_match=exact_match
            )

            # Limit results
            results = results[:max_results]

            if not results:
                search_desc = f"'{symbol_name}'"
                if symbol_type:
                    search_desc += f" ({symbol_type.value})"
                if language:
                    search_desc += f" in {language.value}"

                return self._success_response(
                    f"No symbol definitions found for: {search_desc}",
                    metadata={"count": 0, "symbol_name": symbol_name}
                )

            # Format results
            result_lines = [
                f"Found {len(results)} definition(s) for '{symbol_name}':\n"
            ]

            for i, result in enumerate(results, 1):
                symbol_info = f"{result.symbol_type.value}" if result.symbol_type else "symbol"
                result_lines.append(
                    f"\n{i}. {symbol_info} in {result.file_path}:{result.line_number}"
                )
                result_lines.append(f"   Language: {result.language.value}")
                result_lines.append(f"   Relevance: {result.relevance_score:.2f}")
                result_lines.append(f"   Definition:")

                # Show context before
                if result.context_before:
                    for ctx_line in result.context_before[-1:]:  # Last line
                        result_lines.append(f"     {ctx_line}")

                # Show definition line
                result_lines.append(f"   > {result.line_content}")

                # Show context after
                if result.context_after:
                    for ctx_line in result.context_after[:3]:  # First 3 lines
                        result_lines.append(f"     {ctx_line}")

            result_text = "\n".join(result_lines)

            return self._success_response(
                result_text,
                metadata={
                    "count": len(results),
                    "symbol_name": symbol_name,
                    "symbol_type": symbol_type.value if symbol_type else None,
                    "files": list(set(r.file_path for r in results))
                }
            )

        except Exception as e:
            return self._error_response(e)


class GrepPatternHandler(BaseToolHandler):
    """Tool for advanced regex pattern search"""

    @property
    def name(self) -> str:
        return "grep_pattern"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.CODE_ANALYSIS

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=(
                "Advanced regex pattern search across the codebase. "
                "Use this for complex pattern matching when search_code is not sufficient. "
                "Supports full regex syntax and provides ranked results. "
                "Useful for finding patterns like 'all functions that call X', "
                "'all files importing Y', 'error handling patterns', etc."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regex pattern to search for (supports full regex syntax)"
                    },
                    "file_pattern": {
                        "type": "string",
                        "description": "Filter by file pattern (e.g., '*.py', '*.{js,ts}')"
                    },
                    "exclude_pattern": {
                        "type": "string",
                        "description": "Exclude files matching this pattern (e.g., '*test*', '*.min.js')"
                    },
                    "context_lines": {
                        "type": "integer",
                        "description": "Number of context lines to show (default: 2)",
                        "default": 2
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results (default: 30)",
                        "default": 30
                    },
                    "sort_by": {
                        "type": "string",
                        "enum": ["relevance", "file_path", "line_number"],
                        "description": "How to sort results (default: relevance)",
                        "default": "relevance"
                    }
                },
                "required": ["pattern"]
            },
            category=self.category
        )

    async def execute(self, input_data: Dict[str, Any], context: Any) -> ToolResponse:
        """Execute: Grep pattern"""
        try:
            pattern = input_data["pattern"]
            file_pattern = input_data.get("file_pattern")
            exclude_pattern = input_data.get("exclude_pattern")
            context_lines = input_data.get("context_lines", 2)
            max_results = input_data.get("max_results", 30)
            sort_by = input_data.get("sort_by", "relevance")

            # Get repository path (using clone manager if available)
            repo_path = await _get_repo_path_from_context(context)

            # Create searcher for this request
            searcher = CodeSearcher(repo_path)

            # Build search options
            options = SearchOptions(
                query=pattern,
                search_type=SearchType.REGEX,
                case_sensitive=True,  # Regex is typically case-sensitive
                file_pattern=file_pattern,
                exclude_pattern=exclude_pattern,
                context_lines=context_lines,
                max_results=max_results,
                sort_by=sort_by
            )

            # Execute search
            results = searcher.search(options)

            if not results:
                return self._success_response(
                    f"No matches found for pattern: {pattern}",
                    metadata={"count": 0, "pattern": pattern}
                )

            # Limit total results
            total_results = len(results)
            results = results[:min(max_results, MAX_SEARCH_RESULTS)]

            # Group results by file for better readability
            from collections import defaultdict
            grouped_results = defaultdict(list)
            for result in results:
                grouped_results[result.file_path].append(result)

            # Build output with byte size tracking (provider-specific limits)
            max_output_size = _get_search_output_limit(context)
            output_parts = [f"Found {total_results} matches for pattern '{pattern}'"]
            if total_results > len(results):
                output_parts[0] += f" (showing {len(results)})"
            output_parts.append("\n")

            current_size = len("\n".join(output_parts).encode('utf-8'))
            was_limit_reached = False

            for file_path, file_results in grouped_results.items():
                # File header with match count
                match_count = len(file_results)
                file_header = f"\n{file_path} ({match_count} match{'es' if match_count != 1 else ''})\n│----\n"
                file_header_bytes = len(file_header.encode('utf-8'))

                if current_size + file_header_bytes >= max_output_size:
                    was_limit_reached = True
                    break

                output_parts.append(file_header)
                current_size += file_header_bytes

                # Add results for this file
                for result in file_results:
                    # Build result block with line numbers
                    result_lines = []

                    # Calculate line numbers for context
                    match_line = result.line_number
                    context_before_count = len(result.context_before) if result.context_before else 0
                    start_line = match_line - context_before_count

                    # Context before (last 2 lines with line numbers)
                    if result.context_before:
                        for i, ctx_line in enumerate(result.context_before[-2:]):
                            # Calculate actual line number for this context line
                            line_num = match_line - len(result.context_before[-2:]) + i
                            result_lines.append(f"│{line_num:4d} │ {ctx_line}")

                    # Matched line (highlighted with >)
                    result_lines.append(f"│{match_line:4d} │> {result.line_content}")

                    # Context after (first 2 lines with line numbers)
                    if result.context_after:
                        for i, ctx_line in enumerate(result.context_after[:2], 1):
                            line_num = match_line + i
                            result_lines.append(f"│{line_num:4d} │ {ctx_line}")

                    # Add helpful hint for large files
                    # Calculate end line for the block
                    context_after_count = min(len(result.context_after) if result.context_after else 0, 2)
                    end_line = match_line + context_after_count
                    block_hint = f"│     └─ Lines {start_line}-{end_line}\n"

                    result_block = "\n".join(result_lines) + "\n" + block_hint
                    result_bytes = len(result_block.encode('utf-8'))

                    # Check if adding this would exceed limit
                    if current_size + result_bytes >= max_output_size:
                        was_limit_reached = True
                        break

                    output_parts.append(result_block)
                    current_size += result_bytes

                if was_limit_reached:
                    break

                output_parts.append("│----\n")

            if was_limit_reached:
                limit_desc = "15KB" if max_output_size == GEMINI_OUTPUT_BYTES else "0.25MB"
                output_parts.append(f"\n⚠️ Results truncated due to size limit ({limit_desc}). Use file_pattern or exclude_pattern to narrow results.")

            result_text = "".join(output_parts).strip()

            # Get file distribution
            files = {}
            for file_path, file_results in grouped_results.items():
                files[file_path] = len(file_results)

            return self._success_response(
                result_text,
                metadata={
                    "count": len(results),
                    "total_found": total_results,
                    "pattern": pattern,
                    "files": files,
                    "sort_by": sort_by,
                    "truncated": was_limit_reached
                }
            )

        except Exception as e:
            return self._error_response(e)
