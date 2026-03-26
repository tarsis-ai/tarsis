"""
Repository scanning and analysis module.

Provides tools for discovering and analyzing repository structure,
enabling the agent to navigate codebases efficiently.
"""

from .cache import RepositoryCache
from .discovery import DiscoveryStrategy, FileDiscoveryResult, HybridDiscoveryEngine
from .file_operations import (
    FileOperationError,
    batch_modify_files,
    can_create_symlinks,
    create_symlink,
    rename_file,
    safe_push,
)
from .file_types import FileCategory, FileTypeDetector, Language
from .local import CloneError, CloneManager
from .scanner import FileTreeNode, RepositoryScanner
from .search import (
    CodeSearcher,
    ResultRanker,
    SearchOptions,
    SearchResult,
    SearchType,
    SymbolFinder,
    SymbolType,
)

__all__ = [
    # Scanner
    "RepositoryScanner",
    "FileTreeNode",
    "RepositoryCache",
    "FileTypeDetector",
    "FileCategory",
    "Language",
    # Search
    "CodeSearcher",
    "SymbolFinder",
    "ResultRanker",
    "SearchResult",
    "SearchOptions",
    "SearchType",
    "SymbolType",
    # Discovery
    "HybridDiscoveryEngine",
    "FileDiscoveryResult",
    "DiscoveryStrategy",
    # Local clone management
    "CloneManager",
    "CloneError",
    # File operations
    "rename_file",
    "create_symlink",
    "can_create_symlinks",
    "safe_push",
    "batch_modify_files",
    "FileOperationError",
]
