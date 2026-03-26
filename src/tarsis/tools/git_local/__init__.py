"""
Local git operation tool handlers.

These tools perform advanced file operations via local git repository access,
enabling features that are impossible or inefficient via the GitHub API:
- File rename with history preservation
- Symlink creation and management
- Batch file operations with atomic commits
- Branch creation and inspection
- Git diff operations
"""

from .batch_modify import ModifyFilesLocalHandler
from .branch import CreateBranchLocalHandler
from .branches import GetBranchesLocalHandler
from .diff import GetDiffLocalHandler
from .rename import RenameFileHandler
from .symlink import CreateSymlinkHandler

__all__ = [
    "CreateBranchLocalHandler",
    "CreateSymlinkHandler",
    "GetBranchesLocalHandler",
    "GetDiffLocalHandler",
    "ModifyFilesLocalHandler",
    "RenameFileHandler",
]
