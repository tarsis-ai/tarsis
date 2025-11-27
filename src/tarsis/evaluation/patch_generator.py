"""
Patch generator for SWE-bench evaluation.

Extracts git diffs from completed agent tasks.
"""

import logging
from typing import Optional
from git import Repo

logger = logging.getLogger(__name__)


def generate_patch(
    repo_path: str,
    base_commit: str
) -> Optional[str]:
    """
    Generate a git patch (unified diff) from base_commit to current HEAD.

    Args:
        repo_path: Path to the local git repository
        base_commit: Base commit SHA to diff against

    Returns:
        Unified diff string, or None if no changes or error

    Raises:
        Exception: If patch generation fails
    """
    try:
        repo = Repo(repo_path)

        # Get diff from base_commit to working directory (includes uncommitted changes)
        # SWE-bench agents use edit_file which modifies files without committing
        diff_output = repo.git.diff(base_commit)

        if not diff_output or diff_output.strip() == "":
            logger.warning(f"No changes detected between {base_commit[:8]} and working directory")
            return None

        # Count changes for logging
        lines = diff_output.split('\n')
        additions = sum(1 for line in lines if line.startswith('+') and not line.startswith('+++'))
        deletions = sum(1 for line in lines if line.startswith('-') and not line.startswith('---'))

        logger.info(
            f"Generated patch: {len(lines)} lines "
            f"(+{additions}, -{deletions})"
        )

        return diff_output

    except Exception as e:
        logger.error(f"Failed to generate patch: {e}")
        raise


def validate_patch(patch: str) -> bool:
    """
    Validate that a patch looks reasonable.

    Args:
        patch: Unified diff string

    Returns:
        True if patch appears valid, False otherwise
    """
    if not patch or not patch.strip():
        return False

    # Check for diff headers
    if not patch.startswith('diff --git'):
        logger.warning("Patch does not start with 'diff --git'")
        return False

    # Check for at least one file change
    if '---' not in patch or '+++' not in patch:
        logger.warning("Patch missing file change markers")
        return False

    return True


def get_patch_stats(patch: str) -> dict:
    """
    Extract statistics from a patch.

    Args:
        patch: Unified diff string

    Returns:
        Dictionary with patch statistics
    """
    if not patch:
        return {
            "files_changed": 0,
            "additions": 0,
            "deletions": 0,
            "total_lines": 0
        }

    lines = patch.split('\n')

    # Count file changes (diff --git lines)
    files_changed = sum(1 for line in lines if line.startswith('diff --git'))

    # Count additions and deletions
    additions = sum(1 for line in lines if line.startswith('+') and not line.startswith('+++'))
    deletions = sum(1 for line in lines if line.startswith('-') and not line.startswith('---'))

    return {
        "files_changed": files_changed,
        "additions": additions,
        "deletions": deletions,
        "total_lines": len(lines)
    }
