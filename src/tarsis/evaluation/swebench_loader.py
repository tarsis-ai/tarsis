"""
SWE-bench dataset loader.

Loads and parses SWE-bench Lite dataset from Hugging Face.
"""

import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SWEBenchInstance:
    """Represents a single SWE-bench instance."""
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    hints_text: str
    created_at: str
    patch: str  # Ground truth patch (for evaluation only)
    test_patch: str
    version: str
    FAIL_TO_PASS: str
    PASS_TO_PASS: str

    @property
    def repo_owner(self) -> str:
        """Extract repository owner from repo field."""
        return self.repo.split('/')[0]

    @property
    def repo_name(self) -> str:
        """Extract repository name from repo field."""
        return self.repo.split('/')[1]

    @property
    def issue_number(self) -> int:
        """Extract issue number from instance_id."""
        # instance_id format: "owner__repo-number"
        try:
            return int(self.instance_id.split('-')[-1])
        except (ValueError, IndexError):
            return 0

    def to_issue_dict(self) -> Dict[str, Any]:
        """Convert to a mock GitHub issue format for AgentTask."""
        return {
            "number": self.issue_number,
            "title": f"SWE-bench: {self.instance_id}",
            "body": self.problem_statement,
            "state": "open",
            "url": f"https://github.com/{self.repo}/issues/{self.issue_number}",
            "repository": {
                "owner": {"login": self.repo_owner},
                "name": self.repo_name,
                "full_name": self.repo
            }
        }


def load_swebench_dataset(
    split: str = "test",
    max_instances: Optional[int] = None,
    instance_ids: Optional[List[str]] = None
) -> List[SWEBenchInstance]:
    """
    Load SWE-bench Lite dataset from Hugging Face.

    Args:
        split: Dataset split to load (default: "test")
        max_instances: Maximum number of instances to load (None = all)
        instance_ids: Specific instance IDs to load (None = all)

    Returns:
        List of SWEBenchInstance objects

    Raises:
        ImportError: If datasets library is not installed
        Exception: If dataset loading fails
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "The 'datasets' library is required for SWE-bench evaluation. "
            "Install with: pip install datasets"
        )

    logger.info(f"Loading SWE-bench Lite dataset (split={split})...")

    try:
        # Load SWE-bench Lite from Hugging Face
        dataset = load_dataset('princeton-nlp/SWE-bench_Lite', split=split)

        logger.info(f"Loaded {len(dataset)} instances from SWE-bench Lite")

        # Convert to SWEBenchInstance objects
        instances = []

        for item in dataset:
            # Create instance
            instance = SWEBenchInstance(
                instance_id=item.get('instance_id', ''),
                repo=item.get('repo', ''),
                base_commit=item.get('base_commit', ''),
                problem_statement=item.get('problem_statement', ''),
                hints_text=item.get('hints_text', ''),
                created_at=item.get('created_at', ''),
                patch=item.get('patch', ''),
                test_patch=item.get('test_patch', ''),
                version=item.get('version', ''),
                FAIL_TO_PASS=str(item.get('FAIL_TO_PASS', '')),
                PASS_TO_PASS=str(item.get('PASS_TO_PASS', ''))
            )

            # Filter by instance_ids if specified
            if instance_ids and instance.instance_id not in instance_ids:
                continue

            instances.append(instance)

            # Check max_instances limit
            if max_instances and len(instances) >= max_instances:
                break

        logger.info(f"Filtered to {len(instances)} instances")

        if not instances:
            logger.warning("No instances loaded! Check your filters.")

        return instances

    except Exception as e:
        logger.error(f"Failed to load SWE-bench dataset: {e}")
        raise


def filter_instances(
    instances: List[SWEBenchInstance],
    repos: Optional[List[str]] = None,
    exclude_repos: Optional[List[str]] = None
) -> List[SWEBenchInstance]:
    """
    Filter instances by repository or other criteria.

    Args:
        instances: List of instances to filter
        repos: Only include these repos (e.g., ["django/django"])
        exclude_repos: Exclude these repos

    Returns:
        Filtered list of instances
    """
    filtered = instances

    if repos:
        filtered = [inst for inst in filtered if inst.repo in repos]
        logger.info(f"Filtered to {len(filtered)} instances (repos={repos})")

    if exclude_repos:
        filtered = [inst for inst in filtered if inst.repo not in exclude_repos]
        logger.info(f"Filtered to {len(filtered)} instances (excluding {len(exclude_repos)} repos)")

    return filtered
