#!/usr/bin/env python
"""
Pre-clone SWE-bench Lite repositories for faster evaluation.

This script:
1. Loads SWE-bench Lite dataset
2. Identifies unique repositories
3. Clones each repository once to a local directory
4. Future evaluations will copy from these local clones (much faster than GitHub cloning)

Usage:
    python setup_swebench_repos.py
    python setup_swebench_repos.py --repos-dir /path/to/repos
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List, Set, Tuple

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Pre-clone SWE-bench Lite repositories for faster evaluation"
    )
    parser.add_argument(
        "--repos-dir",
        type=str,
        default="/tmp/swebench_repos",
        help="Directory to store cloned repositories (default: /tmp/swebench_repos)"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to use (default: test)"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip repositories that are already cloned"
    )
    return parser.parse_args()


def load_unique_repos(split: str = "test") -> List[Tuple[str, str]]:
    """
    Load unique repositories from SWE-bench Lite dataset.

    Args:
        split: Dataset split to use

    Returns:
        List of (owner, name) tuples
    """
    logger.info(f"Loading SWE-bench Lite dataset (split: {split})...")

    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library not installed. Install with: pip install datasets")
        sys.exit(1)

    # Load dataset
    dataset = load_dataset('princeton-nlp/SWE-bench_Lite', split=split)

    # Extract unique repositories
    repos: Set[Tuple[str, str]] = set()
    for instance in dataset:
        repo = instance['repo']
        # repo format is "owner/name"
        if '/' in repo:
            owner, name = repo.split('/', 1)
            repos.add((owner, name))

    logger.info(f"Found {len(repos)} unique repositories in {len(dataset)} instances")

    return sorted(list(repos))


def clone_repository(owner: str, name: str, target_dir: Path, skip_existing: bool = False) -> bool:
    """
    Clone a repository to target directory.

    Args:
        owner: Repository owner
        name: Repository name
        target_dir: Directory to clone into
        skip_existing: Skip if already exists

    Returns:
        True if successful, False otherwise
    """
    import subprocess

    # Create target directory name: owner__name
    repo_dir = target_dir / f"{owner}__{name}"

    # Check if already exists
    if repo_dir.exists():
        if skip_existing:
            logger.info(f"✓ {owner}/{name} already exists, skipping")
            return True
        else:
            logger.warning(f"⚠ {owner}/{name} already exists, removing and re-cloning")
            import shutil
            shutil.rmtree(repo_dir, ignore_errors=True)

    # Clone URL
    clone_url = f"https://github.com/{owner}/{name}.git"

    logger.info(f"📥 Cloning {owner}/{name}...")

    try:
        # Use git clone (full clone, not shallow)
        # We need full history for SWE-bench to checkout specific commits
        result = subprocess.run(
            ["git", "clone", clone_url, str(repo_dir)],
            capture_output=True,
            text=True,
            timeout=600  # 10 minute timeout
        )

        if result.returncode == 0:
            logger.info(f"✅ Successfully cloned {owner}/{name}")
            return True
        else:
            logger.error(f"❌ Failed to clone {owner}/{name}: {result.stderr}")
            return False

    except subprocess.TimeoutExpired:
        logger.error(f"❌ Clone timeout for {owner}/{name} (>10 minutes)")
        return False
    except FileNotFoundError:
        logger.error("❌ git command not found. Please install git.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ Error cloning {owner}/{name}: {e}")
        return False


def main():
    """Main entry point."""
    args = parse_args()

    # Create repos directory
    repos_dir = Path(args.repos_dir)
    repos_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Repository storage directory: {repos_dir}")

    # Load unique repositories from dataset
    repos = load_unique_repos(split=args.split)

    # Clone each repository
    logger.info(f"Starting to clone {len(repos)} repositories...")
    logger.info("This may take a while depending on repository sizes and network speed.")

    successful = 0
    failed = 0
    skipped = 0

    for i, (owner, name) in enumerate(repos, 1):
        logger.info(f"\n[{i}/{len(repos)}] Processing {owner}/{name}")

        success = clone_repository(owner, name, repos_dir, skip_existing=args.skip_existing)

        if success:
            # Check if it was skipped or cloned
            repo_dir = repos_dir / f"{owner}__{name}"
            if repo_dir.exists() and args.skip_existing:
                skipped += 1
            else:
                successful += 1
        else:
            failed += 1

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total repositories: {len(repos)}")
    logger.info(f"Successfully cloned: {successful}")
    logger.info(f"Skipped (already exist): {skipped}")
    logger.info(f"Failed: {failed}")
    logger.info(f"\nRepositories stored in: {repos_dir}")

    if failed > 0:
        logger.warning(f"\n⚠ {failed} repositories failed to clone. You may need to clone them manually.")

    # Print environment variable instructions
    logger.info("\n" + "=" * 60)
    logger.info("NEXT STEPS")
    logger.info("=" * 60)
    logger.info(f"Set this environment variable to use pre-cloned repositories:\n")
    logger.info(f"  export SWEBENCH_SOURCE_REPOS_DIR={repos_dir}")
    logger.info(f"\nOr add to your .env file:")
    logger.info(f"  echo 'SWEBENCH_SOURCE_REPOS_DIR={repos_dir}' >> .env")
    logger.info(f"\nThen run your evaluation:")
    logger.info(f"  python run_swebench.py --max-instances 10")

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
