"""
SWE-bench evaluation runner.

Orchestrates batch evaluation of Tarsis on SWE-bench dataset.
"""

import asyncio
import logging
import os
import time
from typing import List, Optional
from pathlib import Path

from .swebench_loader import SWEBenchInstance, load_swebench_dataset
from .patch_generator import generate_patch, get_patch_stats
from .result_writer import ResultWriter
from ..agent.task import AgentTask
from ..repository.local import CloneManager
from ..llm import create_llm_provider
from ..tools import create_default_tool_executor

logger = logging.getLogger(__name__)


async def run_instance(
    instance: SWEBenchInstance,
    llm_provider,
    github_token: str,
    workspace_dir: Optional[str] = None,
    timeout: int = 1800  # 30 minutes default
) -> tuple[Optional[str], dict]:
    """
    Run Tarsis on a single SWE-bench instance.

    Args:
        instance: SWE-bench instance to process
        llm_provider: LLM provider for the agent
        github_token: GitHub token for API access
        workspace_dir: Directory for repository clone
        timeout: Maximum time in seconds

    Returns:
        Tuple of (patch_string, metadata_dict)
    """
    start_time = time.time()
    metadata = {
        "instance_id": instance.instance_id,
        "success": False,
        "error": None,
        "iterations": 0,
        "duration_seconds": 0
    }

    try:
        logger.info(f"\n{'='*80}")
        logger.info(f"Processing: {instance.instance_id}")
        logger.info(f"Repository: {instance.repo}")
        logger.info(f"Base commit: {instance.base_commit[:8]}")
        logger.info(f"{'='*80}\n")

        # Create clone manager for this instance
        source_repo_path = None
        source_repos_dir = os.getenv("SWEBENCH_SOURCE_REPOS_DIR")
        if source_repos_dir:
            # Expected structure: SWEBENCH_SOURCE_REPOS_DIR/owner__name/
            # Example: /tmp/swebench_repos/astropy__astropy/
            potential_source = Path(source_repos_dir) / f"{instance.repo_owner}__{instance.repo_name}"
            if potential_source.exists() and (potential_source / ".git").exists():
                source_repo_path = str(potential_source)
                logger.info(f"Using pre-cloned source repository: {source_repo_path}")
            else:
                logger.debug(f"Source repository not found at {potential_source}, will clone from GitHub")

        clone_manager = CloneManager(
            owner=instance.repo_owner,
            name=instance.repo_name,
            token=github_token,
            task_id=instance.instance_id,
            workspace_dir=workspace_dir,
            evaluation_mode=True,  # Prevents checkout/pull to preserve base_commit
            source_repo_path=source_repo_path  # Use pre-cloned repo if available
        )

        # Clone repository at base_commit
        logger.info(f"Cloning repository at {instance.base_commit[:8]}...")
        repo_path = await clone_manager.ensure_clone(shallow=False)

        # Checkout the specific base commit
        repo = clone_manager._repo
        repo.git.checkout(instance.base_commit)
        logger.info(f"Checked out commit {instance.base_commit[:8]}")

        # Create tool executor
        tool_executor = create_default_tool_executor()

        # Create task config for evaluation mode
        from ..agent.task import TaskConfig
        task_config = TaskConfig(
            issue_number=instance.issue_number,
            repo_owner=instance.repo_owner,
            repo_name=instance.repo_name,
            default_branch=instance.base_commit,  # Use base_commit as "branch"
            max_iterations=25,
            evaluation_mode=True
        )

        # Create agent task
        agent = AgentTask(
            config=task_config,
            llm_provider=llm_provider,
            tool_executor=tool_executor
        )

        # Override clone manager with our pre-configured one
        agent.clone_manager = clone_manager

        # Create prompt from problem statement
        # Be direct and concise for evaluation mode
        prompt_parts = [
            "🚨 CRITICAL: You are in EVALUATION MODE - Do NOT create reproduction scripts!",
            "",
            "🎯 YOUR TASK: Fix the bug described below by editing SOURCE CODE files only.",
            "",
            "=" * 80,
            "BUG DESCRIPTION (for reference - do NOT recreate the examples):",
            "=" * 80,
            "",
            instance.problem_statement
        ]

        # Add hints if available (they often contain crucial debugging info)
        if instance.hints_text and instance.hints_text.strip():
            prompt_parts.extend([
                "",
                "=" * 80,
                "ADDITIONAL CONTEXT:",
                "=" * 80,
                "",
                instance.hints_text,
            ])

        prompt_parts.extend([
            "",
            "=" * 80,
            "YOUR INSTRUCTIONS:",
            "=" * 80,
            "",
            "1. Locate buggy source code (search_files/search_code/read_file)",
            "2. Fix bug in source code ONLY (edit_file)",
            "3. Call attempt_completion when done",
            "",
            "🚫 FORBIDDEN:",
            "- Creating reproduction scripts (reproduce*.py, test*.py, etc.)",
            "- Running code or validation",
            "- Creating ANY new files except editing source code",
            "",
            "The bug description above includes reproduction examples for YOUR REFERENCE.",
            "Do NOT create those files - they are just showing what's broken.",
            "Your job: Find and fix the bug in the SOURCE CODE.",
        ])

        prompt = "\n".join(prompt_parts)

        # Run agent with timeout
        try:
            result = await asyncio.wait_for(
                agent.execute(prompt),
                timeout=timeout
            )

            metadata["iterations"] = getattr(agent, '_iteration_count', 0)
            metadata["success"] = result.get("success", False)

            if result.get("success"):
                logger.info(f"✅ Agent completed successfully")
            else:
                logger.warning(f"⚠️ Agent completed with issues: {result.get('message')}")
                metadata["error"] = result.get("message")

        except asyncio.TimeoutError:
            logger.error(f"❌ Timeout after {timeout}s")
            metadata["error"] = f"Timeout after {timeout}s"
            metadata["success"] = False

        # Generate patch from changes
        logger.info("Generating patch...")
        patch = generate_patch(repo_path, instance.base_commit)

        if patch:
            stats = get_patch_stats(patch)
            logger.info(
                f"Patch generated: {stats['files_changed']} files, "
                f"+{stats['additions']}/-{stats['deletions']} lines"
            )
            metadata["patch_stats"] = stats
        else:
            logger.warning("No patch generated (no changes)")
            metadata["patch_stats"] = {"files_changed": 0}

        # Cleanup
        await clone_manager.cleanup()

        metadata["duration_seconds"] = time.time() - start_time
        return patch, metadata

    except Exception as e:
        logger.exception(f"Error processing {instance.instance_id}: {e}")
        metadata["error"] = str(e)
        metadata["duration_seconds"] = time.time() - start_time
        return None, metadata


async def run_swebench_evaluation(
    output_path: str,
    model_name: str = "tarsis",
    max_instances: Optional[int] = None,
    instance_ids: Optional[List[str]] = None,
    resume: bool = True,
    timeout: int = 1800
) -> dict:
    """
    Run SWE-bench evaluation.

    Args:
        output_path: Path to output JSONL file
        model_name: Model identifier
        max_instances: Maximum instances to process
        instance_ids: Specific instances to process
        resume: Skip already-completed instances
        timeout: Timeout per instance (seconds)

    Returns:
        Summary statistics dictionary
    """
    logger.info("="*80)
    logger.info("SWE-bench Evaluation Starting")
    logger.info("="*80)

    # Load configuration
    llm_provider_name = os.getenv("LLM_PROVIDER", "anthropic")
    llm_model_id = os.getenv("LLM_MODEL_ID")  # Optional: override default model
    github_token = os.getenv("GITHUB_TOKEN")
    workspace_dir = os.getenv("SWEBENCH_WORKSPACE_DIR", "/tmp/swebench")

    if not github_token:
        raise ValueError("GITHUB_TOKEN environment variable is required")

    # Create LLM provider
    if llm_model_id:
        logger.info(f"Creating LLM provider: {llm_provider_name} (model: {llm_model_id})")
        llm_provider = create_llm_provider(llm_provider_name, model_id=llm_model_id)
    else:
        logger.info(f"Creating LLM provider: {llm_provider_name} (using default model)")
        llm_provider = create_llm_provider(llm_provider_name)

    # Load dataset
    logger.info("Loading SWE-bench Lite dataset...")
    instances = load_swebench_dataset(
        max_instances=max_instances,
        instance_ids=instance_ids
    )

    if not instances:
        raise ValueError("No instances loaded!")

    logger.info(f"Loaded {len(instances)} instances")

    # Create result writer
    writer = ResultWriter(output_path, model_name)

    # Resume: skip already-completed instances
    if resume:
        completed = writer.get_completed_instances()
        if completed:
            logger.info(f"Resuming: skipping {len(completed)} completed instances")
            instances = [inst for inst in instances if inst.instance_id not in completed]
            logger.info(f"{len(instances)} instances remaining")

    # Process instances
    logger.info(f"\nProcessing {len(instances)} instances...")
    logger.info(f"Output: {output_path}")
    logger.info(f"Timeout: {timeout}s per instance\n")

    for i, instance in enumerate(instances, 1):
        logger.info(f"\n[{i}/{len(instances)}] {instance.instance_id}")

        try:
            # Run instance
            patch, metadata = await run_instance(
                instance,
                llm_provider,
                github_token,
                workspace_dir,
                timeout
            )

            # Write prediction
            writer.write_prediction(
                instance.instance_id,
                patch,
                metadata
            )

            # Log progress
            summary = writer.get_summary()
            logger.info(
                f"Progress: {summary['total_predictions']}/{len(instances)} "
                f"(success={summary['successful']}, empty={summary['empty']})"
            )

        except Exception as e:
            logger.exception(f"Failed to process {instance.instance_id}: {e}")
            # Write empty prediction to mark as attempted
            writer.write_prediction(instance.instance_id, None, {
                "error": str(e),
                "success": False
            })

    # Final summary
    summary = writer.get_summary()
    logger.info("\n" + "="*80)
    logger.info("SWE-bench Evaluation Complete")
    logger.info("="*80)
    logger.info(f"Total predictions: {summary['total_predictions']}")
    logger.info(f"Successful: {summary['successful']}")
    logger.info(f"Empty/Failed: {summary['empty']}")
    logger.info(f"Output: {output_path}")
    logger.info("="*80 + "\n")

    return summary
