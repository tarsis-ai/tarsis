#!/usr/bin/env python
"""
SWE-bench Evaluation Runner

Run Tarsis on SWE-bench Lite dataset for automated evaluation.

Usage:
    python run_swebench.py --max-instances 10
    python run_swebench.py --instances sympy__sympy-20590,django__django-12345
    python run_swebench.py --resume
"""

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("Warning: python-dotenv not installed. Environment variables must be set manually.")
    print("Install with: pip install python-dotenv")

from tarsis.evaluation import run_swebench_evaluation

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('swebench_run.log')
    ]
)

logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Tarsis on SWE-bench Lite dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run on first 10 instances (for testing)
  python run_swebench.py --max-instances 10

  # Run on specific instances
  python run_swebench.py --instances sympy__sympy-20590,django__django-12345

  # Resume from previous run
  python run_swebench.py --resume --output predictions.jsonl

  # Run all instances (534 in SWE-bench Lite)
  python run_swebench.py --output swebench_predictions.jsonl

  # Increase timeout for complex instances
  python run_swebench.py --timeout 3600 --max-instances 50
"""
    )

    parser.add_argument(
        "--output",
        type=str,
        default="swebench_predictions.jsonl",
        help="Output path for predictions JSONL file (default: swebench_predictions.jsonl)"
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default="tarsis",
        help="Model identifier for predictions (default: tarsis)"
    )

    parser.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help="Maximum number of instances to process (default: all)"
    )

    parser.add_argument(
        "--instances",
        type=str,
        default=None,
        help="Comma-separated list of specific instance IDs to process"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-completed instances from output file"
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Timeout per instance in seconds (default: 1800 = 30 minutes)"
    )

    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )

    return parser.parse_args()


async def main():
    """Main entry point."""
    args = parse_args()

    # Set log level
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    # Parse instance IDs if provided
    instance_ids = None
    if args.instances:
        instance_ids = [id.strip() for id in args.instances.split(',')]
        logger.info(f"Running on specific instances: {instance_ids}")

    # Check environment variables
    if not os.getenv("GITHUB_TOKEN"):
        logger.error("GITHUB_TOKEN environment variable is required")
        sys.exit(1)

    if not os.getenv("LLM_PROVIDER"):
        logger.warning("LLM_PROVIDER not set, defaulting to 'anthropic'")

    # Run evaluation
    try:
        logger.info("="*80)
        logger.info("SWE-bench Evaluation Starting")
        logger.info(f"Output: {args.output}")
        logger.info(f"Model: {args.model_name}")
        if args.max_instances:
            logger.info(f"Max instances: {args.max_instances}")
        if instance_ids:
            logger.info(f"Specific instances: {len(instance_ids)}")
        logger.info(f"Resume: {args.resume}")
        logger.info(f"Timeout: {args.timeout}s per instance")
        logger.info("="*80)

        summary = await run_swebench_evaluation(
            output_path=args.output,
            model_name=args.model_name,
            max_instances=args.max_instances,
            instance_ids=instance_ids,
            resume=args.resume,
            timeout=args.timeout
        )

        logger.info("\n" + "="*80)
        logger.info("Evaluation Complete")
        logger.info("="*80)
        logger.info(f"Total predictions: {summary['total_predictions']}")
        logger.info(f"Successful: {summary['successful']}")
        logger.info(f"Empty/Failed: {summary['empty']}")
        logger.info(f"Output file: {args.output}")
        logger.info("="*80)

        # Show next steps
        logger.info("\nNext Steps:")
        logger.info(f"1. Review predictions: cat {args.output}")
        logger.info(f"2. Run SWE-bench evaluator:")
        logger.info(f"   python -m swebench.harness.run_evaluation \\")
        logger.info(f"       --dataset_name SWE-bench_Lite \\")
        logger.info(f"       --predictions_path {args.output} \\")
        logger.info(f"       --max_workers 4 \\")
        logger.info(f"       --run_id tarsis_evaluation")

    except KeyboardInterrupt:
        logger.warning("\nEvaluation interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"Evaluation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
