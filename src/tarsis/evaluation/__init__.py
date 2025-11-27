"""
SWE-bench evaluation module.

This module provides functionality to evaluate Tarsis on the SWE-bench dataset.
"""

from .swebench_loader import load_swebench_dataset, SWEBenchInstance
from .patch_generator import generate_patch, validate_patch, get_patch_stats
from .result_writer import ResultWriter
from .swebench_runner import run_swebench_evaluation, run_instance

__all__ = [
    "load_swebench_dataset",
    "SWEBenchInstance",
    "generate_patch",
    "validate_patch",
    "get_patch_stats",
    "ResultWriter",
    "run_swebench_evaluation",
    "run_instance"
]
