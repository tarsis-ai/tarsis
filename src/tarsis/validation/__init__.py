"""
Validation module for testing and code quality checks.

Provides multi-tier validation:
1. Automated tests (preferred)
2. Static analysis (fallback)
3. Linting (second fallback)
4. Syntax checking (always available)
5. Dependency validation (supplementary)

Features:
- Test framework detection
- Validation tier detection
- Test execution
- Static analysis
- Linting
- Syntax checking
- User interaction for repos without tests
- Validation orchestration
- Result reporting
- Dependency/import validation
"""

# Detection
# Dependency validation
from .dependency_validator import DependencyIssue, DependencyResult, DependencyValidator
from .detector import (
    TestDetectionResult,
    TestFrameworkDetector,
    ValidationTier,
    ValidationTierDetector,
)
from .linter import Linter

# User interaction
from .no_tests_handler import NoTestsConfig, NoTestsDecision, NoTestsHandler

# Orchestration
from .orchestrator import ValidationOrchestrator

# Reporting
from .reporter import ValidationReporter

# Result types
from .result_types import (
    AnalysisIssue,
    AnalysisResult,
    LintIssue,
    LintResult,
    SyntaxError,
    SyntaxResult,
    TestFailure,
    TestResult,
    ValidationResult,
    ValidationStatus,
)

# Execution
from .runner import TestRunner
from .static_analyzer import StaticAnalyzer
from .syntax_checker import SyntaxChecker

__all__ = [
    # Detection
    "TestFrameworkDetector",
    "ValidationTierDetector",
    "TestDetectionResult",
    "ValidationTier",
    # Result types
    "ValidationResult",
    "ValidationStatus",
    "TestResult",
    "AnalysisResult",
    "LintResult",
    "SyntaxResult",
    "TestFailure",
    "AnalysisIssue",
    "LintIssue",
    "SyntaxError",
    # User interaction
    "NoTestsHandler",
    "NoTestsDecision",
    "NoTestsConfig",
    # Orchestration
    "ValidationOrchestrator",
    # Reporting
    "ValidationReporter",
    # Execution
    "TestRunner",
    "StaticAnalyzer",
    "Linter",
    "SyntaxChecker",
    # Dependency validation
    "DependencyValidator",
    "DependencyResult",
    "DependencyIssue",
]
