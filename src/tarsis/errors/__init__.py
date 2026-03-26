"""
Error handling and formatting for Tarsis.
"""

from .categories import ErrorCategory, categorize_error
from .formatter import ErrorFormatter, format_error_for_user

__all__ = ["ErrorCategory", "ErrorFormatter", "categorize_error", "format_error_for_user"]
