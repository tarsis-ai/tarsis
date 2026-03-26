"""GitHub issue tool handler."""

from typing import Any

from ..base import BaseToolHandler, ToolCategory, ToolDefinition, ToolResponse
from ._helpers import _get_github_client_from_context


class ReadIssueHandler(BaseToolHandler):
    """Tool to read GitHub issue details and comments"""

    @property
    def name(self) -> str:
        return "read_issue"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.GITHUB

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="Read a GitHub issue's title, description, and comments. Use this to understand what needs to be implemented.",
            input_schema={
                "type": "object",
                "properties": {
                    "issue_number": {
                        "type": "integer",
                        "description": "The GitHub issue number to read",
                    }
                },
                "required": ["issue_number"],
            },
            category=self.category,
        )

    async def execute(self, input_data: dict[str, Any], context: Any) -> ToolResponse:
        """Execute: Read issue details"""
        github = _get_github_client_from_context(self)

        try:
            issue_number = input_data["issue_number"]

            # Fetch issue details and comments
            issue = await github.get_issue(issue_number)
            comments = await github.get_issue_comments(issue_number)

            # Format response
            result = f"""# Issue #{issue_number}: {issue.title}

## Description
{issue.body}

## Comments
"""
            if comments:
                for i, comment in enumerate(comments, 1):
                    result += f"\n### Comment {i}\n{comment}\n"
            else:
                result += "\nNo comments yet."

            return self._success_response(result)

        except Exception as e:
            return self._error_response(e)
