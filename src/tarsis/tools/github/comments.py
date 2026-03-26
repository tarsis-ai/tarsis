"""GitHub comment tool handler."""

from typing import Any

from ..base import BaseToolHandler, ToolCategory, ToolDefinition, ToolResponse
from ._helpers import _get_github_client_from_context


class PostCommentHandler(BaseToolHandler):
    """Tool to post a comment on an issue"""

    @property
    def name(self) -> str:
        return "post_comment"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.GITHUB

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="Post a comment on the GitHub issue. Use this to provide status updates or ask for clarification.",
            input_schema={
                "type": "object",
                "properties": {
                    "issue_number": {
                        "type": "integer",
                        "description": "The issue number to comment on",
                    },
                    "comment": {
                        "type": "string",
                        "description": "The comment text (supports Markdown)",
                    },
                },
                "required": ["issue_number", "comment"],
            },
            category=self.category,
        )

    async def execute(self, input_data: dict[str, Any], context: Any) -> ToolResponse:
        """Execute: Post a comment"""
        github = _get_github_client_from_context(self)

        try:
            issue_number = input_data["issue_number"]
            comment = input_data["comment"]

            await github.post_issue_comment(issue_number, comment)

            return self._success_response(f"Successfully posted comment to issue #{issue_number}")

        except Exception as e:
            return self._error_response(e)
