"""GitHub pull request tool handler."""

from typing import Any

from ..base import BaseToolHandler, ToolCategory, ToolDefinition, ToolResponse
from ._helpers import _get_github_client_from_context


class CreatePullRequestHandler(BaseToolHandler):
    """Tool to create a pull request"""

    @property
    def name(self) -> str:
        return "create_pull_request"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.GITHUB

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="""Create a pull request with your implementation. Use this after you've committed all changes.

⚠️ **IMPORTANT**: You MUST run `run_validation` before calling this tool to ensure code quality and catch errors (syntax errors, import issues, test failures, etc.). Creating a PR without validation wastes reviewer time and delays merges.""",
            input_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Pull request title"},
                    "body": {
                        "type": "string",
                        "description": "Pull request description (supports Markdown)",
                    },
                    "head_branch": {
                        "type": "string",
                        "description": "The branch with your changes",
                    },
                    "base_branch": {
                        "type": "string",
                        "description": "The branch to merge into (usually 'main' or 'master')",
                        "default": "main",
                    },
                },
                "required": ["title", "body", "head_branch"],
            },
            category=self.category,
        )

    async def execute(self, input_data: dict[str, Any], context: Any) -> ToolResponse:
        """Execute: Create a pull request"""
        # Check if validation was performed (context is AgentTask instance)
        validation_performed = getattr(context, "validation_performed", False)
        validation_passed = getattr(context, "validation_passed", False)

        if not validation_performed:
            # Validation not performed - return warning
            warning_msg = """⚠️ **WARNING: No Validation Performed**

You are attempting to create a pull request without running validation first.

**Why validation is critical:**
- Catches syntax errors (like incomplete code: `print(` instead of `print('Hello')`)
- Detects import/dependency issues
- Runs tests to ensure functionality works
- Checks code quality via linting

**What you should do:**
1. Use the `run_validation` tool to check your changes
2. Fix any errors found
3. Then create the pull request

**Do you want to proceed anyway?**
If you're certain the code is correct and this is a special case (e.g., docs-only change),
you can proceed. However, it's **strongly recommended** to validate first.

To proceed: Call this tool again after running validation."""

            return self._success_response(
                warning_msg,
                metadata={
                    "validation_performed": False,
                    "warning": True,
                    "recommended_action": "run_validation",
                },
            )

        github = _get_github_client_from_context(self)

        try:
            title = input_data["title"]
            body = input_data["body"]
            head_branch = input_data["head_branch"]
            base_branch = input_data.get("base_branch") or await github.get_default_branch()

            # Add validation status to PR body
            if validation_passed:
                body += "\n\n---\n✅ **Validation:** Passed\n"
            else:
                body += (
                    "\n\n---\n⚠️ **Validation:** Did not pass all checks (see logs for details)\n"
                )

            # Create PR
            pr = await github.create_pull_request(title, body, head_branch, base_branch)

            return self._success_response(
                f"Successfully created pull request: {pr.html_url}",
                metadata={"pr_number": pr.number, "pr_url": pr.html_url},
            )

        except Exception as e:
            return self._error_response(e)
