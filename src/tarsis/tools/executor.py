"""
ToolExecutor - Coordinates tool execution using the coordinator pattern.

This module manages tool registration, lookup, and execution.
"""

import logging
from typing import Dict, List, Any, Optional
from .base import IToolHandler, ToolDefinition, ToolResponse, ToolCategory

logger = logging.getLogger(__name__)


class ToolExecutor:
    """
    Coordinates tool execution for the agent.

    Responsibilities:
    1. Register tool handlers
    2. Provide tool definitions to LLM
    3. Route tool calls to appropriate handlers
    4. Handle execution errors gracefully
    """

    def __init__(self):
        self._handlers: Dict[str, IToolHandler] = {}
        self._handlers_by_category: Dict[ToolCategory, List[IToolHandler]] = {
            category: [] for category in ToolCategory
        }

    def register(self, handler: IToolHandler) -> None:
        """
        Register a tool handler.

        Args:
            handler: Tool handler to register

        Raises:
            ValueError if a handler with the same name already exists
        """
        if handler.name in self._handlers:
            raise ValueError(f"Tool handler '{handler.name}' is already registered")

        self._handlers[handler.name] = handler
        self._handlers_by_category[handler.category].append(handler)
        logger.debug(f"Registered tool: {handler.name} (category: {handler.category.value})")

    def register_multiple(self, handlers: List[IToolHandler]) -> None:
        """Register multiple tool handlers at once"""
        for handler in handlers:
            self.register(handler)

    def get_tool_definitions(self, categories: Optional[List[ToolCategory]] = None) -> List[ToolDefinition]:
        """
        Get tool definitions for the LLM.

        Args:
            categories: Optional filter by categories. If None, returns all tools.

        Returns:
            List of tool definitions
        """
        if categories is None:
            # Return all tools
            return [handler.get_definition() for handler in self._handlers.values()]

        # Filter by categories
        definitions = []
        for category in categories:
            for handler in self._handlers_by_category.get(category, []):
                definitions.append(handler.get_definition())

        return definitions

    def get_tool_definitions_for_llm(
        self,
        categories: Optional[List[ToolCategory]] = None,
        context: Any = None
    ) -> List[Dict[str, Any]]:
        """
        Get tool definitions formatted for LLM API (Anthropic format).

        Args:
            categories: Optional filter by categories
            context: Task context (used to check evaluation mode)

        Returns:
            List of tool objects with name, description, and input_schema.
        """
        definitions = self.get_tool_definitions(categories)

        # Evaluation mode: filter out GitHub API tools
        if context and hasattr(context, 'config') and context.config.evaluation_mode:
            filtered_definitions = []
            excluded_tool_names = ["discover_relevant_files"]

            for tool in definitions:
                handler = self._handlers.get(tool.name)
                if handler:
                    if tool.name == "read_issue":
                        filtered_definitions.append(tool)
                    elif handler.category == ToolCategory.GITHUB:
                        logger.debug(f"Evaluation mode: Excluding GitHub tool '{tool.name}'")
                        continue
                    elif tool.name in excluded_tool_names:
                        logger.debug(f"Evaluation mode: Excluding tool '{tool.name}'")
                        continue
                    else:
                        filtered_definitions.append(tool)

            logger.info(f"Evaluation mode: Offering {len(filtered_definitions)} tools")
            definitions = filtered_definitions

        # Gemini: reduce tool count for better function calling
        if context and hasattr(context, 'llm_provider'):
            provider = context.llm_provider
            if hasattr(provider, 'model_id') and provider.model_id and 'gemini' in provider.model_id.lower():
                evaluation_mode = (context and hasattr(context, 'config') and context.config.evaluation_mode)

                if evaluation_mode:
                    essential_tools = {
                        "read_file", "edit_file", "search_files", "search_code",
                        "grep_pattern", "create_plan", "attempt_completion"
                    }
                else:
                    essential_tools = {
                        "read_file", "edit_file", "search_files", "search_code",
                        "grep_pattern", "run_validation", "create_plan", "attempt_completion"
                    }

                gemini_filtered = [tool for tool in definitions if tool.name in essential_tools]
                excluded_count = len(definitions) - len(gemini_filtered)

                if excluded_count > 0:
                    logger.info(f"Gemini: Offering {len(gemini_filtered)} essential tools")
                    definitions = gemini_filtered

        # Format tools for LLM
        formatted_tools = []
        for tool in definitions:
            tool_dict = {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema
            }

            evaluation_mode = (context and hasattr(context, 'config') and context.config.evaluation_mode)

            if tool.name == "attempt_completion" and evaluation_mode:
                tool_dict["description"] = """Use this tool when you believe you have successfully completed the task.

This will:
1. End the agent loop
2. Return control to the evaluation harness
3. Provide a summary of what was accomplished

🚨 EVALUATION MODE - Use this when:
- The bug fix has been implemented in the source code
- Validation has passed (run_validation returned success)
- You are confident the implementation addresses the issue

DO NOT wait for:
- Pull request creation (not applicable in evaluation mode)
- Git commits (handled automatically by evaluation harness)
- Additional tests beyond what was requested in the problem statement

If you're unsure or blocked, continue working on the fix."""

            elif tool.name == "run_validation" and evaluation_mode:
                tool_dict["description"] = """Run validation on your code changes to verify the bug fix works.

🚨 EVALUATION MODE - Simplified validation:
- Tests are NOT required (unless explicitly requested in the problem statement)
- Validation passes if the fix doesn't break existing functionality
- Use this to confirm your changes work correctly

**How to use in evaluation mode:**
Call without parameters - it will automatically handle missing tests gracefully:
```
run_validation()
```

**What it does:**
1. Runs existing tests if available
2. If no tests: performs syntax checking and static analysis
3. Returns success if no errors are found

**When to use:**
- After implementing the bug fix
- Before calling attempt_completion
- To verify your changes don't introduce new errors

The validation will pass even without formal tests - we just need to ensure the code is syntactically correct and the fix is implemented."""

            formatted_tools.append(tool_dict)

        return formatted_tools

    async def execute(self, tool_use: Any, context: Any) -> ToolResponse:
        """
        Execute a tool by routing to the appropriate handler.

        Args:
            tool_use: ToolUse object with name and input
            context: Execution context (TaskConfig, etc.)

        Returns:
            ToolResponse from the handler

        Raises:
            ValueError if tool not found
            Exception if execution fails
        """
        tool_name = tool_use.name
        tool_input = tool_use.input

        logger.debug(f"Executing tool: {tool_name}")
        logger.debug(f"Tool input: {tool_input}")

        # Lookup handler
        handler = self._handlers.get(tool_name)
        if not handler:
            logger.error(f"Tool not found: {tool_name}")
            raise ValueError(
                f"Unknown tool: {tool_name}. Available tools: {list(self._handlers.keys())}"
            )

        available_tools = self.get_tool_definitions_for_llm(context=context)
        available_tool_names = {tool["name"] for tool in available_tools}

        if tool_name not in available_tool_names:
            logger.warning(f"Tool '{tool_name}' not available in current context")
            from .base import ToolResponse
            return ToolResponse(
                content=f"Error: Tool '{tool_name}' is not available in the current context (evaluation mode). Available tools: {', '.join(sorted(available_tool_names))}",
                metadata={"error": True, "tool_name": tool_name, "context": "evaluation_mode_restriction"}
            )

        # Validate input
        try:
            handler.validate_input(tool_input)
        except Exception as e:
            logger.error(f"Tool input validation failed for {tool_name}: {e}")
            raise ValueError(f"Invalid input for tool '{tool_name}': {str(e)}")

        # Execute tool
        try:
            result = await handler.execute(tool_input, context)

            if result.metadata and result.metadata.get("error"):
                logger.warning(f"Tool {tool_name} completed with error: {result.content}")
            else:
                content_preview = str(result.content)[:200]
                logger.debug(f"Tool {tool_name} completed. Preview: {content_preview}")

            return result
        except Exception as e:
            logger.error(f"Tool {tool_name} execution failed: {e}", exc_info=True)
            raise Exception(f"Tool '{tool_name}' execution failed: {str(e)}") from e

    def has_tool(self, tool_name: str) -> bool:
        """Check if a tool is registered"""
        return tool_name in self._handlers

    def get_tool_names(self) -> List[str]:
        """Get list of all registered tool names"""
        return list(self._handlers.keys())

    def get_tools_by_category(self, category: ToolCategory) -> List[IToolHandler]:
        """Get all tools in a specific category"""
        return self._handlers_by_category.get(category, [])

    def clear(self) -> None:
        """Clear all registered tools (mainly for testing)"""
        self._handlers.clear()
        for category in ToolCategory:
            self._handlers_by_category[category].clear()
