"""
AgentTask - Core agent loop implementation using a recursive pattern.

This module implements the main agentic loop that:
1. Maintains conversation history
2. Makes recursive LLM requests
3. Executes tools based on LLM responses
4. Manages task state and context
"""

import logging
import os
import uuid
from typing import Any

from ..llm.provider import ILLMProvider, Message
from ..tools.executor import ToolExecutor
from .context_tracker import ContextTracker
from .reflection import ReflectionTrigger
from .trial_executor import TrialExecutor
from .types import TaskConfig, TaskStatus, ToolResult, ToolUse

logger = logging.getLogger(__name__)


class AgentTask:
    """
    Core agent task that implements the recursive LLM loop pattern.

    This class manages:
    - Conversation history with the LLM
    - Tool execution coordination
    - Task state and progress tracking
    - Iteration limits and safety checks
    """

    def __init__(
        self,
        config: TaskConfig,
        llm_provider: ILLMProvider,
        tool_executor: ToolExecutor,
        state_manager: Any = None,
    ):
        self.config = config
        self.llm_provider = llm_provider
        self.tool_executor = tool_executor
        self.state_manager = state_manager

        # Task state
        self.status = TaskStatus.PENDING
        self.conversation_history: list[Message] = []
        self.iteration_count = 0
        self.consecutive_mistakes = 0
        self.consecutive_empty_responses = 0
        self.abort_requested = False

        # Context tracking (delegated)
        self.ctx = ContextTracker()

        # Convenience aliases so existing tool handlers / callers still work
        self.files_accessed = self.ctx.files_accessed
        self.files_modified = self.ctx.files_modified

        # Validation tracking
        self.validation_performed: bool = False
        self.validation_passed: bool = False
        self.last_validation_iteration: int | None = None

        # Local repository clone management
        self.clone_manager: Any | None = None
        self._initialize_clone_manager()

        # Reflexion framework state
        self.reflection_manager: Any | None = None
        self.reflection_config: Any | None = None
        self.reflection_mode: str = "within_task"
        self.trial_number: int = 0
        self.last_reflection_iteration: int | None = None
        self.completion_message: str | None = None
        self.original_task_description: str | None = None
        self._initialize_reflection_manager()

        # Trial executor (created lazily via property)
        self._trial_executor: TrialExecutor | None = None

    # ------------------------------------------------------------------
    # Properties proxied from ContextTracker
    # ------------------------------------------------------------------

    @property
    def branch_name(self) -> str | None:
        return self.ctx.branch_name

    @branch_name.setter
    def branch_name(self, value: str | None) -> None:
        self.ctx.branch_name = value

    @property
    def pr_url(self) -> str | None:
        return self.ctx.pr_url

    @pr_url.setter
    def pr_url(self, value: str | None) -> None:
        self.ctx.pr_url = value

    @property
    def tools_used_count(self) -> dict[str, int]:
        return self.ctx.tools_used_count

    # ------------------------------------------------------------------
    # Initialization helpers
    # ------------------------------------------------------------------

    def _initialize_clone_manager(self) -> None:
        """Initialize the clone manager for local repository operations."""
        try:
            from ..repository import CloneManager

            github_token = os.getenv("GITHUB_TOKEN")
            if not github_token:
                logger.warning("GITHUB_TOKEN not found - clone manager disabled")
                return

            task_id = str(uuid.uuid4())
            self.clone_manager = CloneManager(
                owner=self.config.repo_owner,
                name=self.config.repo_name,
                token=github_token,
                task_id=task_id,
            )
            logger.info(
                f"Clone manager initialized for "
                f"{self.config.repo_owner}/{self.config.repo_name}"
            )
        except ImportError as e:
            logger.warning(f"CloneManager not available: {e}")
            logger.info(
                "Install GitPython to enable local repository operations: "
                "pip install GitPython"
            )
        except Exception as e:
            logger.warning(f"Failed to initialize clone manager: {e}")

    def _initialize_reflection_manager(self) -> None:
        """Initialize the Reflexion framework for self-reflection and learning."""
        try:
            from .reflection import ReflectionConfig, ReflectionManager

            config = ReflectionConfig.from_env(os.environ)
            self.reflection_config = config

            if not config.enabled:
                logger.info("Reflexion framework disabled via configuration")
                return

            self.reflection_manager = ReflectionManager(
                llm_provider=self.llm_provider, config=config
            )
            self.reflection_mode = config.mode
            logger.info(f"Reflexion framework initialized (mode: {config.mode})")
        except ImportError as e:
            logger.warning(f"ReflectionManager not available: {e}")
        except Exception as e:
            logger.warning(f"Failed to initialize reflection manager: {e}")

    # ------------------------------------------------------------------
    # Main execution
    # ------------------------------------------------------------------

    async def execute(self, initial_prompt: str) -> dict[str, Any]:
        """
        Main entry point to execute the task.

        Supports multiple Reflexion modes:
        - within_task: Reflect during single task execution (default)
        - multi_trial: Trial-based learning with full resets
        - hybrid: Within-task first, escalate to multi-trial if needed
        """
        logger.info(f"Starting task execution for issue #{self.config.issue_number}")
        logger.debug(f"Initial prompt: {initial_prompt[:200]}...")

        self.original_task_description = initial_prompt

        try:
            if self.reflection_manager:
                await self.reflection_manager.initialize(
                    self.config.repo_owner, self.config.repo_name
                )

            mode = self.reflection_mode if self.reflection_manager else "standard"

            if mode == "multi_trial":
                logger.info("Executing in multi-trial Reflexion mode")
                return await self._get_trial_executor().execute_with_trials(
                    initial_prompt
                )

            elif mode == "hybrid":
                logger.info(
                    "Executing in hybrid Reflexion mode (within-task -> multi-trial)"
                )
                result = await self._execute_within_task(initial_prompt)

                if not self._is_trial_successful():
                    logger.info(
                        "Hybrid mode: Escalating to multi-trial after failure"
                    )
                    self._reset_for_next_trial()
                    self.trial_number = 1
                    return await self._get_trial_executor().execute_with_trials(
                        initial_prompt
                    )
                return result

            else:
                if mode == "within_task":
                    logger.info("Executing in within-task Reflexion mode")
                else:
                    logger.info("Executing in standard mode (Reflexion disabled)")
                return await self._execute_within_task(initial_prompt)

        except Exception as e:
            self.status = TaskStatus.FAILED
            logger.error(
                f"Task failed after {self.iteration_count} iterations: {e}",
                exc_info=True,
            )
            raise

        finally:
            if self.reflection_manager:
                try:
                    issue_number = str(self.config.issue_number)
                    await self.reflection_manager.finalize(
                        self.config.repo_owner, self.config.repo_name, issue_number
                    )
                except Exception as e:
                    logger.warning(f"Failed to finalize reflection manager: {e}")

            if self.clone_manager:
                try:
                    logger.info("Cleaning up local repository clone...")
                    await self.clone_manager.cleanup()
                except Exception as e:
                    logger.warning(f"Failed to cleanup clone: {e}")

    async def _execute_within_task(self, initial_prompt: str) -> dict[str, Any]:
        """Execute task in within-task mode (standard execution with reflection)."""
        self.status = TaskStatus.IN_PROGRESS
        user_content = self._build_initial_message(initial_prompt)
        await self._initiate_task_loop(user_content)

        self.status = TaskStatus.COMPLETED
        logger.info(
            f"Task completed successfully in {self.iteration_count} iterations"
        )
        return self._build_task_result()

    # ------------------------------------------------------------------
    # Core loop
    # ------------------------------------------------------------------

    async def _initiate_task_loop(self, user_content: Any) -> None:
        """
        Main task loop - recursively makes LLM requests and executes tools.

        This implements the core agentic pattern:
        1. Send message to LLM
        2. Parse response for tool uses
        3. Execute tools
        4. Send tool results back to LLM
        5. Repeat until completion or abort
        """
        next_user_content = user_content
        include_file_details = True

        while (
            not self.abort_requested
            and self.iteration_count < self.config.max_iterations
        ):
            if self.consecutive_mistakes >= self.config.max_consecutive_mistakes:
                if self.reflection_manager:
                    await self.reflection_manager.trigger_reflection(
                        trigger=ReflectionTrigger.CONSECUTIVE_MISTAKES,
                        context={
                            "mistake_count": self.consecutive_mistakes,
                            "recent_errors": ContextTracker.get_recent_errors(
                                self.conversation_history
                            ),
                            "iteration": self.iteration_count,
                            "pattern": "repeated_failures",
                        },
                        conversation_history=self.conversation_history,
                    )
                    self.last_reflection_iteration = self.iteration_count

                raise Exception(
                    f"Stopping: {self.consecutive_mistakes} consecutive mistakes. "
                    "Please review and provide guidance."
                )

            did_end_loop = await self._recursively_make_requests(
                next_user_content, include_file_details
            )
            include_file_details = False

            if did_end_loop:
                break
            else:
                next_user_content = [
                    {
                        "type": "text",
                        "text": (
                            "Please continue with the next step "
                            "or use the attempt_completion tool if you're done."
                        ),
                    }
                ]

        if self.iteration_count >= self.config.max_iterations:
            raise Exception(
                f"Task aborted: Reached maximum iteration limit "
                f"({self.config.max_iterations})"
            )

    async def _recursively_make_requests(
        self, user_content: Any, include_file_details: bool = False
    ) -> bool:
        """
        Make a single LLM request, execute tools, and handle responses.

        Returns:
            True if task loop should end (via attempt_completion), False otherwise
        """
        self.iteration_count += 1
        logger.info(
            f"=== Iteration {self.iteration_count}/{self.config.max_iterations} ==="
        )

        # REFLEXION: Periodic checkpoint reflection
        if (
            self.reflection_manager
            and self.iteration_count % 5 == 0
            and self.iteration_count != self.last_reflection_iteration
        ):
            await self.reflection_manager.trigger_reflection(
                trigger=ReflectionTrigger.PERIODIC,
                context={
                    "iteration": self.iteration_count,
                    "files_accessed": len(self.ctx.files_accessed),
                    "files_modified": len(self.ctx.files_modified),
                    "validation_performed": self.validation_performed,
                    "validation_passed": self.validation_passed,
                    "tools_used": self.ctx.format_tools_used(
                        self.conversation_history
                    ),
                },
                conversation_history=self.conversation_history,
            )
            self.last_reflection_iteration = self.iteration_count

        # Add user message to history
        self.conversation_history.append(
            Message(role="user", content=user_content)
        )

        # Build system prompt
        system_prompt = await self._build_system_prompt(include_file_details)
        logger.debug(f"System prompt length: {len(system_prompt)} chars")

        # Get tool definitions
        tools = self.tool_executor.get_tool_definitions_for_llm()
        logger.debug(f"Available tools: {len(tools)}")

        # Make LLM request
        logger.debug("Sending request to LLM...")
        assistant_message = await self.llm_provider.create_message(
            system_prompt=system_prompt,
            messages=self._format_messages_for_llm(),
            tools=tools,
        )

        logger.debug(
            f"Received LLM response: stop_reason={assistant_message.stop_reason}"
        )

        # Add assistant response to history
        self.conversation_history.append(
            Message(role="assistant", content=assistant_message.content)
        )

        # Parse and execute tools
        tool_uses = self._extract_tool_uses(assistant_message.content)

        logger.info(
            f"Iteration {self.iteration_count}: "
            f"Extracted {len(tool_uses)} tool uses"
        )
        if tool_uses:
            for tool_use in tool_uses:
                logger.info(f"  - Tool: {tool_use.name}")
        else:
            logger.warning(
                f"No tools extracted from response. "
                f"Content type: {type(assistant_message.content)}"
            )
            logger.warning(f"{assistant_message.content}")
            if isinstance(assistant_message.content, list):
                for i, block in enumerate(assistant_message.content):
                    if isinstance(block, dict):
                        logger.debug(
                            f"  Content block {i}: type={block.get('type')}, "
                            f"keys={list(block.keys())}"
                        )
                        if block.get("type") == "text":
                            logger.debug(
                                f"    Text preview: {block.get('text', '')[:200]}"
                            )

        if not tool_uses:
            self.consecutive_empty_responses += 1
            logger.warning(
                f"Consecutive empty responses: {self.consecutive_empty_responses}"
            )

            MAX_EMPTY_RESPONSES = 5
            if self.consecutive_empty_responses >= MAX_EMPTY_RESPONSES:
                logger.error(
                    f"Model appears stuck - {MAX_EMPTY_RESPONSES} "
                    "consecutive empty responses. Aborting."
                )
                raise Exception(
                    f"Task aborted: Model returned {MAX_EMPTY_RESPONSES} "
                    "consecutive empty responses. "
                    "This usually indicates the model is stuck or confused. "
                    "Try using a different LLM provider or model."
                )
            return False

        # Reset consecutive empty responses counter when tools are used
        self.consecutive_empty_responses = 0

        # Execute tools and collect results
        tool_results = []
        did_use_attempt_completion = False

        for tool_use in tool_uses:
            if tool_use.name == "attempt_completion":
                if await self._handle_attempt_completion(tool_use):
                    did_use_attempt_completion = True
                continue

            # Execute tool
            try:
                logger.debug(f"Executing tool: {tool_use.name}")
                result = await self.tool_executor.execute(tool_use, self)
                tool_results.append(
                    ToolResult(
                        tool_use_id=tool_use.id,
                        content=result.content,
                        is_error=False,
                    )
                )

                self.consecutive_mistakes = 0
                logger.debug(f"Tool {tool_use.name} executed successfully")
                self.ctx.record_tool_use(tool_use.name)
                self.ctx.update_from_tool_result(tool_use.name, result)

                # Track validation state
                if tool_use.name == "run_validation":
                    self.validation_performed = True
                    self.last_validation_iteration = self.iteration_count
                    result_str = str(result.content).lower()
                    self.validation_passed = (
                        "passed" in result_str
                        or "success" in result_str
                        or "skipped" in result_str
                    )
                    logger.info(
                        f"Validation performed: passed={self.validation_passed}"
                    )

                    if not self.validation_passed and self.reflection_manager:
                        await self.reflection_manager.trigger_reflection(
                            trigger=ReflectionTrigger.VALIDATION_FAILURE,
                            context={
                                "validation_result": (
                                    result.metadata
                                    if hasattr(result, "metadata")
                                    else {}
                                ),
                                "iteration": self.iteration_count,
                                "files_modified": list(self.ctx.files_modified),
                                "validation_summary": str(result.content)[:500],
                                "failed_tests": str(result.content)[:1000],
                                "lint_issues": "See validation summary",
                                "static_errors": "See validation summary",
                            },
                            conversation_history=self.conversation_history,
                        )
                        self.last_reflection_iteration = self.iteration_count

                # Reset validation state if files are modified after validation
                if tool_use.name in [
                    "modify_file",
                    "commit_changes",
                    "modify_files_local",
                ] and self.validation_performed:
                    logger.info(
                        "Files modified after validation - validation state reset"
                    )
                    self.validation_performed = False
                    self.validation_passed = False

            except Exception as e:
                logger.warning(f"Tool {tool_use.name} failed: {e}")
                error_message = f"Tool execution failed: {e!s}"
                tool_results.append(
                    ToolResult(
                        tool_use_id=tool_use.id,
                        content=error_message,
                        is_error=True,
                    )
                )

                self.consecutive_mistakes += 1
                logger.warning(
                    f"Consecutive mistakes: "
                    f"{self.consecutive_mistakes}/"
                    f"{self.config.max_consecutive_mistakes}"
                )

                if self.reflection_manager:
                    await self.reflection_manager.trigger_reflection(
                        trigger=ReflectionTrigger.TOOL_ERROR,
                        context={
                            "tool_name": tool_use.name,
                            "error_message": str(e),
                            "error_type": type(e).__name__,
                            "tool_input": str(tool_use.input)[:500],
                            "iteration": self.iteration_count,
                            "consecutive_mistakes": self.consecutive_mistakes,
                        },
                        conversation_history=self.conversation_history,
                    )
                    self.last_reflection_iteration = self.iteration_count

        if tool_results and not did_use_attempt_completion:
            self.conversation_history.append(
                Message(
                    role="user",
                    content=self._format_tool_results(tool_results),
                )
            )

        return did_use_attempt_completion

    async def _handle_attempt_completion(self, tool_use: ToolUse) -> bool:
        """Handle the attempt_completion tool. Returns True if task is complete."""
        if self.reflection_manager and self.reflection_config.trigger_pre_completion:
            logger.info("Triggering pre-completion verification reflection")

            await self.reflection_manager.trigger_reflection(
                trigger=ReflectionTrigger.PRE_COMPLETION,
                context={
                    "original_task": self.original_task_description,
                    "iterations_used": self.iteration_count,
                    "files_modified": list(self.ctx.files_modified),
                    "validation_performed": self.validation_performed,
                    "validation_passed": self.validation_passed,
                    "tools_used": dict(self.ctx.tools_used_count),
                    "modified_files_list": (
                        "\n".join(f"- {f}" for f in self.ctx.files_modified)
                        if self.ctx.files_modified
                        else "None"
                    ),
                    "completion_message": tool_use.input.get(
                        "result", "Task completed"
                    ),
                },
                conversation_history=self.conversation_history,
            )
            self.last_reflection_iteration = self.iteration_count

            if self.reflection_manager.memory.entries:
                latest = self.reflection_manager.memory.entries[-1]
                reflection_text = latest.insight.lower()

                incomplete_indicators = [
                    "incomplete",
                    "missing",
                    "not created",
                    "haven't",
                    "did not",
                    "didn't",
                    "should have",
                    "need to",
                    "required but",
                    "not all",
                    "partially",
                ]

                if any(ind in reflection_text for ind in incomplete_indicators):
                    logger.warning(
                        "Pre-completion verification detected "
                        "incomplete requirements"
                    )
                    self.conversation_history.append(
                        Message(
                            role="user",
                            content=[
                                {
                                    "type": "text",
                                    "text": (
                                        "**Task Not Yet Complete**\n\n"
                                        "Your pre-completion verification "
                                        "revealed that the task is INCOMPLETE:\n\n"
                                        f"{latest.insight}\n\n"
                                        "**You must address these missing "
                                        "requirements before calling "
                                        "attempt_completion again.**\n\n"
                                        "Please continue working on the task."
                                    ),
                                }
                            ],
                        )
                    )
                    return False
                else:
                    logger.info(
                        "Pre-completion verification passed - "
                        "all requirements met"
                    )

        self.completion_message = tool_use.input.get("result", "Task completed")
        logger.info(f"Task completion requested: {self.completion_message}")
        return True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_initial_message(self, prompt: str) -> list[dict[str, str]]:
        """Build the initial user message content."""
        return [{"type": "text", "text": prompt}]

    async def _build_system_prompt(
        self, include_file_details: bool = False
    ) -> str:
        """Build the system prompt for the LLM using the modular prompt builder."""
        from ..prompts import PromptBuilder

        builder = PromptBuilder()

        builder.add_context_section(
            "TASK_CONTEXT",
            f"""## Current Task

**Repository**: {self.config.repo_owner}/{self.config.repo_name}
**Issue**: #{self.config.issue_number}
**Branch**: {self.branch_name or "Not created yet"}
**Iteration**: {self.iteration_count}/{self.config.max_iterations}
""",
        )

        if include_file_details and self.ctx.files_accessed:
            file_list = "\n".join(f"- {f}" for f in self.ctx.files_accessed)
            builder.add_context_section(
                "FILE_CONTEXT",
                f"""## Files Accessed
{file_list}
""",
            )

        if (
            self.reflection_manager
            and self.reflection_manager.has_reflections()
        ):
            reflection_context = (
                self.reflection_manager.memory.format_for_prompt()
            )
            builder.add_context_section(
                "LEARNING_FROM_EXPERIENCE", reflection_context
            )

        return builder.build()

    def _format_messages_for_llm(self) -> list[dict[str, Any]]:
        """Format conversation history for LLM API."""
        return [
            {"role": msg.role, "content": msg.content}
            for msg in self.conversation_history
        ]

    def _extract_tool_uses(self, content: Any) -> list[ToolUse]:
        """Extract tool use requests from assistant message content."""
        tool_uses = []

        if isinstance(content, str):
            return tool_uses

        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tool_uses.append(
                        ToolUse(
                            id=block.get("id", ""),
                            name=block.get("name", ""),
                            input=block.get("input", {}),
                        )
                    )

        return tool_uses

    def _format_tool_results(
        self, results: list[ToolResult]
    ) -> list[dict[str, Any]]:
        """Format tool results as user message content."""
        return [
            {
                "type": "tool_result",
                "tool_use_id": result.tool_use_id,
                "content": result.content,
                "is_error": result.is_error,
            }
            for result in results
        ]

    def _build_task_result(self) -> dict[str, Any]:
        """Build the final task result."""
        return {
            "status": self.status.value,
            "iterations": self.iteration_count,
            "files_modified": list(self.ctx.files_modified),
            "branch_name": self.branch_name,
            "pr_url": self.pr_url,
            "completion_message": getattr(self, "completion_message", ""),
        }

    def _is_trial_successful(self) -> bool:
        """Determine if current trial succeeded."""
        success_criteria = [
            self.status == TaskStatus.COMPLETED
            or self.completion_message is not None,
            self.validation_passed or not self.validation_performed,
            not self.abort_requested,
        ]
        return all(success_criteria)

    def _reset_for_next_trial(self) -> None:
        """Reset state between trials while preserving learning."""
        logger.info(f"Resetting for trial {self.trial_number + 1}")

        self.conversation_history = []
        self.iteration_count = 0
        self.consecutive_mistakes = 0
        self.ctx.reset()
        # Re-alias after reset
        self.files_accessed = self.ctx.files_accessed
        self.files_modified = self.ctx.files_modified
        self.validation_performed = False
        self.validation_passed = False
        self.last_validation_iteration = None
        self.last_reflection_iteration = None
        self.completion_message = None
        self.abort_requested = False
        self.status = TaskStatus.PENDING

        logger.debug("State reset complete, reflections preserved")

    def _get_trial_executor(self) -> TrialExecutor:
        """Lazily create the trial executor."""
        if self._trial_executor is None:
            self._trial_executor = TrialExecutor(self)
        return self._trial_executor

    def abort(self) -> None:
        """Request task abort."""
        self.abort_requested = True
        self.status = TaskStatus.ABORTED
