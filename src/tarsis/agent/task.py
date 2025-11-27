"""
AgentTask - Core agent loop implementation using a recursive pattern.

This module implements the main agentic loop that:
1. Maintains conversation history
2. Makes recursive LLM requests
3. Executes tools based on LLM responses
4. Manages task state and context
"""

import json
import logging
import os
import uuid
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class TaskStatus(Enum):
    """Task execution status"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"


@dataclass
class TaskConfig:
    """Configuration for a task execution"""
    issue_number: int
    repo_owner: str
    repo_name: str
    default_branch: str
    max_iterations: int = 25
    max_consecutive_mistakes: int = 3
    auto_approve: bool = False
    evaluation_mode: bool = False


@dataclass
class Message:
    """Represents a message in the conversation history"""
    role: str  # "user", "assistant", "system"
    content: Any  # Can be string or list of content blocks


@dataclass
class ToolUse:
    """Represents a tool use request from the LLM"""
    id: str
    name: str
    input: Dict[str, Any]


@dataclass
class ToolResult:
    """Represents the result of a tool execution"""
    tool_use_id: str
    content: Any
    is_error: bool = False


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
        llm_provider: Any,
        tool_executor: Any,
        state_manager: Any = None
    ):
        self.config = config
        self.llm_provider = llm_provider
        self.tool_executor = tool_executor
        self.state_manager = state_manager

        # Task state
        self.status = TaskStatus.PENDING
        self.conversation_history: List[Message] = []
        self.iteration_count = 0
        self.consecutive_mistakes = 0
        self.consecutive_empty_responses = 0  # Track empty responses to detect stuck state
        self.abort_requested = False

        # Context tracking
        self.files_accessed: set = set()
        self.files_modified: set = set()
        self.files_truncated: set = set()  # Track files that were truncated (to block re-reading)
        self.branch_name: Optional[str] = None
        self.pr_url: Optional[str] = None
        self.tools_used_count: Dict[str, int] = {}
        self.file_edit_history: Dict[str, List[Dict[str, Any]]] = {}

        # Validation tracking
        self.validation_performed: bool = False
        self.validation_passed: bool = False
        self.last_validation_iteration: Optional[int] = None

        # Local repository clone management
        self.clone_manager: Optional[Any] = None
        self._initialize_clone_manager()

        # Reflexion framework state
        self.reflection_manager: Optional[Any] = None
        self.reflection_config: Optional[Any] = None
        self.reflection_mode: str = "within_task"
        self.trial_number: int = 0
        self.last_reflection_iteration: Optional[int] = None
        self.completion_message: Optional[str] = None
        self.original_task_description: Optional[str] = None
        self._initialize_reflection_manager()

    def _initialize_clone_manager(self) -> None:
        """Initialize the clone manager for local repository operations."""
        try:
            from ..repository import CloneManager

            # Get GitHub token from environment
            github_token = os.getenv("GITHUB_TOKEN")
            if not github_token:
                logger.warning("GITHUB_TOKEN not found - clone manager disabled")
                return

            # Create clone manager with unique task ID
            task_id = str(uuid.uuid4())
            self.clone_manager = CloneManager(
                owner=self.config.repo_owner,
                name=self.config.repo_name,
                token=github_token,
                task_id=task_id
            )
            logger.info(f"Clone manager initialized for {self.config.repo_owner}/{self.config.repo_name}")
        except ImportError as e:
            logger.warning(f"CloneManager not available: {e}")
            logger.info("Install GitPython to enable local repository operations: pip install GitPython")
        except Exception as e:
            logger.warning(f"Failed to initialize clone manager: {e}")

    def _initialize_reflection_manager(self) -> None:
        """Initialize the Reflexion framework for self-reflection and learning."""
        try:
            from .reflection import ReflectionManager, ReflectionConfig

            # Load configuration from environment
            config = ReflectionConfig.from_env(os.environ)

            # Store config for access in tool handlers
            self.reflection_config = config

            # Skip initialization if disabled
            if not config.enabled:
                logger.info("Reflexion framework disabled via configuration")
                return

            # Create reflection manager
            self.reflection_manager = ReflectionManager(
                llm_provider=self.llm_provider,
                config=config
            )
            self.reflection_mode = config.mode

            logger.info(f"🧠 Reflexion framework initialized (mode: {config.mode})")
        except ImportError as e:
            logger.warning(f"ReflectionManager not available: {e}")
        except Exception as e:
            logger.warning(f"Failed to initialize reflection manager: {e}")

    async def execute(self, initial_prompt: str) -> Dict[str, Any]:
        """
        Main entry point to execute the task.

        Supports multiple Reflexion modes:
        - within_task: Reflect during single task execution (default)
        - multi_trial: Trial-based learning with full resets
        - hybrid: Within-task first, escalate to multi-trial if needed

        Args:
            initial_prompt: The initial user prompt (e.g., issue description)

        Returns:
            Dict containing task results (PR URL, files changed, etc.)
        """
        logger.info(f"Starting task execution for issue #{self.config.issue_number}")
        logger.debug(f"Initial prompt: {initial_prompt[:200]}...")

        self.original_task_description = initial_prompt

        try:
            if self.reflection_manager:
                await self.reflection_manager.initialize(
                    self.config.repo_owner,
                    self.config.repo_name
                )

            # Determine execution mode
            mode = self.reflection_mode if self.reflection_manager else "standard"

            if mode == "multi_trial":
                logger.info("🧠 Executing in multi-trial Reflexion mode")
                return await self.execute_with_trials(initial_prompt)

            elif mode == "hybrid":
                logger.info("🧠 Executing in hybrid Reflexion mode (within-task → multi-trial)")
                # Try within-task first
                result = await self._execute_within_task(initial_prompt)

                # If failed, escalate to multi-trial
                if not self._is_trial_successful():
                    logger.info("🔄 Hybrid mode: Escalating to multi-trial after failure")
                    self._reset_for_next_trial()
                    self.trial_number = 1  # First within-task counts as trial 1
                    return await self.execute_with_trials(initial_prompt)

                return result

            else:  # within_task or standard
                if mode == "within_task":
                    logger.info("🧠 Executing in within-task Reflexion mode")
                else:
                    logger.info("Executing in standard mode (Reflexion disabled)")

                return await self._execute_within_task(initial_prompt)

        except Exception as e:
            self.status = TaskStatus.FAILED
            logger.error(f"Task failed after {self.iteration_count} iterations: {e}", exc_info=True)
            raise

        finally:
            if self.reflection_manager:
                try:
                    issue_number = str(self.config.issue_number)
                    await self.reflection_manager.finalize(
                        self.config.repo_owner,
                        self.config.repo_name,
                        issue_number
                    )
                except Exception as e:
                    logger.warning(f"Failed to finalize reflection manager: {e}")

            if self.config.evaluation_mode:
                logger.info("Evaluation mode: Skipping cleanup (runner will handle it after patch generation)")
            elif self.clone_manager:
                try:
                    logger.info("Cleaning up local repository clone...")
                    await self.clone_manager.cleanup()
                except Exception as e:
                    logger.warning(f"Failed to cleanup clone: {e}")

    async def _execute_within_task(self, initial_prompt: str) -> Dict[str, Any]:
        """
        Execute task in within-task mode (standard execution with reflection).

        Args:
            initial_prompt: Task description

        Returns:
            Task result dict
        """
        self.status = TaskStatus.IN_PROGRESS

        # Build initial user message
        user_content = self._build_initial_message(initial_prompt)

        # Start the recursive loop
        await self._initiate_task_loop(user_content)

        # Task completed successfully
        self.status = TaskStatus.COMPLETED
        logger.info(f"Task completed successfully in {self.iteration_count} iterations")
        return self._build_task_result()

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

        while not self.abort_requested and self.iteration_count < self.config.max_iterations:
            if self.consecutive_mistakes >= self.config.max_consecutive_mistakes:
                if self.reflection_manager:
                    from .reflection import ReflectionTrigger
                    await self.reflection_manager.trigger_reflection(
                        trigger=ReflectionTrigger.CONSECUTIVE_MISTAKES,
                        context={
                            "mistake_count": self.consecutive_mistakes,
                            "recent_errors": self._get_recent_errors(),
                            "iteration": self.iteration_count,
                            "pattern": "repeated_failures"
                        },
                        conversation_history=self.conversation_history
                    )
                    self.last_reflection_iteration = self.iteration_count

                raise Exception(
                    f"Stopping: {self.consecutive_mistakes} consecutive mistakes."
                )

            did_end_loop = await self._recursively_make_requests(
                next_user_content,
                include_file_details
            )

            include_file_details = False

            if did_end_loop:
                break
            else:
                # Check if agent is stuck in analysis paralysis
                if (self.config.evaluation_mode and
                    self.iteration_count >= 4 and
                    "edit_file" not in self.tools_used_count):

                    next_user_content = [{
                        "type": "text",
                        "text": """🚨 URGENT: You have spent 4+ iterations without editing the SOURCE CODE file.

You are in ANALYSIS PARALYSIS. You MUST fix the bug NOW.

**MANDATORY NEXT STEPS:**
1. If you haven't created a plan yet, use `create_plan` RIGHT NOW with the SOURCE CODE file path and line numbers
2. If you already have a plan, use `edit_file` RIGHT NOW to fix the bug in the SOURCE CODE
3. After editing the SOURCE CODE, call `attempt_completion` IMMEDIATELY

**What NOT to do:**
- Do NOT create test files (reproduce_issue.py, test_*.py, etc.)
- Do NOT run validation or tests
- Do NOT read files again
- Do NOT search for test files

**What TO do:**
- Edit the SOURCE CODE file (e.g., astropy/modeling/separable.py)
- Call `attempt_completion` immediately after

You only have {} iterations total. EDIT THE SOURCE CODE NOW.""".format(
                            self.config.max_iterations
                        )
                    }]
                else:
                    next_user_content = [{
                        "type": "text",
                        "text": "Please continue with the next step or use the attempt_completion tool if you're done."
                    }]

        # Check if we hit iteration limit
        if self.iteration_count >= self.config.max_iterations:
            raise Exception(f"Task aborted: Reached maximum iteration limit ({self.config.max_iterations})")

    async def _recursively_make_requests(
        self,
        user_content: Any,
        include_file_details: bool = False
    ) -> bool:
        """
        Make a single LLM request, execute tools, and handle responses.

        Args:
            user_content: User message content to send
            include_file_details: Whether to include accessed file details in context

        Returns:
            True if task loop should end (via attempt_completion), False otherwise
        """
        self.iteration_count += 1

        logger.info(f"=== Iteration {self.iteration_count}/{self.config.max_iterations} ===")

        # Trigger thrashing reflection if detected
        if (self.reflection_manager and
            hasattr(self, '_thrashing_detected') and
            self._thrashing_detected):
            from .reflection import ReflectionTrigger
            for file_path, thrashing_context in self._thrashing_detected.items():
                await self.reflection_manager.trigger_reflection(
                    trigger=ReflectionTrigger.EDIT_THRASHING,
                    context={"file_path": file_path, **thrashing_context},
                    conversation_history=self.conversation_history
                )
                self.last_reflection_iteration = self.iteration_count
            self._thrashing_detected = {}

        # Periodic checkpoint reflection
        if (self.reflection_manager and
            self.iteration_count % 5 == 0 and  # Every 5 iterations (configurable)
            self.iteration_count != self.last_reflection_iteration):

            from .reflection import ReflectionTrigger
            await self.reflection_manager.trigger_reflection(
                trigger=ReflectionTrigger.PERIODIC,
                context={
                    "iteration": self.iteration_count,
                    "files_accessed": len(self.files_accessed),
                    "files_modified": len(self.files_modified),
                    "validation_performed": self.validation_performed,
                    "validation_passed": self.validation_passed,
                    "tools_used": self._format_tools_used(),
                    "has_plan": "create_plan" in self.tools_used_count,
                    "has_edits": ("edit_file" in self.tools_used_count or "modify_files_local" in self.tools_used_count)
                },
                conversation_history=self.conversation_history
            )
            self.last_reflection_iteration = self.iteration_count

        self.conversation_history.append(Message(
            role="user",
            content=user_content
        ))

        system_prompt = await self._build_system_prompt(include_file_details)
        tools = self.tool_executor.get_tool_definitions_for_llm(context=self)

        assistant_message = await self.llm_provider.create_message(
            system_prompt=system_prompt,
            messages=self._format_messages_for_llm(),
            tools=tools
        )

        self.conversation_history.append(Message(
            role="assistant",
            content=assistant_message.content
        ))

        tool_uses = self._extract_tool_uses(assistant_message.content)
        logger.info(f"Iteration {self.iteration_count}: Extracted {len(tool_uses)} tool uses")

        if tool_uses:
            for tool_use in tool_uses:
                logger.info(f"  - Tool: {tool_use.name}")
        else:
            logger.warning(f"No tools extracted from response")

        if not tool_uses:
            self.consecutive_empty_responses += 1
            MAX_EMPTY_RESPONSES = 5
            if self.consecutive_empty_responses >= MAX_EMPTY_RESPONSES:
                raise Exception(f"Task aborted: {MAX_EMPTY_RESPONSES} consecutive empty responses")
            return False

        self.consecutive_empty_responses = 0
        tool_results = []
        did_use_attempt_completion = False

        for tool_use in tool_uses:
            if tool_use.name == "create_plan":
                plan_count = self.tools_used_count.get("create_plan", 0)
                max_plans = self.reflection_config.max_planning_calls if self.reflection_config else 2

                if plan_count >= max_plans:
                    logger.warning(f"Blocking create_plan: already created {plan_count} plans (max: {max_plans})")
                    tool_results.append(ToolResult(
                        tool_use_id=tool_use.id,
                        content=f"STOP PLANNING - You have already created {plan_count} plans. Execute your existing plan now.",
                        is_error=False
                    ))
                    continue

            if tool_use.name == "attempt_completion":
                if self.reflection_manager and self.reflection_config.trigger_pre_completion:
                    from .reflection import ReflectionTrigger

                    await self.reflection_manager.trigger_reflection(
                        trigger=ReflectionTrigger.PRE_COMPLETION,
                        context={
                            "original_task": self.original_task_description,
                            "iterations_used": self.iteration_count,
                            "files_modified": list(self.files_modified),
                            "validation_performed": self.validation_performed,
                            "validation_passed": self.validation_passed,
                            "tools_used": dict(self.tools_used_count),
                            "modified_files_list": "\n".join([f"- {f}" for f in self.files_modified]) if self.files_modified else "None",
                            "completion_message": tool_use.input.get("result", "Task completed"),
                            "evaluation_mode": self.config.evaluation_mode
                        },
                        conversation_history=self.conversation_history
                    )
                    self.last_reflection_iteration = self.iteration_count

                    if self.reflection_manager.memory.entries:
                        latest_reflection = self.reflection_manager.memory.entries[-1]
                        reflection_text = latest_reflection.insight.lower()

                        if self.config.evaluation_mode:
                            is_incomplete = (
                                "decision: incomplete" in reflection_text or
                                "decision:** incomplete" in reflection_text or
                                "decision:**incomplete" in reflection_text or
                                "decision:incomplete" in reflection_text
                            )
                        else:
                            incomplete_indicators = [
                                "incomplete", "missing", "not created", "haven't",
                                "did not", "didn't", "should have", "need to",
                                "required but", "not all", "partially"
                            ]
                            is_incomplete = any(indicator in reflection_text for indicator in incomplete_indicators)

                        if is_incomplete:
                            logger.warning("Pre-completion verification detected incomplete requirements")
                            self.conversation_history.append(Message(
                                role="user",
                                content=[{
                                    "type": "text",
                                    "text": f"""⚠️ **Task Not Yet Complete**

Your pre-completion verification revealed that the task is INCOMPLETE:

{latest_reflection.insight}

**You must address these missing requirements before calling attempt_completion again.**

Please continue working on the task."""
                                }]
                            ))
                            continue
                        else:
                            logger.info("Pre-completion verification passed")

                did_use_attempt_completion = True
                # Store completion message
                self.completion_message = tool_use.input.get("result", "Task completed")
                logger.info(f"Task completion requested")
                continue

            try:
                result = await self.tool_executor.execute(tool_use, self)
                tool_results.append(ToolResult(
                    tool_use_id=tool_use.id,
                    content=result.content,
                    is_error=False
                ))

                self.consecutive_mistakes = 0
                self.tools_used_count[tool_use.name] = self.tools_used_count.get(tool_use.name, 0) + 1
                self._update_context_from_tool_result(tool_use.name, result)

                if tool_use.name == "run_validation":
                    self.validation_performed = True
                    self.last_validation_iteration = self.iteration_count
                    result_str = str(result.content).lower()
                    self.validation_passed = (
                        "passed" in result_str or
                        "success" in result_str or
                        "skipped" in result_str
                    )
                    logger.info(f"Validation: passed={self.validation_passed}")

                    if not self.validation_passed and self.reflection_manager:
                        from .reflection import ReflectionTrigger
                        await self.reflection_manager.trigger_reflection(
                            trigger=ReflectionTrigger.VALIDATION_FAILURE,
                            context={
                                "validation_result": result.metadata if hasattr(result, 'metadata') else {},
                                "iteration": self.iteration_count,
                                "files_modified": list(self.files_modified),
                                "validation_summary": str(result.content)[:500],
                                "failed_tests": str(result.content)[:1000],
                                "lint_issues": "See validation summary",
                                "static_errors": "See validation summary"
                            },
                            conversation_history=self.conversation_history
                        )
                        self.last_reflection_iteration = self.iteration_count

                if tool_use.name in ["modify_file", "commit_changes", "modify_files_local", "edit_file"]:
                    if self.validation_performed:
                        self.validation_performed = False
                        self.validation_passed = False

            except Exception as e:
                logger.warning(f"Tool {tool_use.name} failed: {e}")
                tool_results.append(ToolResult(
                    tool_use_id=tool_use.id,
                    content=f"Tool execution failed: {str(e)}",
                    is_error=True
                ))

                self.consecutive_mistakes += 1

                if self.reflection_manager:
                    from .reflection import ReflectionTrigger
                    await self.reflection_manager.trigger_reflection(
                        trigger=ReflectionTrigger.TOOL_ERROR,
                        context={
                            "tool_name": tool_use.name,
                            "error_message": str(e),
                            "error_type": type(e).__name__,
                            "tool_input": str(tool_use.input)[:500],
                            "iteration": self.iteration_count,
                            "consecutive_mistakes": self.consecutive_mistakes
                        },
                        conversation_history=self.conversation_history
                    )
                    self.last_reflection_iteration = self.iteration_count

        # If we have tool results, add them to conversation
        if tool_results and not did_use_attempt_completion:
            self.conversation_history.append(Message(
                role="user",
                content=self._format_tool_results(tool_results)
            ))

        return did_use_attempt_completion

    def _build_initial_message(self, prompt: str) -> List[Dict[str, str]]:
        """Build the initial user message content"""
        return [{
            "type": "text",
            "text": prompt
        }]

    async def _build_system_prompt(self, include_file_details: bool = False) -> str:
        """
        Build the system prompt for the LLM using the modular prompt builder.
        """
        from ..prompts import PromptBuilder

        builder = PromptBuilder()

        # Add context information
        builder.add_context_section(
            "TASK_CONTEXT",
            f"""## Current Task

**Repository**: {self.config.repo_owner}/{self.config.repo_name}
**Issue**: #{self.config.issue_number}
**Branch**: {self.branch_name or 'Not created yet'}
**Iteration**: {self.iteration_count}/{self.config.max_iterations}
"""
        )

        # Add file context if requested
        if include_file_details and self.files_accessed:
            file_list = "\n".join(f"- {f}" for f in self.files_accessed)
            builder.add_context_section(
                "FILE_CONTEXT",
                f"""## Files Accessed
{file_list}
"""
            )

        # REFLEXION: Add reflection insights if available
        if self.reflection_manager and self.reflection_manager.has_reflections():
            reflection_context = self.reflection_manager.memory.format_for_prompt()
            builder.add_context_section("LEARNING_FROM_EXPERIENCE", reflection_context)

        # Evaluation mode: use streamlined workflow
        if self.config.evaluation_mode:
            # Replace WORKFLOW with EVALUATION_WORKFLOW
            if "WORKFLOW" in builder.components:
                builder.components.pop("WORKFLOW")

            # Add the evaluation workflow
            builder.add_context_section(
                "EVALUATION_WORKFLOW",
                """## Evaluation Mode Workflow

Work efficiently - you have 25 iterations:

1. **Locate** buggy code (search_files, read_file)
2. **Fix** source code only (edit_file)
3. **Complete** task (attempt_completion)

**DO NOT:**
- Create reproduction scripts or test files
- Run validation (tests provided separately)
- Waste iterations verifying your fix

**Focus on fixing the bug in source code.** That's it."""
            )

            builder.add_context_section(
                "EVALUATION_CRITICAL_RULES",
                """## ⚠️ Critical Rules (Evaluation Mode)

- ❌ NO reproduction scripts (`reproduce*.py`)
- ❌ NO test files (`test_*.py`)
- ❌ NO validation/testing (`run_validation`)
- ✅ ONLY edit source code to fix the bug
- ✅ Use `attempt_completion` when fix is done

Files will be truncated (>3000 chars). Use `search_code` to find specific sections if needed."""
            )

        # Build the prompt
        return builder.build()

    def _format_messages_for_llm(self) -> List[Dict[str, Any]]:
        """Format conversation history for LLM API"""
        formatted = []
        for msg in self.conversation_history:
            formatted.append({
                "role": msg.role,
                "content": msg.content
            })
        return formatted

    def _extract_tool_uses(self, content: Any) -> List[ToolUse]:
        """
        Extract tool use requests from assistant message content.

        Content can be a string or a list of content blocks.
        Tool uses are represented as blocks with type="tool_use".
        Handles both dict format (legacy) and object format (Anthropic SDK objects).
        """
        tool_uses = []

        if isinstance(content, str):
            # Plain text response, no tools
            return tool_uses

        if isinstance(content, list):
            for block in content:
                # Handle dict format (e.g., from Gemini or legacy Anthropic)
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tool_uses.append(ToolUse(
                        id=block.get("id", ""),
                        name=block.get("name", ""),
                        input=block.get("input", {})
                    ))
                # Handle object format (e.g., from Anthropic SDK ToolUseBlock)
                elif hasattr(block, 'type') and block.type == "tool_use":
                    # Anthropic SDK returns ToolUseBlock objects with attributes
                    tool_uses.append(ToolUse(
                        id=getattr(block, 'id', ''),
                        name=getattr(block, 'name', ''),
                        input=getattr(block, 'input', {})
                    ))

        return tool_uses

    def _format_tool_results(self, results: List[ToolResult]) -> List[Dict[str, Any]]:
        """Format tool results as user message content"""
        formatted = []
        for result in results:
            formatted.append({
                "type": "tool_result",
                "tool_use_id": result.tool_use_id,
                "content": result.content,
                "is_error": result.is_error
            })
        return formatted

    def _update_context_from_tool_result(self, tool_name: str, result: Any) -> None:
        """
        Update agent context tracking based on tool execution results.

        Args:
            tool_name: Name of the tool that was executed
            result: ToolResponse from the tool execution
        """
        # Extract metadata if available
        metadata = getattr(result, 'metadata', None)
        if not metadata:
            return

        # Track branch creation
        if tool_name == "create_branch":
            if "branch_name" in metadata:
                old_branch = self.branch_name
                self.branch_name = metadata["branch_name"]
                logger.info(f"Context updated: branch_name = '{self.branch_name}' (was: '{old_branch}')")

        # Track file modifications from modify_file
        if tool_name == "modify_file":
            if "file_path" in metadata:
                file_path = metadata["file_path"]
                self.files_modified.add(file_path)
                logger.info(f"Context updated: added '{file_path}' to files_modified (total: {len(self.files_modified)})")

        # Track file modifications from commit_changes
        if tool_name == "commit_changes":
            # Check for 'files' or 'files_modified' in metadata
            files = metadata.get("files") or metadata.get("files_modified")
            if files and isinstance(files, list):
                for file_path in files:
                    self.files_modified.add(file_path)
                logger.info(f"Context updated: added {len(files)} files to files_modified (total: {len(self.files_modified)})")

        # Track file modifications from modify_files_local (batch operations)
        if tool_name == "modify_files_local":
            if "files_modified" in metadata:
                files = metadata["files_modified"]
                if isinstance(files, list):
                    for file_path in files:
                        self.files_modified.add(file_path)
                    logger.info(f"Context updated: added {len(files)} files to files_modified (total: {len(self.files_modified)})")

        # Track file modifications from edit_file (SEARCH/REPLACE tool)
        if tool_name == "edit_file":
            if "file_path" in metadata:
                file_path = metadata["file_path"]
                lines_added = metadata.get("lines_added", 0)
                created = metadata.get("created", False)
                content_changed = metadata.get("content_changed", True)  # Default True for backward compat

                # Track if actual changes were made OR file was created
                if content_changed or created:
                    self.files_modified.add(file_path)
                    logger.info(f"Context updated: added '{file_path}' to files_modified (edit_file, {'+' if lines_added >= 0 else ''}{lines_added} lines, total: {len(self.files_modified)})")
                else:
                    logger.warning(f"edit_file resulted in no changes for '{file_path}' (content unchanged) - not tracking as modified")

                # Track edit history for thrashing detection
                if file_path not in self.file_edit_history:
                    self.file_edit_history[file_path] = []

                # Calculate net change so far
                previous_edits = self.file_edit_history[file_path]
                net_total = sum(e["lines_delta"] for e in previous_edits) + lines_added

                self.file_edit_history[file_path].append({
                    "iteration": self.iteration_count,
                    "lines_delta": lines_added,
                    "net_total": net_total
                })

                # Detect thrashing: 3+ edits with net change near zero
                if len(previous_edits) >= 2:  # After 3rd edit
                    if abs(net_total) < 5:  # Net change < 5 lines
                        logger.warning(f"⚠️ Edit thrashing detected for {file_path}: {len(previous_edits)+1} edits, net {net_total} lines")

                        # Store thrashing context for next periodic reflection
                        # (Can't trigger async reflection from sync method)
                        if not hasattr(self, '_thrashing_detected'):
                            self._thrashing_detected = {}
                        self._thrashing_detected[file_path] = {
                            "edit_count": len(previous_edits) + 1,
                            "net_change": net_total,
                            "edit_history": "\n".join([
                                f"  - Iteration {e['iteration']}: {'+' if e['lines_delta'] >= 0 else ''}{e['lines_delta']} lines (net: {'+' if e['net_total'] >= 0 else ''}{e['net_total']})"
                                for e in self.file_edit_history[file_path]
                            ]),
                            "iteration": self.iteration_count
                        }

        # Track PR creation
        if tool_name == "create_pull_request":
            if "pr_url" in metadata:
                self.pr_url = metadata["pr_url"]
                logger.info(f"Context updated: pr_url = '{self.pr_url}'")

        # Track file accesses
        if tool_name == "read_file":
            if "file_path" in metadata:
                file_path = metadata["file_path"]
                self.files_accessed.add(file_path)
                logger.debug(f"Context updated: added '{file_path}' to files_accessed")

    def _build_task_result(self) -> Dict[str, Any]:
        """Build the final task result"""
        return {
            "status": self.status.value,
            "iterations": self.iteration_count,
            "files_modified": list(self.files_modified),
            "branch_name": self.branch_name,
            "pr_url": self.pr_url,
            "completion_message": getattr(self, "completion_message", "")
        }

    def _get_recent_errors(self) -> List[str]:
        """Extract recent errors from conversation history for reflection"""
        errors = []
        # Look at last 10 messages for error patterns
        for msg in self.conversation_history[-10:]:
            content_str = str(msg.content).lower()
            if any(keyword in content_str for keyword in ["error", "failed", "exception", "traceback"]):
                # Truncate long error messages
                error_snippet = str(msg.content)[:200]
                errors.append(error_snippet)

        return errors if errors else ["No specific error messages captured"]

    def _format_tools_used(self) -> str:
        """Format tool usage counts for reflection context"""
        tool_counts = {}

        # Count tool uses from conversation history
        for msg in self.conversation_history:
            if hasattr(msg, 'content') and isinstance(msg.content, list):
                for block in msg.content:
                    if isinstance(block, dict) and block.get('type') == 'tool_use':
                        tool_name = block.get('name', 'unknown')
                        tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1

        if not tool_counts:
            return "No tools used yet"

        # Format as list
        formatted = []
        for tool_name, count in sorted(tool_counts.items(), key=lambda x: x[1], reverse=True):
            formatted.append(f"{tool_name}: {count} times")

        return "\n".join(formatted)

    def _is_trial_successful(self) -> bool:
        """
        Determine if current trial succeeded.

        Returns:
            True if trial completed successfully
        """
        success_criteria = [
            self.status == TaskStatus.COMPLETED or self.completion_message is not None,
            self.validation_passed or not self.validation_performed,
            not self.abort_requested
        ]

        return all(success_criteria)

    def _reset_for_next_trial(self) -> None:
        """Reset state between trials while preserving learning"""
        logger.info(f"🔄 Resetting for trial {self.trial_number + 1}")

        # KEEP (preserve across trials):
        # - self.reflection_manager (learning persists!)
        # - self.trial_number (incremented in execute_with_trials)
        # - self.config
        # - self.llm_provider
        # - self.tool_executor
        # - self.clone_manager

        # RESET (fresh state for new trial):
        self.conversation_history = []
        self.iteration_count = 0
        self.consecutive_mistakes = 0
        self.files_accessed = set()
        self.files_modified = set()
        self.files_truncated = set()
        self.branch_name = None
        self.pr_url = None
        self.validation_performed = False
        self.validation_passed = False
        self.last_validation_iteration = None
        self.last_reflection_iteration = None
        self.completion_message = None
        self.abort_requested = False
        self.status = TaskStatus.PENDING

        logger.debug("State reset complete, reflections preserved")

    async def _reflect_on_trial_failure(self, trial_num: int) -> None:
        """Generate comprehensive reflection on failed trial"""
        logger.info(f"🧠 Reflecting on trial {trial_num + 1} failure...")

        if not self.reflection_manager:
            return

        from .reflection import ReflectionTrigger

        # Build comprehensive trial summary
        trial_summary = {
            "trial_number": trial_num + 1,
            "iterations_used": self.iteration_count,
            "files_modified": list(self.files_modified),
            "validation_performed": self.validation_performed,
            "validation_passed": self.validation_passed,
            "abort_reason": "consecutive_mistakes" if self.abort_requested else "incomplete",
            "completion_attempted": self.completion_message is not None,
            "tools_used": self._format_tools_used(),
            "key_decisions": "See conversation history",
            "full_conversation": f"Trial used {self.iteration_count} iterations"
        }

        # Trigger comprehensive trial reflection
        await self.reflection_manager.trigger_reflection(
            trigger=ReflectionTrigger.TRIAL_FAILURE,
            context=trial_summary,
            conversation_history=self.conversation_history
        )

    async def execute_with_trials(self, initial_prompt: str) -> Dict[str, Any]:
        """
        Execute task with multi-trial Reflexion approach.

        The agent will attempt the task multiple times, learning from
        each failure through self-reflection.

        Args:
            initial_prompt: Initial task description

        Returns:
            Task result dict
        """
        max_trials = 5  # Default, will be configurable
        if self.reflection_manager:
            max_trials = self.reflection_manager.config.max_trials

        for trial in range(max_trials):
            self.trial_number = trial + 1
            logger.info(f"🔄 Trial {self.trial_number}/{max_trials} starting")

            # Add trial context to prompt for subsequent trials
            trial_prompt = initial_prompt
            if trial > 0:
                trial_context = f"\n\n**TRIAL {self.trial_number}**: You have attempted this task {trial} time(s) before and it did not succeed. Review your reflections carefully and try a different approach."
                trial_prompt = initial_prompt + trial_context

            # Run single trial
            try:
                result = await self._run_single_trial(trial_prompt)

                # Evaluate success
                if self._is_trial_successful():
                    logger.info(f"✅ Success on trial {self.trial_number}!")
                    return {
                        **result,
                        "trials_used": self.trial_number,
                        "learning_applied": True,
                        "reflexion_mode": "multi_trial"
                    }
            except Exception as e:
                logger.warning(f"Trial {self.trial_number} failed with exception: {e}")
                # Continue to next trial

            # Don't reflect on last trial (no point)
            if trial < max_trials - 1:
                # Generate comprehensive trial-level reflection
                await self._reflect_on_trial_failure(trial)

                # Reset state for next trial
                self._reset_for_next_trial()

        logger.warning(f"⚠️ Max trials ({max_trials}) reached without success")
        return {
            "status": "failed",
            "trials_used": max_trials,
            "success": False,
            "reason": "max_trials_exceeded",
            "reflexion_mode": "multi_trial"
        }

    async def _run_single_trial(self, initial_prompt: str) -> Dict[str, Any]:
        """
        Run a single trial (standard agent execution).

        Args:
            initial_prompt: Task description (may include trial context)

        Returns:
            Task result dict
        """
        # Reset iteration-specific state
        self.status = TaskStatus.IN_PROGRESS

        # Build initial user message
        user_content = self._build_initial_message(initial_prompt)

        # Execute standard agent loop
        await self._initiate_task_loop(user_content)

        # Build result
        return self._build_task_result()

    def abort(self) -> None:
        """Request task abort"""
        self.abort_requested = True
        self.status = TaskStatus.ABORTED
