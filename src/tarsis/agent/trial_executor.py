"""
Multi-trial execution for the Reflexion framework.

Manages trial-based learning where the agent attempts a task multiple times,
reflecting on failures between trials.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from .reflection import ReflectionTrigger
from .types import TaskStatus

if TYPE_CHECKING:
    from .task import AgentTask

logger = logging.getLogger(__name__)


class TrialExecutor:
    """Runs multi-trial Reflexion execution on behalf of an AgentTask."""

    def __init__(self, agent: AgentTask) -> None:
        self.agent = agent

    async def execute_with_trials(self, initial_prompt: str) -> dict[str, Any]:
        """
        Execute task with multi-trial Reflexion approach.

        The agent will attempt the task multiple times, learning from
        each failure through self-reflection.
        """
        agent = self.agent

        max_trials = 5
        if agent.reflection_manager:
            max_trials = agent.reflection_manager.config.max_trials

        for trial in range(max_trials):
            agent.trial_number = trial + 1
            logger.info(f"Trial {agent.trial_number}/{max_trials} starting")

            trial_prompt = initial_prompt
            if trial > 0:
                trial_context = (
                    f"\n\n**TRIAL {agent.trial_number}**: "
                    f"You have attempted this task {trial} time(s) before and it did not succeed. "
                    "Review your reflections carefully and try a different approach."
                )
                trial_prompt = initial_prompt + trial_context

            try:
                result = await self._run_single_trial(trial_prompt)

                if self._is_trial_successful():
                    logger.info(f"Success on trial {agent.trial_number}!")
                    return {
                        **result,
                        "trials_used": agent.trial_number,
                        "learning_applied": True,
                        "reflexion_mode": "multi_trial",
                    }
            except Exception as e:
                logger.warning(f"Trial {agent.trial_number} failed with exception: {e}")

            if trial < max_trials - 1:
                await self._reflect_on_trial_failure(trial)
                self._reset_for_next_trial()

        logger.warning(f"Max trials ({max_trials}) reached without success")
        return {
            "status": "failed",
            "trials_used": max_trials,
            "success": False,
            "reason": "max_trials_exceeded",
            "reflexion_mode": "multi_trial",
        }

    async def _run_single_trial(self, initial_prompt: str) -> dict[str, Any]:
        """Run a single trial (standard agent execution)."""
        agent = self.agent
        agent.status = TaskStatus.IN_PROGRESS

        user_content = agent._build_initial_message(initial_prompt)
        await agent._initiate_task_loop(user_content)
        return agent._build_task_result()

    def _is_trial_successful(self) -> bool:
        """Determine if current trial succeeded."""
        agent = self.agent
        success_criteria = [
            agent.status == TaskStatus.COMPLETED or agent.completion_message is not None,
            agent.ctx.validation_passed or not agent.ctx.validation_performed,
            not agent.abort_requested,
        ]
        return all(success_criteria)

    def _reset_for_next_trial(self) -> None:
        """Reset state between trials while preserving learning."""
        agent = self.agent
        logger.info(f"Resetting for trial {agent.trial_number + 1}")

        agent.conversation_history = []
        agent.iteration_count = 0
        agent.consecutive_mistakes = 0
        agent.ctx.reset()
        agent.last_reflection_iteration = None
        agent.completion_message = None
        agent.abort_requested = False
        agent.status = TaskStatus.PENDING

        logger.debug("State reset complete, reflections preserved")

    async def _reflect_on_trial_failure(self, trial_num: int) -> None:
        """Generate comprehensive reflection on failed trial."""
        agent = self.agent
        logger.info(f"Reflecting on trial {trial_num + 1} failure...")

        if not agent.reflection_manager:
            return

        trial_summary = {
            "trial_number": trial_num + 1,
            "iterations_used": agent.iteration_count,
            "files_modified": list(agent.ctx.files_modified),
            "validation_performed": agent.ctx.validation_performed,
            "validation_passed": agent.ctx.validation_passed,
            "abort_reason": "consecutive_mistakes" if agent.abort_requested else "incomplete",
            "completion_attempted": agent.completion_message is not None,
            "tools_used": agent.ctx.format_tools_used(agent.conversation_history),
            "key_decisions": "See conversation history",
            "full_conversation": f"Trial used {agent.iteration_count} iterations",
        }

        await agent.reflection_manager.trigger_reflection(
            trigger=ReflectionTrigger.TRIAL_FAILURE,
            context=trial_summary,
            conversation_history=agent.conversation_history,
        )
