"""
Anthropic (Claude) LLM Provider implementation.
"""

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from typing import Any

import anthropic

logger = logging.getLogger(__name__)

from ..utils.retry import calculate_delay, is_retryable_error, retry_with_backoff
from .content_preprocessor import preprocess_messages
from .provider import (
    AssistantMessage,
    BaseLLMProvider,
    ModelInfo,
    ModelProvider,
    Usage,
)


class AnthropicProvider(BaseLLMProvider):
    """
    Provider for Anthropic's Claude models.

    Supports:
    - Claude Opus 4.6
    - Claude Sonnet 4.6
    - Claude Haiku 4.5
    - Tool calling
    - Streaming
    """

    # Model definitions
    MODELS = {
        "claude-opus-4-6": ModelInfo(
            id="claude-opus-4-6",
            name="Claude Opus 4.6",
            provider=ModelProvider.ANTHROPIC,
            context_window=200000,
            supports_tools=True,
            supports_streaming=True,
        ),
        "claude-sonnet-4-6": ModelInfo(
            id="claude-sonnet-4-6",
            name="Claude Sonnet 4.6",
            provider=ModelProvider.ANTHROPIC,
            context_window=200000,
            supports_tools=True,
            supports_streaming=True,
        ),
        "claude-haiku-4-5-20251001": ModelInfo(
            id="claude-haiku-4-5-20251001",
            name="Claude Haiku 4.5",
            provider=ModelProvider.ANTHROPIC,
            context_window=200000,
            supports_tools=True,
            supports_streaming=True,
        ),
    }

    def __init__(self, model_id: str = "claude-sonnet-4-6", api_key: str | None = None):
        """
        Initialize Anthropic provider.

        Args:
            model_id: Claude model ID
            api_key: Anthropic API key (or from ANTHROPIC_API_KEY env var)
        """
        super().__init__(model_id, api_key)

        # Get API key from env if not provided
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key required (set ANTHROPIC_API_KEY env var)")

        # Initialize client
        self.client = anthropic.AsyncAnthropic(api_key=self.api_key)

        logger.info(f"Anthropic provider initialized with model: {self.model_id}")

    @property
    def model_info(self) -> ModelInfo:
        """Get model information"""
        return self.MODELS.get(
            self.model_id,
            # Default fallback
            ModelInfo(
                id=self.model_id,
                name=self.model_id,
                provider=ModelProvider.ANTHROPIC,
                context_window=200000,
                supports_tools=True,
                supports_streaming=True,
            ),
        )

    def _preprocess_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Preprocess messages by truncating large tool results."""
        logger.debug(
            f"Preprocessing {len(messages)} messages for Anthropic..."
        )
        return preprocess_messages(messages)

    @retry_with_backoff(max_retries=3)
    async def create_message(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> AssistantMessage:
        """
        Create a message using Anthropic API.

        Args:
            system_prompt: System prompt
            messages: Conversation history
            tools: Available tools
            temperature: Sampling temperature
            max_tokens: Max tokens to generate

        Returns:
            AssistantMessage with response
        """
        # Preprocess messages (truncate large tool results)
        processed_messages = self._preprocess_messages(messages)

        # Build request parameters
        params = {
            "model": self.model_id,
            "system": system_prompt,
            "messages": processed_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        # Add tools if provided
        if tools:
            params["tools"] = tools
            logger.debug(f"Anthropic request with {len(tools)} tools enabled")

        # Enhanced debug logging
        logger.debug("Creating Anthropic message:")
        logger.debug(f"   Model: {self.model_id}")
        logger.debug(f"   Messages: {len(processed_messages)}")
        logger.debug(f"   System prompt length: {len(system_prompt)} chars")
        logger.debug(f"   Temperature: {temperature}")
        logger.debug(f"   Max tokens: {max_tokens}")
        logger.debug(f"   Tools: {'enabled' if tools else 'disabled'}")

        # Make API call
        logger.debug("Sending request to Anthropic API...")
        response = await self.client.messages.create(**params)

        # Enhanced response logging
        logger.debug("Response received from Anthropic:")
        logger.debug(f"   Stop reason: {response.stop_reason}")
        logger.debug(
            f"   Content blocks: {len(response.content) if hasattr(response, 'content') else 0}"
        )
        if hasattr(response, "usage"):
            logger.debug(
                f"   Token usage: input={response.usage.input_tokens}, output={response.usage.output_tokens}, total={response.usage.input_tokens + response.usage.output_tokens}"
            )

        # Log content types
        if hasattr(response, "content") and response.content:
            content_types = [
                block.type if hasattr(block, "type") else type(block).__name__
                for block in response.content
            ]
            logger.debug(f"   Content types: {content_types}")

        # Parse response
        return self._parse_response(response)

    async def create_message_stream(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Create a streaming message.

        Yields stream events.
        """
        # Preprocess messages (truncate large tool results)
        processed_messages = self._preprocess_messages(messages)

        # Build request parameters
        params = {
            "model": self.model_id,
            "system": system_prompt,
            "messages": processed_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        # Add tools if provided
        if tools:
            params["tools"] = tools

        # Stream response (with retry on connection errors)
        max_retries = 3
        for attempt in range(max_retries + 1):
            try:
                async with self.client.messages.stream(**params) as stream:
                    async for event in stream:
                        yield self._parse_stream_event(event)
                return  # Stream completed successfully
            except Exception as e:
                if attempt >= max_retries or not is_retryable_error(e):
                    raise
                delay = calculate_delay(attempt)
                logger.warning(
                    f"Stream failed on attempt {attempt + 1}/{max_retries + 1}, "
                    f"retrying in {delay:.2f}s: {e}"
                )
                await asyncio.sleep(delay)

    def _parse_response(self, response: Any) -> AssistantMessage:
        """Parse Anthropic API response into AssistantMessage"""
        logger.debug("Parsing Anthropic response...")

        # Extract usage
        usage = None
        if hasattr(response, "usage"):
            usage = Usage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                total_tokens=response.usage.input_tokens + response.usage.output_tokens,
            )
            logger.debug(
                f"   Usage extracted: {usage.input_tokens} in + {usage.output_tokens} out = {usage.total_tokens} total"
            )

        # Log content structure
        if hasattr(response, "content"):
            logger.debug(f"   Response has {len(response.content)} content block(s)")
            for i, block in enumerate(response.content):
                block_type = block.type if hasattr(block, "type") else type(block).__name__
                logger.debug(f"   Block {i}: {block_type}")

        # Content is already in the right format (list of content blocks)
        logger.debug("Response parsing complete")
        return AssistantMessage(
            content=response.content, stop_reason=response.stop_reason, usage=usage
        )

    def _parse_stream_event(self, event: Any) -> dict[str, Any]:
        """Parse streaming event"""
        # Return event as-is for now
        # Can be enhanced to normalize different event types
        return {"type": event.type, "data": event}
