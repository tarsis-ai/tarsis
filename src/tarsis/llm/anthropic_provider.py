"""
Anthropic (Claude) LLM Provider implementation.
"""

import os
import logging
from typing import List, Dict, Any, Optional, AsyncIterator
import anthropic

logger = logging.getLogger(__name__)

from .provider import (
    ILLMProvider,
    BaseLLMProvider,
    ModelInfo,
    ModelProvider,
    AssistantMessage,
    Usage
)
from ..utils.retry import retry_with_backoff


class AnthropicProvider(BaseLLMProvider):
    """
    Provider for Anthropic's Claude models.

    Supports:
    - Claude 3.5 Sonnet
    - Claude 3 Opus
    - Claude 3 Haiku
    - Tool calling
    - Streaming
    """

    # Model definitions
    MODELS = {
        "claude-3-5-sonnet-20241022": ModelInfo(
            id="claude-3-5-sonnet-20241022",
            name="Claude 3.5 Sonnet",
            provider=ModelProvider.ANTHROPIC,
            context_window=200000,
            supports_tools=True,
            supports_streaming=True
        ),
        "claude-3-opus-20240229": ModelInfo(
            id="claude-3-opus-20240229",
            name="Claude 3 Opus",
            provider=ModelProvider.ANTHROPIC,
            context_window=200000,
            supports_tools=True,
            supports_streaming=True
        ),
        "claude-3-haiku-20240307": ModelInfo(
            id="claude-3-haiku-20240307",
            name="Claude 3 Haiku",
            provider=ModelProvider.ANTHROPIC,
            context_window=200000,
            supports_tools=True,
            supports_streaming=True
        )
    }

    def __init__(self, model_id: str = "claude-3-5-sonnet-20241022", api_key: Optional[str] = None):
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
                supports_streaming=True
            )
        )

    def _preprocess_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Preprocess messages before sending to Anthropic API.

        Applies optimizations like truncating large tool results to prevent
        rate limit issues and reduce token usage.

        Args:
            messages: Raw conversation messages

        Returns:
            Preprocessed messages
        """
        # ANTHROPIC FIX: Truncate large tool results to prevent rate limit errors
        # But use smart truncation based on tool type
        MAX_CODE_FILE_CHARS = 50000  # Large limit for code files (read_file)
        MAX_OUTPUT_CHARS = 5000      # Smaller limit for command output, validation results

        logger.debug(f"🔄 Preprocessing {len(messages)} messages for Anthropic...")

        # Build mapping of tool_use_id → tool_name by scanning assistant messages
        tool_use_id_to_name = {}
        for msg in messages:
            if msg.get("role") == "assistant":
                content = msg.get("content")
                if isinstance(content, list):
                    for block in content:
                        # Handle both dict and object format
                        if isinstance(block, dict) and block.get("type") == "tool_use":
                            tool_use_id = block.get("id")
                            tool_name = block.get("name")
                            if tool_use_id and tool_name:
                                tool_use_id_to_name[tool_use_id] = tool_name
                        elif hasattr(block, 'type') and block.type == "tool_use":
                            tool_use_id = getattr(block, 'id', None)
                            tool_name = getattr(block, 'name', None)
                            if tool_use_id and tool_name:
                                tool_use_id_to_name[tool_use_id] = tool_name

        logger.debug(f"   Mapped {len(tool_use_id_to_name)} tool use IDs to names")

        processed_messages = []

        for msg in messages:
            processed_msg = msg.copy()
            content = msg.get("content")

            # Process content blocks if it's a list (user messages with tool_results)
            if isinstance(content, list):
                processed_content = []

                for block in content:
                    if isinstance(block, dict):
                        block_copy = block.copy()

                        # Truncate tool_result content SELECTIVELY based on tool type
                        if block.get("type") == "tool_result":
                            tool_use_id = block.get("tool_use_id", "")
                            tool_name = tool_use_id_to_name.get(tool_use_id, "unknown")
                            result_content = block.get("content", "")

                            if tool_name == "read_file":
                                max_chars = MAX_CODE_FILE_CHARS
                            else:
                                max_chars = MAX_OUTPUT_CHARS

                            if isinstance(result_content, str) and len(result_content) > max_chars:
                                original_length = len(result_content)
                                if tool_name == "read_file":
                                    truncation_notice = (
                                        f"\n\n[... Content truncated at {max_chars} chars (file is {original_length} chars). "
                                        f"Use search_code or grep_pattern to find specific sections you need to edit.]"
                                    )
                                else:
                                    truncation_notice = (
                                        f"\n\n[... Output truncated. Original length: {original_length} chars. "
                                        f"Showing first {max_chars} chars only.]"
                                    )

                                block_copy["content"] = result_content[:max_chars] + truncation_notice
                                logger.info(
                                    f"Truncated {tool_name} result: "
                                    f"{original_length} → {len(block_copy['content'])} chars "
                                    f"(saved ~{(original_length - len(block_copy['content'])) // 4} tokens)"
                                )

                        processed_content.append(block_copy)
                    else:
                        # Non-dict block (shouldn't happen, but handle gracefully)
                        processed_content.append(block)

                processed_msg["content"] = processed_content

            processed_messages.append(processed_msg)

        logger.debug(f"✅ Preprocessing complete: {len(processed_messages)} messages ready")
        return processed_messages

    @retry_with_backoff(max_retries=3)
    async def create_message(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096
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
            "max_tokens": max_tokens
        }

        # Add tools if provided
        if tools:
            params["tools"] = tools
            logger.debug(f"🔧 Anthropic request with {len(tools)} tools enabled")

        # Enhanced debug logging
        logger.debug(f"📤 Creating Anthropic message:")
        logger.debug(f"   Model: {self.model_id}")
        logger.debug(f"   Messages: {len(processed_messages)}")
        logger.debug(f"   System prompt length: {len(system_prompt)} chars")
        logger.debug(f"   Temperature: {temperature}")
        logger.debug(f"   Max tokens: {max_tokens}")
        logger.debug(f"   Tools: {'enabled' if tools else 'disabled'}")

        # Make API call
        logger.debug("🚀 Sending request to Anthropic API...")
        response = await self.client.messages.create(**params)

        # Enhanced response logging
        logger.debug(f"📥 Response received from Anthropic:")
        logger.debug(f"   Stop reason: {response.stop_reason}")
        logger.debug(f"   Content blocks: {len(response.content) if hasattr(response, 'content') else 0}")
        if hasattr(response, 'usage'):
            logger.debug(f"   Token usage: input={response.usage.input_tokens}, output={response.usage.output_tokens}, total={response.usage.input_tokens + response.usage.output_tokens}")

        # Log content types
        if hasattr(response, 'content') and response.content:
            content_types = [block.type if hasattr(block, 'type') else type(block).__name__ for block in response.content]
            logger.debug(f"   Content types: {content_types}")

        # Parse response
        return self._parse_response(response)

    async def create_message_stream(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096
    ) -> AsyncIterator[Dict[str, Any]]:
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
            "max_tokens": max_tokens
        }

        # Add tools if provided
        if tools:
            params["tools"] = tools

        # Stream response
        async with self.client.messages.stream(**params) as stream:
            async for event in stream:
                yield self._parse_stream_event(event)

    def _parse_response(self, response: Any) -> AssistantMessage:
        """Parse Anthropic API response into AssistantMessage"""
        logger.debug("🔍 Parsing Anthropic response...")

        # Extract usage
        usage = None
        if hasattr(response, 'usage'):
            usage = Usage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                total_tokens=response.usage.input_tokens + response.usage.output_tokens
            )
            logger.debug(f"   Usage extracted: {usage.input_tokens} in + {usage.output_tokens} out = {usage.total_tokens} total")

        # Log content structure
        if hasattr(response, 'content'):
            logger.debug(f"   Response has {len(response.content)} content block(s)")
            for i, block in enumerate(response.content):
                block_type = block.type if hasattr(block, 'type') else type(block).__name__
                logger.debug(f"   Block {i}: {block_type}")

        # Content is already in the right format (list of content blocks)
        logger.debug("✅ Response parsing complete")
        return AssistantMessage(
            content=response.content,
            stop_reason=response.stop_reason,
            usage=usage
        )

    def _parse_stream_event(self, event: Any) -> Dict[str, Any]:
        """Parse streaming event"""
        # Return event as-is for now
        # Can be enhanced to normalize different event types
        return {
            "type": event.type,
            "data": event
        }
