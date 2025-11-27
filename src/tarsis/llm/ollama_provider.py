"""
Ollama LLM Provider implementation for local models.
"""

import os
import httpx
import json
import re
import logging
from typing import List, Dict, Any, Optional, AsyncIterator

from .provider import (
    ILLMProvider,
    BaseLLMProvider,
    ModelInfo,
    ModelProvider,
    AssistantMessage,
    Usage
)
from ..utils.retry import retry_with_backoff
from ..utils.content_fixes import fix_model_html_escaping, remove_invalid_chars

logger = logging.getLogger(__name__)


def unescape_ollama_content(content: str) -> str:
    """
    Unescape content that Ollama/local models might double-escape.

    Local models sometimes double-escape special characters in function
    call arguments and file content. This function reverses that.

    Based on Gemini provider's approach.
    """
    if not isinstance(content, str):
        return content

    return (content
            .replace('\\n', '\n')
            .replace("\\'", "'")
            .replace('\\"', '"')
            .replace('\\r', '\r')
            .replace('\\t', '\t'))


def remove_markdown_artifacts(content: str) -> str:
    """
    Remove markdown code block markers that models sometimes add.

    Models may wrap content in ```language or ``` markers.
    This is common in file content or SEARCH/REPLACE blocks.
    """
    if not isinstance(content, str):
        return content

    # Remove leading code block marker
    if content.startswith('```'):
        lines = content.split('\n')
        # Remove first line (```language or just ```)
        content = '\n'.join(lines[1:])

    # Remove trailing code block marker
    if content.endswith('```'):
        lines = content.split('\n')
        # Remove last line (```)
        content = '\n'.join(lines[:-1])

    return content.strip()


class OllamaProvider(BaseLLMProvider):
    """
    Provider for Ollama local models.

    Supports models like:
    - Llama 3.1 / 3.2
    - Qwen 2.5 Coder
    - DeepSeek Coder
    - CodeLlama
    - And any other Ollama-compatible model

    Note: Tool calling support varies by model
    """

    def __init__(
        self,
        model_id: str = "qwen2.5-coder:7b",
        base_url: str = "http://localhost:11434",
        api_key: Optional[str] = None,
        use_structured_output: Optional[bool] = None,
        timeout: Optional[float] = None
    ):
        """
        Initialize Ollama provider.

        Args:
            model_id: Ollama model name (e.g., "llama3.1:8b", "qwen2.5-coder:7b")
            base_url: Ollama server URL
            api_key: Optional API key (not usually needed for local Ollama)
            use_structured_output: Whether to use structured output (grammar-based tool calling).
                                   If None, defaults based on OLLAMA_STRUCTURED_OUTPUT env var (default: False).
                                   Set to False to avoid llama.cpp grammar crashes with complex schemas.
            timeout: Request timeout in seconds. If None, reads from OLLAMA_TIMEOUT env var (default: 1800).
                    Set to 0 for unlimited timeout (only recommended for local development).
        """
        super().__init__(model_id, api_key)
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        # Configure timeout
        if timeout is None:
            # Read from environment variable, default to 1800 seconds (30 minutes)
            timeout_str = os.getenv("OLLAMA_TIMEOUT", "1800")
            try:
                timeout = float(timeout_str)
            except ValueError:
                logger.warning(f"Invalid OLLAMA_TIMEOUT value: {timeout_str}, using default 1800")
                timeout = 1800.0

        # Create granular timeout configuration
        # - connect: 10s is reasonable for local connection
        # - read: configurable (main timeout), 0 means unlimited
        # - write: 30s should be enough for any request
        # - pool: 10s for acquiring connection from pool
        if timeout == 0:
            # Unlimited read timeout for local CPU-based inference
            timeout_config = httpx.Timeout(
                connect=10.0,
                read=None,  # No read timeout
                write=30.0,
                pool=10.0
            )
            logger.info("Ollama provider initialized with unlimited read timeout (CPU inference mode)")
        else:
            timeout_config = httpx.Timeout(
                connect=10.0,
                read=timeout,
                write=30.0,
                pool=10.0
            )
            logger.info(f"Ollama provider initialized with {timeout}s read timeout")

        self.client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout_config)

        # Determine if we should use structured output (grammar-based tool calling)
        if use_structured_output is None:
            env_value = os.getenv("OLLAMA_STRUCTURED_OUTPUT", "false").lower()
            self.use_structured_output = env_value in ("true", "1", "yes")
        else:
            self.use_structured_output = use_structured_output

    @property
    def model_info(self) -> ModelInfo:
        """Get model information"""
        # Parse model name to determine capabilities
        # Format is usually "model:tag" like "qwen2.5-coder:7b"
        supports_tools = self._check_tool_support(self.model_id)

        return ModelInfo(
            id=self.model_id,
            name=self.model_id,
            provider=ModelProvider.OLLAMA,
            context_window=self._estimate_context_window(),
            supports_tools=supports_tools,
            supports_streaming=True
        )

    def _check_tool_support(self, model_id: str) -> bool:
        """
        Check if model supports tool calling.

        Models known to support tools:
        - qwen2.5-coder, qwen3-coder
        - llama3.1 (8B and larger)
        - llama3.2
        - phi4 (Microsoft's latest)
        - mistral (some versions)
        """
        model_lower = model_id.lower()
        tool_capable_models = ["qwen2.5", "qwen3", "llama3.1", "llama3.2", "phi4", "phi-4"]
        return any(name in model_lower for name in tool_capable_models)

    def _estimate_context_window(self) -> int:
        """Estimate context window based on model name"""
        model_lower = self.model_id.lower()

        # Common context windows
        if "32k" in model_lower or "32768" in model_lower:
            return 32768
        elif "16k" in model_lower:
            return 16384
        elif "8k" in model_lower:
            return 8192

        # Defaults for common models
        if "qwen3" in model_lower:
            return 32768  # Qwen3 has 32K context
        elif "qwen" in model_lower:
            return 32768  # Qwen2.5 has 32K context
        elif "llama3" in model_lower:
            return 8192
        elif "phi4" in model_lower or "phi-4" in model_lower:
            return 16384  # Phi-4 has 16K context

        # Conservative default
        return 4096

    def _tools_to_prompt(self, tools: List[Dict[str, Any]]) -> str:
        """
        Convert tools to a text prompt for prompt-based tool calling.

        This is used when use_structured_output=False to avoid grammar crashes.
        The model is instructed to call tools by outputting JSON in a specific format.
        """
        if not tools:
            return ""

        prompt = "\n\n" + "="*80 + "\n"
        prompt += "TOOL CALLING INSTRUCTIONS\n"
        prompt += "="*80 + "\n\n"

        prompt += "You have access to tools that you can call to complete tasks.\n\n"
        prompt += "**HOW TO CALL A TOOL:**\n\n"
        prompt += "Output a JSON object in this EXACT format (you can wrap it in markdown code blocks):\n\n"
        prompt += "```json\n"
        prompt += '{"tool": "tool_name", "input": {"param1": "value1"}}\n'
        prompt += "```\n\n"

        prompt += "**IMPORTANT RULES:**\n"
        prompt += "1. Call ONE tool at a time\n"
        prompt += "2. Wait for the tool result before calling another tool\n"
        prompt += "3. Use the 'attempt_completion' tool when you finish the task\n"
        prompt += "4. Output ONLY the JSON - no explanations before or after\n\n"

        prompt += "="*80 + "\n"
        prompt += "AVAILABLE TOOLS\n"
        prompt += "="*80 + "\n\n"

        for i, tool in enumerate(tools, 1):
            prompt += f"## {i}. {tool['name']}\n\n"
            prompt += f"{tool['description']}\n\n"

            schema = tool.get('input_schema', {})
            properties = schema.get('properties', {})
            required = schema.get('required', [])

            if properties:
                prompt += "**Parameters:**\n\n"
                for param_name, param_info in properties.items():
                    is_required = param_name in required
                    param_type = param_info.get('type', 'string')
                    param_desc = param_info.get('description', '')

                    marker = "REQUIRED" if is_required else "optional"
                    prompt += f"- **{param_name}** ({param_type}) [{marker}]\n"
                    prompt += f"  {param_desc}\n"

                    # Add enum values if present
                    if 'enum' in param_info:
                        prompt += f"  Allowed values: {', '.join(map(str, param_info['enum']))}\n"

                    prompt += "\n"
            else:
                prompt += "**No parameters required**\n\n"

            # Add example if this is attempt_completion (most important)
            if tool['name'] == 'attempt_completion':
                prompt += "**Example:**\n"
                prompt += "```json\n"
                prompt += '{"tool": "attempt_completion", "input": {"result": "Created hello.py with hello world program"}}\n'
                prompt += "```\n\n"

            prompt += "-" * 80 + "\n\n"

        return prompt

    def _parse_text_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """
        Parse tool calls from text output (prompt-based tool calling).

        Looks for JSON blocks in the format:
        {"tool": "tool_name", "input": {...}}

        Returns:
            List of tool call dictionaries with 'name' and 'input' fields
        """
        tool_calls = []

        # Strategy 1: Try to find JSON blocks in markdown code blocks
        json_block_pattern = r'```(?:json)?\s*\n?(\{.*?\})\s*\n?```'
        matches = re.finditer(json_block_pattern, text, re.DOTALL)

        for match in matches:
            try:
                json_str = match.group(1).strip()
                parsed = json.loads(json_str)

                if isinstance(parsed, dict) and 'tool' in parsed:
                    tool_calls.append({
                        'name': parsed['tool'],
                        'input': parsed.get('input', {})
                    })
                    logger.debug(f"Parsed tool call from markdown block: {parsed['tool']}")
            except json.JSONDecodeError as e:
                logger.debug(f"Failed to parse JSON from code block: {e}")
                continue

        # Strategy 2: If no code blocks found, try to extract JSON with balanced braces
        if not tool_calls:
            # Find all potential JSON objects
            brace_depth = 0
            json_start = -1

            for i, char in enumerate(text):
                if char == '{':
                    if brace_depth == 0:
                        json_start = i
                    brace_depth += 1
                elif char == '}':
                    brace_depth -= 1
                    if brace_depth == 0 and json_start >= 0:
                        # Found a complete JSON object
                        json_str = text[json_start:i+1]
                        try:
                            parsed = json.loads(json_str)
                            if isinstance(parsed, dict) and 'tool' in parsed:
                                tool_calls.append({
                                    'name': parsed['tool'],
                                    'input': parsed.get('input', {})
                                })
                                logger.debug(f"Parsed tool call from raw JSON: {parsed['tool']}")
                        except json.JSONDecodeError:
                            pass
                        json_start = -1

        # Strategy 3: Log the text if no tool calls found for debugging
        if not tool_calls:
            logger.debug(f"No tool calls found in text. First 300 chars: {text[:300]}")

        return tool_calls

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
        Create a message using Ollama API.

        Uses Ollama's /api/chat endpoint.
        Supports both structured output (grammar-based) and prompt-based tool calling.
        """
        # Determine if we should use structured output or prompt-based approach
        use_structured = self.use_structured_output and tools and self.model_info.supports_tools

        # Modify system prompt if using prompt-based tool calling
        effective_system_prompt = system_prompt
        if tools and not use_structured:
            logger.info("Using prompt-based tool calling (structured output disabled)")
            effective_system_prompt = system_prompt + self._tools_to_prompt(tools)

        # Format messages for Ollama
        ollama_messages = self._format_messages_for_ollama(effective_system_prompt, messages)

        if not ollama_messages:
            raise ValueError("Cannot send request to Ollama with empty messages array")

        # Validate at least one message has non-empty content
        has_content = any(
            msg.get("content") and str(msg.get("content")).strip()
            for msg in ollama_messages
        )
        if not has_content:
            raise ValueError("Cannot send request to Ollama - all messages have empty content")

        # Build request
        request_data = {
            "model": self.model_id,
            "messages": ollama_messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }

        # Add tools if using structured output
        if use_structured:
            request_data["tools"] = self._convert_tools_to_ollama_format(tools)
            logger.info("Using structured output (grammar-based tool calling)")

        # Make API call with error handling and fallback
        try:
            logger.debug(f"Sending request to Ollama: {len(ollama_messages)} messages, "
                        f"use_structured={use_structured}")

            response = await self.client.post("/api/chat", json=request_data)
            response.raise_for_status()

            response_data = response.json()

            # OLLAMA OPTIMIZATION: Token usage monitoring with warnings
            # Log response metadata with utilization percentage
            # Estimate max tokens based on model context window
            estimated_max_tokens = self.model_info.context_window

            if "prompt_eval_count" in response_data or "eval_count" in response_data:
                input_tokens = response_data.get('prompt_eval_count', 0)
                output_tokens = response_data.get('eval_count', 0)
                total_tokens = input_tokens + output_tokens

                # Calculate utilization (warn if approaching context limit)
                utilization = (total_tokens / estimated_max_tokens) * 100 if estimated_max_tokens > 0 else 0

                logger.debug(f"Token usage: input={input_tokens}, output={output_tokens}, "
                           f"total={total_tokens}/{estimated_max_tokens} ({utilization:.1f}%)")

                # Warn if approaching limit (>80% utilization)
                if utilization > 80:
                    logger.warning(f"⚠️ High context usage: {total_tokens}/{estimated_max_tokens} ({utilization:.1f}%) - "
                                 f"approaching context limit. Consider truncating history or using fewer tools.")

                # Also warn if output is approaching max_tokens parameter
                if output_tokens > 0:
                    output_utilization = (output_tokens / max_tokens) * 100 if max_tokens > 0 else 0
                    if output_utilization > 80:
                        logger.warning(f"⚠️ High output token usage: {output_tokens}/{max_tokens} ({output_utilization:.1f}%) - "
                                     f"response may have been cut off. Consider increasing max_tokens.")

            # Parse response
            return self._parse_ollama_response(response_data, use_prompt_based=not use_structured)

        except Exception as e:
            error_msg = str(e).lower()

            # Check if it's a grammar-related error or 400 Bad Request (often caused by grammar parser)
            is_grammar_error = "grammar" in error_msg or "unexpected empty" in error_msg
            is_bad_request = "400" in error_msg or "bad request" in error_msg

            if use_structured and (is_grammar_error or is_bad_request):
                logger.warning(
                    f"Structured output error detected (grammar parser or context overflow), "
                    f"falling back to prompt-based tool calling: {e}"
                )

                # Retry with prompt-based approach
                effective_system_prompt = system_prompt + self._tools_to_prompt(tools)
                ollama_messages = self._format_messages_for_ollama(effective_system_prompt, messages)

                # Remove tools from request
                request_data["messages"] = ollama_messages
                if "tools" in request_data:
                    del request_data["tools"]

                # Retry
                response = await self.client.post("/api/chat", json=request_data)
                response.raise_for_status()

                return self._parse_ollama_response(response.json(), use_prompt_based=True)

            # Re-raise if it's not a grammar error
            raise

    async def create_message_stream(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096
    ) -> AsyncIterator[Dict[str, Any]]:
        """
        Create a streaming message using Ollama.

        Note: Streaming with prompt-based tool calling is supported but
        tool calls will only be detected after the full message is received.
        """
        # Determine if we should use structured output or prompt-based approach
        use_structured = self.use_structured_output and tools and self.model_info.supports_tools

        # Modify system prompt if using prompt-based tool calling
        effective_system_prompt = system_prompt
        if tools and not use_structured:
            logger.info("Using prompt-based tool calling for streaming (structured output disabled)")
            effective_system_prompt = system_prompt + self._tools_to_prompt(tools)

        # Format messages
        ollama_messages = self._format_messages_for_ollama(effective_system_prompt, messages)

        # Build request
        request_data = {
            "model": self.model_id,
            "messages": ollama_messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }

        # Add tools if using structured output
        if use_structured:
            request_data["tools"] = self._convert_tools_to_ollama_format(tools)
            logger.info("Using structured output for streaming (grammar-based tool calling)")

        # Stream response with error handling
        try:
            async with self.client.stream("POST", "/api/chat", json=request_data) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.strip():
                        chunk = json.loads(line)
                        yield self._parse_stream_chunk(chunk)

        except Exception as e:
            error_msg = str(e).lower()

            # Check if it's a grammar-related error or 400 Bad Request
            is_grammar_error = "grammar" in error_msg or "unexpected empty" in error_msg
            is_bad_request = "400" in error_msg or "bad request" in error_msg

            if use_structured and (is_grammar_error or is_bad_request):
                logger.warning(
                    f"Structured output error in streaming (grammar parser or context overflow), "
                    f"falling back to prompt-based: {e}"
                )

                # Retry with prompt-based approach
                effective_system_prompt = system_prompt + self._tools_to_prompt(tools)
                ollama_messages = self._format_messages_for_ollama(effective_system_prompt, messages)

                # Remove tools from request
                request_data["messages"] = ollama_messages
                if "tools" in request_data:
                    del request_data["tools"]

                # Retry streaming
                async with self.client.stream("POST", "/api/chat", json=request_data) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line.strip():
                            chunk = json.loads(line)
                            yield self._parse_stream_chunk(chunk)
            else:
                # Re-raise if it's not a grammar error
                raise

    def _format_messages_for_ollama(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Convert Anthropic-style messages to Ollama format.

        Ollama uses a simpler format with role and content.
        Includes turn-aware truncation to prevent context overflow.
        """
        # Turn-aware truncation for context management
        OLLAMA_MAX_HISTORY_MESSAGES = 50
        original_count = len(messages)

        if original_count > OLLAMA_MAX_HISTORY_MESSAGES:
            first_user_idx = None
            for i, msg in enumerate(messages):
                if msg["role"] == "user":
                    first_user_idx = i
                    break

            min_truncate_at = (first_user_idx + 1) if first_user_idx is not None else 0
            truncate_at = max(min_truncate_at, len(messages) - OLLAMA_MAX_HISTORY_MESSAGES)

            for i in range(truncate_at, len(messages)):
                msg = messages[i]
                if msg["role"] == "user":
                    content = msg["content"]
                    has_tool_result = False
                    if isinstance(content, list):
                        has_tool_result = any(
                            isinstance(block, dict) and block.get("type") == "tool_result"
                            for block in content
                        )

                    if not has_tool_result:
                        truncate_at = i
                        break

            if truncate_at > min_truncate_at:
                if first_user_idx is not None and first_user_idx < truncate_at:
                    first_message = messages[first_user_idx]
                    messages = [first_message] + messages[truncate_at:]
                    logger.info(f"Truncating from {original_count} to {len(messages)} messages")
                else:
                    messages = messages[truncate_at:]
                    logger.info(f"Truncating from {original_count} to {len(messages)} messages")
            else:
                logger.warning(f"Could not find safe truncation point in {original_count} messages")

        if not messages:
            raise ValueError("Cannot send request to Ollama with no messages")

        formatted = []

        # Add system message first
        if system_prompt:
            formatted.append({
                "role": "system",
                "content": system_prompt
            })

        # Track mapping from tool_use_id to function name for function responses
        tool_use_id_to_name = {}

        # Convert messages with tool result truncation
        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            # Simplify content to string if it's complex
            if isinstance(content, list):
                # Extract text from content blocks and truncate tool results
                text_parts = []
                for block in content:
                    if isinstance(block, dict):
                        block_type = block.get("type")

                        if block_type == "text":
                            text_parts.append(block.get("text", ""))

                        elif block_type == "tool_use":
                            tool_use_id = block.get("id", "")
                            function_name = block.get("name", "")
                            if tool_use_id and function_name:
                                tool_use_id_to_name[tool_use_id] = function_name

                        elif block_type == "tool_result":
                            tool_use_id = block.get("tool_use_id", "")
                            result_content = block.get("content", "")

                            function_name = tool_use_id_to_name.get(tool_use_id, tool_use_id)

                            MAX_CODE_FILE_CHARS = 20000
                            MAX_SEARCH_CHARS = 20000
                            MAX_OUTPUT_CHARS = 3000

                            if function_name in ("read_file", "search_code", "grep_pattern", "search_files"):
                                max_chars = MAX_CODE_FILE_CHARS
                            elif function_name in ("list_files", "list_directory"):
                                max_chars = MAX_SEARCH_CHARS
                            else:
                                max_chars = MAX_OUTPUT_CHARS

                            if isinstance(result_content, str) and len(result_content) > max_chars:
                                original_length = len(result_content)
                                if function_name == "read_file":
                                    truncation_notice = (
                                        f"\n\n[... Content truncated at {max_chars} chars (file is {original_length} chars). "
                                        f"Use search_code or grep_pattern to find specific sections you need to edit.]"
                                    )
                                else:
                                    truncation_notice = (
                                        f"\n\n[... Output truncated. Showing first {max_chars} chars only.]"
                                    )

                                result_content = result_content[:max_chars] + truncation_notice
                                logger.info(
                                    f"Truncated {function_name} result: "
                                    f"{original_length} → {len(result_content)} chars "
                                    f"(saved ~{(original_length - len(result_content)) // 4} tokens)"
                                )

                            # Format tool results as text
                            text_parts.append(f"Tool result: {result_content}")

                content = "\n".join(text_parts)

            # Skip messages with completely empty content (causes Ollama to fail)
            if content and content.strip():
                formatted.append({
                    "role": role,
                    "content": content
                })
            else:
                logger.warning(f"Skipping message with empty content (role={role})")

        non_system_messages = [m for m in formatted if m["role"] != "system"]
        if not non_system_messages:
            logger.error("All messages filtered out (empty content)")
            formatted.append({"role": "user", "content": "Please proceed with the task."})

        return formatted

    def _convert_tools_to_ollama_format(self, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Convert Anthropic tool format to Ollama/OpenAI format.

        Ollama expects OpenAI-compatible tool format:
        {
            "type": "function",
            "function": {
                "name": "...",
                "description": "...",
                "parameters": { ... }
            }
        }

        Anthropic format is:
        {
            "name": "...",
            "description": "...",
            "input_schema": { ... }
        }
        """
        ollama_tools = []
        for tool in tools:
            ollama_tools.append({
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"]
                }
            })
        return ollama_tools

    def _parse_ollama_response(
        self,
        response: Dict[str, Any],
        use_prompt_based: bool = False
    ) -> AssistantMessage:
        """
        Parse Ollama response into AssistantMessage.

        Args:
            response: Raw Ollama API response
            use_prompt_based: If True, parse tool calls from text content

        Returns:
            AssistantMessage with properly formatted content
        """
        # Debug: Log raw response structure
        logger.debug(f"Raw Ollama response keys: {list(response.keys())}")

        # Ollama now returns OpenAI-compatible format
        # New format: {"choices": [{"message": {...}}]}
        # Old format: {"message": {...}}
        if "choices" in response:
            # OpenAI-compatible format (newer Ollama versions)
            message_data = response["choices"][0]["message"]
            logger.debug("Using OpenAI-compatible response format")
        else:
            # Legacy Ollama format
            message_data = response.get("message", {})
            logger.debug("Using legacy Ollama response format")

        content = message_data.get("content") or ""

        logger.debug(f"Extracted content length: {len(content)} chars")
        if not content:
            logger.debug("Content is empty (may have tool calls instead)")

        # Track if we encountered malformed function calls
        malformed_calls = []

        # Check for structured tool calls (from grammar-based approach)
        tool_calls = message_data.get("tool_calls", [])
        if tool_calls:
            # Convert to Anthropic-style content blocks with validation and cleaning
            content_blocks = []
            if content:
                content_blocks.append({"type": "text", "text": content})

            for tool_call in tool_calls:
                function_name = tool_call.get("function", {}).get("name", "")
                if not function_name or function_name.strip() == "":
                    logger.warning(f"Skipping malformed tool call: {tool_call}")
                    malformed_calls.append(tool_call)
                    continue

                # Parse arguments - in OpenAI format it's a JSON string
                arguments = tool_call.get("function", {}).get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                        logger.debug(f"Parsed tool arguments from JSON string")
                    except json.JSONDecodeError as e:
                        logger.error(f"Failed to parse tool arguments JSON: {arguments[:100]}, error: {e}")
                        arguments = {}

                cleaned_args = {}
                for key, value in arguments.items():
                    if isinstance(value, str):
                        value = remove_markdown_artifacts(value)
                        value = unescape_ollama_content(value)
                        value = fix_model_html_escaping(value)
                        value = remove_invalid_chars(value)
                    cleaned_args[key] = value

                logger.debug(f"Tool call: {function_name} (args cleaned: {len(cleaned_args)} params)")

                content_blocks.append({
                    "type": "tool_use",
                    "id": tool_call.get("id", f"tool_{len(content_blocks)}"),
                    "name": function_name,
                    "input": cleaned_args
                })

            content = content_blocks
            logger.debug(f"Extracted {len(tool_calls)} structured tool calls ({len(content_blocks)} valid)")

        elif use_prompt_based and content:
            parsed_tool_calls = self._parse_text_tool_calls(content)

            if parsed_tool_calls:
                content_blocks = []

                for i, tool_call in enumerate(parsed_tool_calls):
                    function_name = tool_call.get("name", "")
                    if not function_name or function_name.strip() == "":
                        logger.warning(f"Skipping prompt-based tool call with empty name")
                        malformed_calls.append(tool_call)
                        continue

                    # Apply content cleaning to arguments
                    raw_args = tool_call.get("input", {})
                    cleaned_args = {}
                    for key, value in raw_args.items():
                        if isinstance(value, str):
                            value = remove_markdown_artifacts(value)
                            value = unescape_ollama_content(value)
                            value = fix_model_html_escaping(value)
                            value = remove_invalid_chars(value)
                        cleaned_args[key] = value

                    content_blocks.append({
                        "type": "tool_use",
                        "id": f"tool_{i}",
                        "name": function_name,
                        "input": cleaned_args
                    })

                content = content_blocks
            else:
                # No tool calls found, return as text
                content = [{"type": "text", "text": content}]

        elif content:
            content = [{"type": "text", "text": content}]
        else:
            content = []

        if not content and malformed_calls:
            error_msg = (
                "I encountered an issue with my tool calls. "
                "Let me break this down into smaller steps:\n"
                "1. I'll read one file at a time\n"
                "2. I'll use simple, focused tool calls\n"
                "3. I'll avoid complex nested operations\n\n"
                "Let me try again with a simpler approach."
            )
            logger.error(f"All tool calls malformed ({len(malformed_calls)}), returning recovery message")
            content = [{"type": "text", "text": error_msg}]

        elif not content:
            finish_reason = None
            if "choices" in response:
                finish_reason = response["choices"][0].get("finish_reason", "UNKNOWN")
            else:
                finish_reason = response.get("done_reason", "UNKNOWN")

            logger.error(f"Empty response from Ollama: finish_reason={finish_reason}")

            fallback_msg = (
                "I need to proceed more carefully. Let me break this task into smaller steps:\n"
                "1. First, I'll identify what I need to do\n"
                "2. Then, I'll use one tool at a time\n"
                "3. I'll verify each step before proceeding\n\n"
                "Starting with the first step now."
            )
            logger.warning("Response has no content blocks, returning recovery message")
            content = [{"type": "text", "text": fallback_msg}]

        # Log parsed content
        tool_uses = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
        if tool_uses:
            logger.debug(f"Parsed {len(tool_uses)} tool use(s) from response")
        else:
            logger.debug(f"Parsed text response (no tool uses)")

        # Log warning if we skipped malformed calls but still have valid content
        if malformed_calls and tool_uses:
            logger.warning(
                f"Skipped {len(malformed_calls)} malformed tool call(s) "
                f"but successfully parsed {len(tool_uses)} valid tool use(s)"
            )

        # Extract usage if available
        usage = None
        if "usage" in response:
            # OpenAI-compatible format
            usage_data = response["usage"]
            usage = Usage(
                input_tokens=usage_data.get("prompt_tokens", 0),
                output_tokens=usage_data.get("completion_tokens", 0),
                total_tokens=usage_data.get("total_tokens", 0)
            )
        elif "prompt_eval_count" in response or "eval_count" in response:
            # Legacy Ollama format
            usage = Usage(
                input_tokens=response.get("prompt_eval_count", 0),
                output_tokens=response.get("eval_count", 0),
                total_tokens=response.get("prompt_eval_count", 0) + response.get("eval_count", 0)
            )

        # Extract stop reason
        if "choices" in response:
            # OpenAI-compatible format
            stop_reason = response["choices"][0].get("finish_reason")
        else:
            # Legacy Ollama format
            stop_reason = response.get("done_reason")

        return AssistantMessage(
            content=content,
            stop_reason=stop_reason,
            usage=usage
        )

    def _parse_stream_chunk(self, chunk: Dict[str, Any]) -> Dict[str, Any]:
        """Parse a streaming chunk"""
        return {
            "type": "chunk",
            "data": chunk
        }

    async def close(self):
        """Close the HTTP client"""
        await self.client.aclose()
