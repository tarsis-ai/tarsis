"""
Google Gemini LLM Provider implementation.
"""

import os
import logging
from typing import List, Dict, Any, Optional, AsyncIterator

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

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


def unescape_gemini_content(content: str) -> str:
    """
    Unescape content that Gemini double-escapes.

    Gemini has a tendency to double-escape special characters in function
    call arguments and file content. This function reverses that.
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
    Remove markdown code block markers that Gemini sometimes adds.

    Gemini may wrap content in ```language or ``` markers.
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


class GeminiProvider(BaseLLMProvider):
    """
    Provider for Google Gemini models.

    Supports:
    - Gemini 2.5 Pro (1M token context)
    - Gemini 2.5 Flash (1M token context)
    - Gemini 2.5 Flash Lite (1M token context)
    - Tool calling
    - Streaming
    """

    # Model definitions
    MODELS = {
        "gemini-2.5-pro": ModelInfo(
            id="gemini-2.5-pro",
            name="Gemini 2.5 Pro",
            provider=ModelProvider.GEMINI,
            context_window=1048576,  # 1M input tokens
            supports_tools=True,
            supports_streaming=True
        ),
        "gemini-2.5-flash": ModelInfo(
            id="gemini-2.5-flash",
            name="Gemini 2.5 Flash",
            provider=ModelProvider.GEMINI,
            context_window=1048576,  # 1M input tokens
            supports_tools=True,
            supports_streaming=True
        ),
        "gemini-2.5-flash-lite": ModelInfo(
            id="gemini-2.5-flash-lite",
            name="Gemini 2.5 Flash Lite",
            provider=ModelProvider.GEMINI,
            context_window=1048576,  # 1M input tokens
            supports_tools=True,
            supports_streaming=True
        )
    }

    def __init__(self, model_id: str = "gemini-2.5-flash", api_key: Optional[str] = None):
        """
        Initialize Gemini provider.

        Args:
            model_id: Gemini model ID
            api_key: Google API key (or from GEMINI_API_KEY env var)
        """
        super().__init__(model_id, api_key)

        if genai is None:
            raise ImportError(
                "google-genai package is required for Gemini provider. "
                "Install with: pip install google-genai"
            )

        # Get API key from env if not provided
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Gemini API key required (set GEMINI_API_KEY env var)")

        # Initialize the client with the new API
        self.client = genai.Client(api_key=self.api_key)

        logger.info(f"Gemini provider initialized with model: {self.model_id}")

    @property
    def model_info(self) -> ModelInfo:
        """Get model information"""
        return self.MODELS.get(
            self.model_id,
            # Default fallback
            ModelInfo(
                id=self.model_id,
                name=self.model_id,
                provider=ModelProvider.GEMINI,
                context_window=1048576,  # Assume 1M default
                supports_tools=True,
                supports_streaming=True
            )
        )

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
        Create a message using Gemini API.

        Args:
            system_prompt: System prompt
            messages: Conversation history
            tools: Available tools (in Anthropic format)
            temperature: Sampling temperature
            max_tokens: Max tokens to generate

        Returns:
            AssistantMessage with response
        """
        # Convert messages to Gemini format
        gemini_messages = self._format_messages_for_gemini(messages)

        # Convert tools if provided
        gemini_tools = None
        if tools:
            gemini_tools = self._convert_tools_to_gemini_format(tools)

        # Build configuration using types.GenerateContentConfig
        if "pro" in self.model_id.lower():
            actual_max_tokens = max(max_tokens, 65536)
        else:
            actual_max_tokens = max(max_tokens, 32768)
        config_params = {
            'temperature': 0,
            'max_output_tokens': actual_max_tokens,
        }

        # Add system instruction if provided
        if system_prompt:
            config_params['system_instruction'] = system_prompt

        # Add tools if provided
        if gemini_tools:
            config_params['tools'] = gemini_tools
            config_params['tool_config'] = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.ANY
                )
            )
            logger.debug(f"🔧 Tool calling mode set to ANY (forced) for {len(gemini_tools[0].function_declarations)} tools")

        # Create typed config object
        config = types.GenerateContentConfig(**config_params)

        logger.debug(f"Creating Gemini message with {len(gemini_messages)} messages, "
                    f"max_tokens={max_tokens} → actual={actual_max_tokens}, tools={'enabled' if gemini_tools else 'disabled'}")

        # Generate content using the new API
        response = self.client.models.generate_content(
            model=self.model_id,
            contents=gemini_messages,
            config=config
        )

        # Log response details
        if hasattr(response, 'usage_metadata'):
            output_tokens = response.usage_metadata.candidates_token_count
            # Handle None case - some responses don't have token counts yet
            if output_tokens is not None:
                utilization = (output_tokens / actual_max_tokens) * 100 if actual_max_tokens > 0 else 0
                logger.debug(f"Token usage: input={response.usage_metadata.prompt_token_count}, "
                            f"output={output_tokens}/{actual_max_tokens} ({utilization:.1f}%)")
                # Warn if approaching limit (>80% utilization)
                if utilization > 80:
                    logger.warning(f"⚠️ High output token usage: {output_tokens}/{actual_max_tokens} ({utilization:.1f}%) - "
                                 f"consider increasing max_tokens or simplifying prompts")
            else:
                logger.debug(f"Token usage: input={response.usage_metadata.prompt_token_count}, "
                            f"output=unknown (not yet available)")

        logger.debug(f"Response received with {len(response.candidates) if hasattr(response, 'candidates') else 0} candidates")

        # Parse response
        return self._parse_gemini_response(response)

    async def create_message_stream(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096
    ) -> AsyncIterator[Dict[str, Any]]:
        """
        Create a streaming message using Gemini.

        Yields stream events.
        """
        # Convert messages to Gemini format
        gemini_messages = self._format_messages_for_gemini(messages)

        # Convert tools if provided
        gemini_tools = None
        if tools:
            gemini_tools = self._convert_tools_to_gemini_format(tools)

        # Build configuration using types.GenerateContentConfig
        if "pro" in self.model_id.lower():
            actual_max_tokens = max(max_tokens, 65536)
        else:
            actual_max_tokens = max(max_tokens, 32768)
        config_params = {
            'temperature': 0,
            'max_output_tokens': actual_max_tokens,
        }

        # Add system instruction if provided
        if system_prompt:
            config_params['system_instruction'] = system_prompt

        # Add tools if provided
        if gemini_tools:
            config_params['tools'] = gemini_tools
            config_params['tool_config'] = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.ANY
                )
            )
            logger.debug(f"🔧 Tool calling mode set to ANY (forced) for {len(gemini_tools[0].function_declarations)} tools")

        # Create typed config object
        config = types.GenerateContentConfig(**config_params)

        # Stream response using the new API
        response = self.client.models.generate_content_stream(
            model=self.model_id,
            contents=gemini_messages,
            config=config
        )

        for chunk in response:
            yield self._parse_stream_chunk(chunk)

    def _format_messages_for_gemini(
        self,
        messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Convert Anthropic-style messages to Gemini format.

        Anthropic format:
        {
            "role": "user" | "assistant",
            "content": string | [{"type": "text", "text": "..."}, ...]
        }

        Gemini format:
        {
            "role": "user" | "model",
            "parts": [{"text": "..."}, ...]
        }
        """
        # Turn-aware truncation to prevent context overflow
        GEMINI_MAX_HISTORY_MESSAGES = 100
        original_count = len(messages)

        if original_count > GEMINI_MAX_HISTORY_MESSAGES:
            # Find the first user message
            first_user_idx = None
            for i, msg in enumerate(messages):
                if msg["role"] == "user":
                    first_user_idx = i
                    break

            # Find safe truncation point by working backwards
            min_truncate_at = (first_user_idx + 1) if first_user_idx is not None else 0
            truncate_at = max(min_truncate_at, len(messages) - GEMINI_MAX_HISTORY_MESSAGES)

            # Scan forward to find a safe truncation point (start of a new turn)
            for i in range(truncate_at, len(messages)):
                msg = messages[i]
                if msg["role"] == "user":
                    content = msg["content"]
                    # Check if this user message contains tool_result
                    has_tool_result = False
                    if isinstance(content, list):
                        has_tool_result = any(
                            isinstance(block, dict) and block.get("type") == "tool_result"
                            for block in content
                        )

                    # Safe truncation point found
                    if not has_tool_result:
                        truncate_at = i
                        break

            if truncate_at > min_truncate_at:
                if first_user_idx is not None and first_user_idx < truncate_at:
                    first_message = messages[first_user_idx]
                    messages = [first_message] + messages[truncate_at:]
                    logger.info(
                        f"Gemini optimization: Truncating conversation history from {original_count} to "
                        f"{len(messages)} messages (preserving first message + recent {len(messages)-1} messages)"
                    )
                else:
                    messages = messages[truncate_at:]
                    logger.info(
                        f"Gemini optimization: Truncating conversation history from {original_count} to "
                        f"{len(messages)} messages (turn-aware to preserve function call/response pairs)"
                    )
            else:
                logger.warning(
                    f"Gemini optimization: Could not find safe truncation point in {original_count} messages, "
                    f"keeping all messages (may risk context overflow)"
                )

        formatted = []
        # Track mapping from tool_use_id to function name for function responses
        tool_use_id_to_name = {}

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            # Map role
            gemini_role = "model" if role == "assistant" else role

            # Convert content to parts
            parts = []

            if isinstance(content, str):
                # Simple text content
                parts.append({"text": content})
            elif isinstance(content, list):
                # Content blocks
                for block in content:
                    if isinstance(block, dict):
                        block_type = block.get("type")

                        if block_type == "text":
                            parts.append({"text": block.get("text", "")})

                        elif block_type == "tool_use":
                            tool_use_id = block.get("id", "")
                            function_name = block.get("name", "")
                            if tool_use_id and function_name:
                                tool_use_id_to_name[tool_use_id] = function_name

                        elif block_type == "tool_result":
                            # Convert tool result to function response
                            tool_use_id = block.get("tool_use_id", "")
                            result_content = block.get("content", "")

                            # Look up the actual function name from our mapping
                            function_name = tool_use_id_to_name.get(tool_use_id, tool_use_id)

                            if not function_name:
                                logger.warning(f"Could not find function name for tool_use_id: {tool_use_id}")
                                continue

                            # Truncate large tool results based on tool type
                            MAX_CODE_FILE_CHARS = 50000
                            MAX_SEARCH_CHARS = 50000
                            MAX_OUTPUT_CHARS = 5000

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
                                        f"\n\n[... Output truncated. Original length: {original_length} chars. "
                                        f"Showing first {max_chars} chars only.]"
                                    )

                                result_content = result_content[:max_chars] + truncation_notice
                                logger.info(
                                    f"Truncated {function_name} result: "
                                    f"{original_length} → {len(result_content)} chars "
                                    f"(saved ~{(original_length - len(result_content)) // 4} tokens)"
                                )

                            # Use typed Part object for function response
                            function_response_part = types.Part.from_function_response(
                                name=function_name,
                                response={'result': result_content}
                            )
                            parts.append(function_response_part)

            if parts:
                formatted.append({
                    "role": gemini_role,
                    "parts": parts
                })

        return formatted

    def _convert_tools_to_gemini_format(self, tools: List[Dict[str, Any]]) -> List[Any]:
        """
        Convert Anthropic tool format to Gemini format.

        Anthropic format:
        {
            "name": "tool_name",
            "description": "...",
            "input_schema": {...}
        }

        New Gemini API format:
        types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name="tool_name",
                description="...",
                parameters_json_schema={...}  # Standard JSON schema
            )
        ])
        """
        function_declarations = []

        for tool in tools:
            # Use standard JSON schema (already in correct format from Anthropic)
            input_schema = tool["input_schema"]

            function_declaration = types.FunctionDeclaration(
                name=tool["name"],
                description=tool["description"],
                parameters_json_schema=input_schema
            )
            function_declarations.append(function_declaration)

        # Wrap all function declarations in a single Tool object
        gemini_tool = types.Tool(function_declarations=function_declarations)

        logger.debug(f"Converted {len(tools)} tools to Gemini format")

        return [gemini_tool]  # Return as list containing single Tool object

    def _parse_gemini_response(self, response: Any) -> AssistantMessage:
        """
        Parse Gemini response into AssistantMessage.

        Converts Gemini format to Anthropic-compatible format.
        """
        content_blocks = []

        # Extract text content
        try:
            if hasattr(response, 'text') and response.text:
                content_blocks.append({"type": "text", "text": response.text})
        except ValueError as e:
            # response.text raises ValueError if there's no text (e.g., only function calls)
            logger.debug(f"No text in response: {e}")

        malformed_calls = []

        if not hasattr(response, 'candidates') or not response.candidates:
            logger.warning("Response has no candidates")

        if hasattr(response, 'candidates') and response.candidates:
            candidate = response.candidates[0]

            if not hasattr(candidate, 'content'):
                logger.warning("Candidate has no content attribute")
            elif not hasattr(candidate.content, 'parts'):
                logger.warning("Candidate content has no parts attribute")
            elif candidate.content.parts is None:
                logger.warning("Candidate content parts is None")

            if (hasattr(candidate, 'content') and
                hasattr(candidate.content, 'parts') and
                candidate.content.parts is not None):

                if not candidate.content.parts:
                    logger.warning("Response has content but no parts")

                tool_call_index = 0
                for part in candidate.content.parts:
                    if hasattr(part, 'function_call'):
                        fc = part.function_call

                        if not hasattr(fc, 'name') or not fc.name or fc.name.strip() == "":
                            args_info = dict(fc.args) if hasattr(fc, 'args') and fc.args else {}
                            logger.warning(f"Skipping malformed function call with empty name. Args: {args_info}")
                            malformed_calls.append(args_info)
                            continue

                        raw_args = dict(fc.args) if fc.args else {}
                        cleaned_args = {}

                        for key, value in raw_args.items():
                            if isinstance(value, str):
                                value = remove_markdown_artifacts(value)
                                value = unescape_gemini_content(value)
                                value = fix_model_html_escaping(value)
                                value = remove_invalid_chars(value)
                            cleaned_args[key] = value

                        logger.debug(f"Tool call: {fc.name} (args cleaned: {len(raw_args)} params)")

                        content_blocks.append({
                            "type": "tool_use",
                            "id": f"tool_{tool_call_index}",  # Generate ID
                            "name": fc.name,
                            "input": cleaned_args
                        })
                        tool_call_index += 1

                    elif hasattr(part, 'text') and part.text:
                        if not any(b.get('type') == 'text' for b in content_blocks):
                            content_blocks.append({"type": "text", "text": part.text})

                    elif not hasattr(part, 'function_call'):
                        logger.debug(f"Encountered non-function-call part: {type(part).__name__}")

        if not content_blocks and malformed_calls:
            error_msg = (
                "I encountered an issue with my tool calls. "
                "Let me break this down into smaller steps:\n"
                "1. I'll read one file at a time\n"
                "2. I'll use simple, focused tool calls\n"
                "3. I'll avoid complex nested operations\n\n"
                "Let me try again with a simpler approach."
            )
            logger.error(f"All function calls were malformed ({len(malformed_calls)}), returning recovery message")
            content_blocks = [{"type": "text", "text": error_msg}]
        elif not content_blocks:
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                finish_reason = getattr(candidate, 'finish_reason', 'UNKNOWN')
                safety_ratings = getattr(candidate, 'safety_ratings', [])
                has_parts = hasattr(candidate, 'content') and hasattr(candidate.content, 'parts')
                parts_value = candidate.content.parts if has_parts else None

                logger.error(
                    f"Empty response - finish_reason: {finish_reason}, "
                    f"safety_ratings: {safety_ratings}, has_parts: {has_parts}"
                )
            else:
                logger.error("Empty response: No candidates")

            fallback_msg = (
                "I need to proceed more carefully. Let me break this task into smaller steps:\n"
                "1. First, I'll identify what I need to do\n"
                "2. Then, I'll use one tool at a time\n"
                "3. I'll verify each step before proceeding\n\n"
                "Starting with the first step now."
            )
            logger.warning("Response has no content blocks, returning recovery message")
            content_blocks = [{"type": "text", "text": fallback_msg}]

        tool_uses = [b for b in content_blocks if b.get("type") == "tool_use"]
        if tool_uses:
            logger.debug(f"Parsed {len(tool_uses)} tool use(s) from response")
        else:
            logger.debug("Parsed text response (no tool uses)")

        if malformed_calls and tool_uses:
            logger.warning(f"Skipped {len(malformed_calls)} malformed call(s), parsed {len(tool_uses)} valid")

        # Extract usage metadata
        usage = None
        if hasattr(response, 'usage_metadata'):
            um = response.usage_metadata
            usage = Usage(
                input_tokens=getattr(um, 'prompt_token_count', 0),
                output_tokens=getattr(um, 'candidates_token_count', 0),
                total_tokens=getattr(um, 'total_token_count', 0)
            )

        stop_reason = None
        if hasattr(response, 'candidates') and response.candidates:
            candidate = response.candidates[0]

            if hasattr(candidate, 'safety_ratings') and candidate.safety_ratings:
                logger.debug(f"Safety ratings: {candidate.safety_ratings}")

            if hasattr(candidate, 'finish_reason'):
                finish_reason = str(candidate.finish_reason)
                logger.debug(f"Gemini finish_reason: {finish_reason}")

                if 'STOP' in finish_reason:
                    stop_reason = "end_turn"
                elif 'MAX_TOKENS' in finish_reason:
                    stop_reason = "max_tokens"
                elif 'MALFORMED_FUNCTION_CALL' in finish_reason:
                    logger.warning(f"Malformed function call: {finish_reason}")
                    stop_reason = "end_turn"
                elif 'SAFETY' in finish_reason:
                    logger.warning(f"Safety filter triggered: {finish_reason}")
                    stop_reason = "stop_sequence"
                elif 'RECITATION' in finish_reason:
                    logger.warning(f"Recitation detected: {finish_reason}")
                    stop_reason = "stop_sequence"
                elif 'OTHER' in finish_reason:
                    logger.warning(f"Unspecified stop reason: {finish_reason}")
                    stop_reason = "end_turn"
                else:
                    logger.warning(f"Unknown finish_reason: {finish_reason}")
                    stop_reason = "end_turn"
            else:
                logger.warning("Candidate has no finish_reason attribute")

        return AssistantMessage(
            content=content_blocks,
            stop_reason=stop_reason,
            usage=usage
        )

    def _parse_stream_chunk(self, chunk: Any) -> Dict[str, Any]:
        """
        Parse a streaming chunk.

        Returns a dictionary with chunk information.
        """
        chunk_data = {
            "type": "chunk",
            "data": {}
        }

        try:
            if hasattr(chunk, 'text') and chunk.text:
                chunk_data["data"]["text"] = chunk.text
        except ValueError:
            pass

        if hasattr(chunk, 'candidates') and chunk.candidates:
            candidate = chunk.candidates[0]
            if (hasattr(candidate, 'content') and
                hasattr(candidate.content, 'parts') and
                candidate.content.parts is not None):
                function_calls = []
                for part in candidate.content.parts:
                    if hasattr(part, 'function_call'):
                        fc = part.function_call
                        function_calls.append({
                            "name": fc.name,
                            "args": dict(fc.args) if fc.args else {}
                        })
                if function_calls:
                    chunk_data["data"]["function_calls"] = function_calls

        return chunk_data
