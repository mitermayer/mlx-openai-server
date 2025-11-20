import gc
import time
import uuid
import asyncio
import json
from http import HTTPStatus
from fastapi import HTTPException
from loguru import logger
from ..models.mlx_lm import MLX_LM
from ..core.queue import RequestQueue
from .parser import ParserFactory
from ..utils.errors import create_error_response
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple
from ..schemas.openai import ChatCompletionRequest, EmbeddingRequest, UsageInfo


class MLXLMHandler:
    """
    Handler class for making requests to the underlying MLX text-only language model service.
    Provides request queuing, metrics tracking, and robust error handling.
    """

    def __init__(
        self,
        model_path: str,
        context_length: int = 32768,
        max_concurrency: int = 1,
        enable_auto_tool_choice: bool = False,
        tool_call_parser: str = None,
        reasoning_parser: str = None,
        trust_remote_code: bool = False,
    ):
        """
        Initialize the handler with the specified model path.

        Args:
            model_path (str): Path to the model directory.
            context_length (int): Maximum context length for the model.
            max_concurrency (int): Maximum number of concurrent model inference tasks.
            enable_auto_tool_choice (bool): Enable automatic tool choice.
            tool_call_parser (str): Name of the tool call parser to use (qwen3, glm4_moe, harmony, minimax, ...)
            reasoning_parser (str): Name of the reasoning parser to use (qwen3, qwen3_next, glm4_moe, harmony, minimax, ...)
            trust_remote_code (bool): Enable trust_remote_code when loading models.
        """
        self.model_path = model_path
        self.model = MLX_LM(
            model_path, context_length, trust_remote_code=trust_remote_code
        )
        self.model_created = int(
            time.time()
        )  # Store creation time when model is loaded
        self.model_type = self.model.get_model_type()

        # Store parser configuration
        self.enable_auto_tool_choice = enable_auto_tool_choice
        self.tool_call_parser = tool_call_parser
        self.reasoning_parser = reasoning_parser

        # Initialize request queue for text tasks
        self.request_queue = RequestQueue(max_concurrency=max_concurrency)

        # Initialize message converter for supported models
        self.converter = ParserFactory.create_converter(self.model_type)

        logger.info(f"Initialized MLXHandler with model path: {model_path}")

    def _create_parsers(self) -> Tuple[Optional[Any], Optional[Any]]:
        """
        Create appropriate parsers based on model type and available tools.
        Uses ParserFactory for centralized parser creation logic.

        Returns:
            Tuple of (thinking_parser, tool_parser)
        """

        return ParserFactory.create_parsers(
            model_type=self.model_type,
            manual_reasoning_parser=self.reasoning_parser,
            manual_tool_parser=self.tool_call_parser,
        )

    def _count_tokens(self, text: str) -> int:
        """
        Count the number of tokens in a text string.

        Args:
            text: The text to count tokens for.

        Returns:
            int: The number of tokens.
        """
        if not text:
            return 0
        tokens = self.model.tokenizer.encode(text, add_special_tokens=False)
        return len(tokens)

    def _count_message_tokens(self, messages: List[Dict[str, str]], **kwargs) -> int:
        """
        Count the number of tokens in a list of messages after applying chat template.

        Args:
            messages: List of messages to count tokens for.
            **kwargs: Additional arguments to pass to apply_chat_template.

        Returns:
            int: The number of prompt tokens.
        """
        try:
            input_tokens = self.model.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, **kwargs
            )
            return len(input_tokens)
        except Exception as e:
            logger.warning(f"Failed to count message tokens: {str(e)}")
            # Fallback: rough estimate
            total_text = " ".join(
                [
                    msg.get("content", "")
                    for msg in messages
                    if isinstance(msg.get("content"), str)
                ]
            )
            return self._count_tokens(total_text)

    def _extract_model_metadata(self) -> Dict[str, Any]:
        """
        Extract metadata from the loaded MLX model.

        Returns:
            dict: Metadata about the model including context_length, backend, etc.
        """
        metadata = {
            "backend": "mlx",
            "modality": "text",
        }

        # Add context length
        if hasattr(self.model, "max_kv_size"):
            metadata["context_length"] = self.model.max_kv_size

        # Add vocab size if available
        if hasattr(self.model.tokenizer, "vocab_size"):
            metadata["vocab_size"] = self.model.tokenizer.vocab_size

        # Add model family/type if available
        if hasattr(self.model, "model_type") and self.model.model_type:
            metadata["model_family"] = self.model.model_type

        # Add dtype info if available from model config
        if hasattr(self.model.model, "dtype"):
            metadata["dtype"] = str(self.model.model.dtype)

        # Add load settings
        metadata["load_settings"] = {"model_path": self.model_path, "model_type": "lm"}

        return metadata

    async def get_models(self) -> List[Dict[str, Any]]:
        """
        Get list of available models with their metadata.
        """
        try:
            return [
                {
                    "id": self.model_path,
                    "object": "model",
                    "created": self.model_created,
                    "owned_by": "local",
                    "metadata": self._extract_model_metadata(),
                }
            ]
        except Exception as e:
            logger.error(f"Error getting models: {str(e)}")
            return []

    async def initialize(self, queue_config: Optional[Dict[str, Any]] = None):
        """Initialize the handler and start the request queue."""
        if not queue_config:
            queue_config = {"max_concurrency": 1, "timeout": 300, "queue_size": 100}
        self.request_queue = RequestQueue(
            max_concurrency=queue_config.get("max_concurrency"),
            timeout=queue_config.get("timeout"),
            queue_size=queue_config.get("queue_size"),
        )
        await self.request_queue.start(self._process_request)
        logger.info("Initialized MLXHandler and started request queue")

    async def generate_text_stream(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[str, None]:
        """
        Generate a streaming response for text-only chat completion requests.
        Uses the request queue for handling concurrent requests.

        Args:
            request: ChatCompletionRequest object containing the messages.

        Yields:
            str or dict: Response chunks (str) followed by usage info (dict) at the end.
        """
        request_id = f"text-{uuid.uuid4()}"

        try:
            chat_messages, model_params = await self._prepare_text_request(request)

            # Count prompt tokens
            chat_template_kwargs = model_params.get("chat_template_kwargs", {})
            prompt_tokens = self._count_message_tokens(
                chat_messages, **chat_template_kwargs
            )

            request_data = {"messages": chat_messages, "stream": True, **model_params}
            response_generator, prompt_tokens = await self.request_queue.submit(
                request_id, request_data
            )
            # Create appropriate parsers for this model type

            thinking_parser, tool_parser = self._create_parsers()

            is_first_chunk = True
            completion_chunks = []  # Accumulate completion for token counting
            after_thinking_close_content = None

            if thinking_parser and ParserFactory.has_special_parsing(
                self.reasoning_parser
            ):
                for chunk in response_generator:
                    if not chunk or not chunk.text:
                        continue
                    text = chunk.text
                    completion_chunks.append(text)
                    parsed_content, is_complete = thinking_parser.parse_stream(text)
                    if parsed_content:
                        yield parsed_content
                    if is_complete:
                        break
            else:
                if ParserFactory.respects_enable_thinking(self.reasoning_parser):
                    enable_thinking = chat_template_kwargs.get("enable_thinking", True)
                    if not enable_thinking:
                        thinking_parser = None

                # # Process streaming response
                for chunk in response_generator:
                    if not chunk or not chunk.text:
                        continue

                    text = chunk.text
                    completion_chunks.append(text)

                    if is_first_chunk:
                        if (
                            thinking_parser
                            and ParserFactory.needs_redacted_reasoning_prefix(
                                self.reasoning_parser
                            )
                        ):
                            text = thinking_parser.get_thinking_open() + text
                        is_first_chunk = False

                    if thinking_parser:
                        parsed_content, is_complete = thinking_parser.parse_stream(text)
                        after_thinking_close_content = None
                        if parsed_content:
                            if isinstance(parsed_content, dict):
                                after_thinking_close_content = parsed_content.pop(
                                    "content", None
                                )
                            yield parsed_content
                        if is_complete:
                            thinking_parser = None
                        if after_thinking_close_content:
                            text = after_thinking_close_content
                        else:
                            continue

                    if tool_parser:
                        parsed_content, _ = tool_parser.parse_stream(text)
                        if parsed_content:
                            yield parsed_content
                        continue

                    yield text

            # Count completion tokens and yield usage info at the end
            completion_text = "".join(completion_chunks)
            completion_tokens = self._count_tokens(completion_text)
            total_tokens = prompt_tokens + completion_tokens

            yield {
                "__usage__": UsageInfo(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                )
            }

        except asyncio.QueueFull:
            logger.error("Too many requests. Service is at capacity.")
            content = create_error_response(
                "Too many requests. Service is at capacity.",
                "rate_limit_exceeded",
                HTTPStatus.TOO_MANY_REQUESTS,
            )
            raise HTTPException(status_code=429, detail=content)
        except Exception as e:
            logger.error(
                f"Error in text stream generation for request {request_id}: {str(e)}"
            )
            content = create_error_response(
                f"Failed to generate text stream: {str(e)}",
                "server_error",
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            raise HTTPException(status_code=500, detail=content)

    async def generate_text_response(
        self, request: ChatCompletionRequest
    ) -> Dict[str, Any]:
        """
        Generate a complete response for text-only chat completion requests.
        Uses the request queue for handling concurrent requests.

        Args:
            request: ChatCompletionRequest object containing the messages.

        Returns:
            dict: Response content and usage info.
        """
        request_id = f"text-{uuid.uuid4()}"

        try:
            chat_messages, model_params = await self._prepare_text_request(request)

            # Count prompt tokens
            chat_template_kwargs = model_params.get("chat_template_kwargs", {})
            prompt_tokens = self._count_message_tokens(
                chat_messages, **chat_template_kwargs
            )

            request_data = {"messages": chat_messages, "stream": False, **model_params}
            response, prompt_tokens = await self.request_queue.submit(
                request_id, request_data
            )

            # Count completion tokens
            completion_tokens = self._count_tokens(
                response if isinstance(response, str) else response.get("content", "")
            )
            total_tokens = prompt_tokens + completion_tokens

            # Create usage info
            usage = UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            )

            # Create appropriate parsers for this model type
            thinking_parser, tool_parser = self._create_parsers()

            enable_thinking = chat_template_kwargs.get("enable_thinking", True)

            if ParserFactory.respects_enable_thinking(self.reasoning_parser):
                if not enable_thinking:
                    thinking_parser = None

            if not thinking_parser and not tool_parser:
                return {"response": response, "usage": usage}

            response_text = response

            if thinking_parser and ParserFactory.has_special_parsing(
                self.reasoning_parser
            ):
                # Handle parsers with special parsing logic (e.g., harmony returns dict)
                parsed = thinking_parser.parse(response_text)
                return {"response": parsed, "usage": usage}

            if thinking_parser and ParserFactory.needs_redacted_reasoning_prefix(
                self.reasoning_parser
            ):
                # Add thinking tag to response for parsers that need it
                response_text = thinking_parser.get_thinking_open() + response_text

            parsed_response = {
                "reasoning_content": None,
                "tool_calls": None,
                "content": None,
            }

            if thinking_parser:
                thinking_response, response_text = thinking_parser.parse(response_text)
                parsed_response["reasoning_content"] = thinking_response

            if tool_parser:
                tool_response, response_text = tool_parser.parse(response_text)
                parsed_response["tool_calls"] = tool_response
            parsed_response["content"] = response_text

            return {"response": parsed_response, "usage": usage}

        except asyncio.QueueFull:
            logger.error("Too many requests. Service is at capacity.")
            content = create_error_response(
                "Too many requests. Service is at capacity.",
                "rate_limit_exceeded",
                HTTPStatus.TOO_MANY_REQUESTS,
            )
            raise HTTPException(status_code=429, detail=content)
        except Exception as e:
            logger.error(f"Error in text response generation: {str(e)}")
            content = create_error_response(
                f"Failed to generate text response: {str(e)}",
                "server_error",
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            raise HTTPException(status_code=500, detail=content)

    async def generate_embeddings_response(self, request: EmbeddingRequest):
        """
        Generate embeddings for a given text input.

        Args:
            request: EmbeddingRequest object containing the text input.

        Returns:
            List[float]: Embeddings for the input text.
        """
        try:
            # Create a unique request ID
            request_id = f"embeddings-{uuid.uuid4()}"
            if isinstance(request.input, str):
                request.input = [request.input]
            request_data = {
                "type": "embeddings",
                "input": request.input,
                "model": request.model,
            }

            # Submit to the request queue
            response = await self.request_queue.submit(request_id, request_data)

            return response

        except Exception as e:
            logger.error(f"Error in embeddings generation: {str(e)}")
            content = create_error_response(
                f"Failed to generate embeddings: {str(e)}",
                "server_error",
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            raise HTTPException(status_code=500, detail=content)

    async def _process_request(self, request_data: Dict[str, Any]) -> str:
        """
        Process a text request. This is the worker function for the request queue.

        Args:
            request_data: Dictionary containing the request data.

        Returns:
            str: The model's response.
        """
        try:
            # Check if the request is for embeddings
            if request_data.get("type") == "embeddings":
                result = self.model.get_embeddings(request_data["input"])
                # Force garbage collection after embeddings
                gc.collect()
                return result

            # Extract request parameters
            messages = request_data.get("messages", [])
            stream = request_data.get("stream", False)

            # Remove these keys from model_params
            model_params = request_data.copy()
            model_params.pop("messages", None)
            model_params.pop("stream", None)

            # --- FIX 1: Unpack chat_template_kwargs for mlx_lm ---
            # The model expects 'tools', 'tool_choice' etc. as top-level arguments
            if "chat_template_kwargs" in model_params:
                kwargs = model_params.pop("chat_template_kwargs")
                if kwargs and isinstance(kwargs, dict):
                    # Use .items() to safely iterate and unpack the dictionary
                    for key, value in kwargs.items():
                        if (
                            key not in model_params
                        ):  # Don't overwrite existing top-level params
                            model_params[key] = value
            # --- END OF FIX 1 ---

            # --- FIX 2: Filter None values from all messages FIRST ---
            # The mlx_lm library (or transformers) fails if message
            # dictionaries contain top-level 'None' values (like 'tool_calls: None').
            refined_messages = []
            for message in messages:
                if isinstance(message, dict):
                    # Create a new dict, keeping only keys where the value is not None
                    cleaned_message = {
                        k: v for k, v in message.items() if v is not None
                    }
                    refined_messages.append(cleaned_message)
                elif message:  # Keep non-dict, non-None messages if any
                    refined_messages.append(message)
            # --- END OF FIX 2 ---

            # --- FIX 3: Ensure tool_calls.function.arguments is a dict, not string ---
            # The Qwen3-Coder template (and others) expects 'arguments' to be a
            # dictionary, but OpenAI-formatted history provides it as a JSON string.
            # We must parse it before sending it to the model.
            for msg in refined_messages:
                if msg.get("role") == "assistant" and msg.get("tool_calls"):
                    new_tool_calls = []
                    for tc in msg.get("tool_calls", []):  # Iterate safely
                        if (
                            isinstance(tc, dict)
                            and "function" in tc
                            and isinstance(tc.get("function"), dict)
                            and "arguments" in tc["function"]
                            and isinstance(tc["function"]["arguments"], str)
                        ):
                            try:
                                # Parse the JSON string into a dict
                                tc["function"]["arguments"] = json.loads(
                                    tc["function"]["arguments"]
                                )
                            except json.JSONDecodeError:
                                # If it's not valid JSON, leave it as a string
                                logger.warning(
                                    f"Failed to parse tool_call arguments as JSON: {tc['function']['arguments']}"
                                )
                                pass
                        new_tool_calls.append(tc)
                    msg["tool_calls"] = new_tool_calls
            # --- END OF FIX 3 ---

            # Apply message conversion if needed (operates on the *cleaned* messages)
            if self.converter:
                refined_messages = self.converter.convert_messages(refined_messages)

            # Call the model
            response = self.model(
                messages=refined_messages, stream=stream, **model_params
            )
            # Force garbage collection after model inference
            gc.collect()
            return response

        except Exception as e:
            logger.error(f"Error processing text request: {str(e)}")
            # Clean up on error
            gc.collect()
            raise

    async def get_queue_stats(self) -> Dict[str, Any]:
        """
        Get statistics from the request queue and performance metrics.

        Returns:
            Dict with queue and performance statistics.
        """
        queue_stats = self.request_queue.get_queue_stats()

        return {
            "queue_stats": queue_stats,
        }

    async def cleanup(self):
        """
        Cleanup resources and stop the request queue before shutdown.

        This method ensures all pending requests are properly cancelled
        and resources are released.
        """
        try:
            logger.info("Cleaning up MLXLMHandler resources")
            if hasattr(self, "request_queue"):
                await self.request_queue.stop()
            logger.info("MLXLMHandler cleanup completed successfully")
        except Exception as e:
            logger.error(f"Error during MLXLMHandler cleanup: {str(e)}")
            raise

    async def _prepare_text_request(
        self, request: ChatCompletionRequest
    ) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
        """
        Prepare a text request by parsing model parameters and verifying the format of messages.

        Args:
            request: ChatCompletionRequest object containing the messages.

        Returns:
            Tuple containing the formatted chat messages and model parameters.
        """
try:
            request_dict = request.model_dump()
            
            tools = request_dict.pop("tools", None)
            tool_choice = request_dict.pop("tool_choice", None)
            
            if tools:
                # --- FIX: Initialize chat_template_kwargs if it doesn't exist ---
                if "chat_template_kwargs" not in request_dict or request_dict["chat_template_kwargs"] is None:
                    request_dict["chat_template_kwargs"] = {}
                # --- END OF FIX ---
                
                # Enable auto tool choice if requested via CLI flag
                if self.enable_auto_tool_choice and tool_choice == "auto":
                    request_dict["chat_template_kwargs"]["tool_choice"] = "auto"
                elif tool_choice:
                    logger.warning("Tool choice has not supported yet, will be ignored.")
                
                request_dict["chat_template_kwargs"]["tools"] = tools

            if request_dict.get("response_format", None):
                response_format = request_dict.pop("response_format", None)
                if response_format.get("type") == "json_schema":
                    request_dict["schema"] = response_format.get(
                        "json_schema", None
                    ).get("schema", None)

            # Format chat messages and merge system messages into index 0
            chat_messages = []
            system_messages = []
            non_system_messages = []

# --- FIX: Make message list iteration robust against `None` ---
            messages_list = request_dict.get("messages")
            if messages_list is None:
                messages_list = []
            
            for message in messages_list:
            # --- END OF FIX ---
            
                # Handle content that might be a list of dictionaries (multimodal format)
                content = message.get("content", None)
                
                # --- FIX: Only skip if there is no content AND no tool calls ---
                if content is None and not message.get("tool_calls"):
                    continue
                # --- END OF FIX ---
                
                if isinstance(content, list):
                    # For LM models, extract only text content and concatenate
                    text_parts = []
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                            text_parts.append(item["text"])
                    content = "\n".join(text_parts) if text_parts else ""
                
                message["content"] = content
                # Separate system messages from other messages
                if message.get("role") == "system":
                    system_messages.append(message)
                else:
                    non_system_messages.append(message)

            # If there are system messages, merge them into a single system message at index 0
            if system_messages:
                # Combine all system message contents
                combined_system_content = "\n\n".join(
                    [msg["content"] for msg in system_messages if msg.get("content")]
                )

                # Create merged system message using the first system message as template
                merged_system_message = system_messages[0].copy()
                merged_system_message["content"] = combined_system_content

                # Add merged system message at index 0
                chat_messages.append(merged_system_message)

            # Add all non-system messages after the merged system message
            chat_messages.extend(non_system_messages)

            # --- FIX: Cleanup 'index': None from tool_calls ---
            # This can cause issues with Jinja templating
            for msg in chat_messages:
                if msg.get('role') == 'assistant' and msg.get('tool_calls'):
                    # Ensure tool_calls is a list before iterating
                    tool_calls_list = msg['tool_calls']
                    if isinstance(tool_calls_list, list):
                        for tc in tool_calls_list:
                            if isinstance(tc, dict) and 'index' in tc and tc['index'] is None:
                                del tc['index']
                
                # Also clean up tool_call_id if it's None in a tool role
                if msg.get('role') == 'tool' and 'tool_call_id' in msg and msg['tool_call_id'] is None:
                    del msg['tool_call_id']
            # --- END OF FIX ---

            return chat_messages, request_dict

        except Exception as e:
            logger.error(f"Failed to prepare text request: {str(e)}")
            content = create_error_response(
                f"Failed to process request: {str(e)}",
                "bad_request",
                HTTPStatus.BAD_REQUEST,
            )
            raise HTTPException(status_code=400, detail=content)
