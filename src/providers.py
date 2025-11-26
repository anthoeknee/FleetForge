"""LLM provider implementations with OpenAI API compatibility and rate limiting."""

import time
from abc import ABC, abstractmethod
from typing import Optional

from loguru import logger
from openai import AsyncOpenAI

from src.limiter import DualRateLimiter
from src.models import Provider
from src.telemetry import CostTracker
from src.utils import with_retry


class LLMProvider(ABC):
    """Abstract base class for LLM providers.

    Enforces a consistent interface for all concrete provider implementations.
    All providers must implement the generate method for LLM inference.
    """

    client: AsyncOpenAI

    @abstractmethod
    async def generate(
        self,
        messages: list[dict],
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
        response_format: Optional[dict] = None,
    ) -> str:
        """Generate text from LLM based on messages.

        Args:
            messages: List of message dicts with 'role' and 'content' keys
            max_tokens: Maximum tokens in response (provider-specific default if None)
            temperature: Sampling temperature (0.0 to 2.0)
            response_format: Optional response format dict for structured outputs
                            (e.g., {"type": "json_object"} for JSON mode)

        Returns:
            Generated text response from the LLM

        Raises:
            Exception: If generation fails or rate limits are exceeded
        """
        pass


class GroqProvider(LLMProvider):
    """Groq LLM provider with rate limiting.

    Uses AsyncOpenAI client configured for Groq's OpenAI-compatible API.
    Enforces dual RPM/TPM rate limits for Groq's free tier.

    Attributes:
        model: Model identifier (default: llama-3.3-70b-versatile)
        limiter: DualRateLimiter instance for rate control
    """

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
        max_rpm: int = 30,
        max_tpm: int = 12000,
    ) -> None:
        """Initialize Groq provider.

        Args:
            api_key: Groq API key
            model: Model ID to use (default: llama-3.3-70b-versatile)
            max_rpm: Maximum requests per minute (default: 30)
            max_tpm: Maximum tokens per minute (default: 12,000)
        """
        self.model = model
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )
        self.limiter = DualRateLimiter(max_rpm=max_rpm, max_tpm=max_tpm)

        logger.info(f"Initialized GroqProvider with model={model}, rpm={max_rpm}, tpm={max_tpm}")

    @with_retry(max_attempts=5)
    async def generate(
        self,
        messages: list[dict],
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
        response_format: Optional[dict] = None,
    ) -> str:
        """Generate text using Groq API.

        Args:
            messages: Conversation messages for the LLM
            max_tokens: Maximum response tokens (default: 1024)
            temperature: Sampling temperature (default: 0.7)
            response_format: Optional response format for structured outputs

        Returns:
            Generated text response

        Raises:
            Exception: If API call fails or rate limits exceeded
        """
        if max_tokens is None:
            max_tokens = 1024

        # Estimate tokens for rate limiting
        input_tokens = sum(len(msg.get("content", "").split()) * 1.3 for msg in messages)

        # Acquire rate limit permission
        await self.limiter.acquire(
            tokens=int(input_tokens),
            estimated_response_tokens=max_tokens,
        )

        logger.debug(f"Generating response from Groq with {len(messages)} messages")

        try:
            start_time = time.time()

            kwargs = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if response_format:
                kwargs["response_format"] = response_format

            response = await self.client.chat.completions.create(**kwargs)

            latency = time.time() - start_time
            content = response.choices[0].message.content

            # Track actual token usage from response
            output_tokens = response.usage.completion_tokens if response.usage else len(content.split())
            actual_input_tokens = response.usage.prompt_tokens if response.usage else int(input_tokens)

            # Track in telemetry
            tracker = CostTracker.get_instance()
            tracker.track(
                model=self.model,
                input_tokens=actual_input_tokens,
                output_tokens=output_tokens,
                latency=latency,
            )

            logger.debug(f"Received response from Groq ({len(content)} chars, {latency:.2f}s)")
            return content

        except Exception as e:
            logger.error(f"Groq generation failed: {e}")
            tracker = CostTracker.get_instance()
            tracker.track_error(self.model)
            raise


class CerebrasProvider(LLMProvider):
    """Cerebras LLM provider with rate limiting.

    Uses AsyncOpenAI client configured for Cerebras' OpenAI-compatible API.
    Enforces dual RPM/TPM rate limits for Cerebras' free tier.

    Attributes:
        model: Model identifier (default: coder-70b)
        limiter: DualRateLimiter instance for rate control
    """

    def __init__(
        self,
        api_key: str,
        model: str = "coder-70b",
        max_rpm: int = 30,
        max_tpm: int = 10000,
    ) -> None:
        """Initialize Cerebras provider.

        Args:
            api_key: Cerebras API key
            model: Model ID to use (default: coder-70b)
            max_rpm: Maximum requests per minute (default: 30)
            max_tpm: Maximum tokens per minute (default: 10,000)
        """
        self.model = model
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url="https://api.cerebras.ai/v1",
        )
        self.limiter = DualRateLimiter(max_rpm=max_rpm, max_tpm=max_tpm)

        logger.info(
            f"Initialized CerebrasProvider with model={model}, rpm={max_rpm}, tpm={max_tpm}"
        )

    @with_retry(max_attempts=5)
    async def generate(
        self,
        messages: list[dict],
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
        response_format: Optional[dict] = None,
    ) -> str:
        """Generate text using Cerebras API.

        Args:
            messages: Conversation messages for the LLM
            max_tokens: Maximum response tokens (default: 2048)
            temperature: Sampling temperature (default: 0.7)
            response_format: Optional response format for structured outputs

        Returns:
            Generated text response

        Raises:
            Exception: If API call fails or rate limits exceeded
        """
        if max_tokens is None:
            max_tokens = 2048

        # Estimate tokens for rate limiting
        input_tokens = sum(len(msg.get("content", "").split()) * 1.3 for msg in messages)

        # Acquire rate limit permission
        await self.limiter.acquire(
            tokens=int(input_tokens),
            estimated_response_tokens=max_tokens,
        )

        logger.debug(f"Generating response from Cerebras with {len(messages)} messages")

        try:
            start_time = time.time()

            kwargs = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if response_format:
                kwargs["response_format"] = response_format

            response = await self.client.chat.completions.create(**kwargs)

            latency = time.time() - start_time
            content = response.choices[0].message.content

            # Track actual token usage from response
            output_tokens = response.usage.completion_tokens if response.usage else len(content.split())
            actual_input_tokens = response.usage.prompt_tokens if response.usage else int(input_tokens)

            # Track in telemetry
            tracker = CostTracker.get_instance()
            tracker.track(
                model=self.model,
                input_tokens=actual_input_tokens,
                output_tokens=output_tokens,
                latency=latency,
            )

            logger.debug(f"Received response from Cerebras ({len(content)} chars, {latency:.2f}s)")
            return content

        except Exception as e:
            logger.error(f"Cerebras generation failed: {e}")
            tracker = CostTracker.get_instance()
            tracker.track_error(self.model)
            raise


class OpenAIProvider(LLMProvider):
    """OpenAI LLM provider with rate limiting.

    Uses AsyncOpenAI client configured for OpenAI's API.
    Enforces dual RPM/TPM rate limits for OpenAI's standard tier.

    Attributes:
        model: Model identifier (default: gpt-3.5-turbo)
        limiter: DualRateLimiter instance for rate control
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-3.5-turbo",
        max_rpm: int = 200,
        max_tpm: int = 90000,
    ) -> None:
        """Initialize OpenAI provider.

        Args:
            api_key: OpenAI API key
            model: Model ID to use (default: gpt-3.5-turbo)
            max_rpm: Maximum requests per minute (default: 200)
            max_tpm: Maximum tokens per minute (default: 90,000)
        """
        self.model = model
        self.client = AsyncOpenAI(api_key=api_key)
        self.limiter = DualRateLimiter(max_rpm=max_rpm, max_tpm=max_tpm)

        logger.info(f"Initialized OpenAIProvider with model={model}, rpm={max_rpm}, tpm={max_tpm}")

    @with_retry(max_attempts=5)
    async def generate(
        self,
        messages: list[dict],
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
        response_format: Optional[dict] = None,
    ) -> str:
        """Generate text using OpenAI API.

        Args:
            messages: Conversation messages for the LLM
            max_tokens: Maximum response tokens (default: 1024)
            temperature: Sampling temperature (default: 0.7)
            response_format: Optional response format for structured outputs

        Returns:
            Generated text response

        Raises:
            Exception: If API call fails or rate limits exceeded
        """
        if max_tokens is None:
            max_tokens = 1024

        # Estimate tokens for rate limiting
        input_tokens = sum(len(msg.get("content", "").split()) * 1.3 for msg in messages)

        # Acquire rate limit permission
        await self.limiter.acquire(
            tokens=int(input_tokens),
            estimated_response_tokens=max_tokens,
        )

        logger.debug(f"Generating response from OpenAI with {len(messages)} messages")

        try:
            start_time = time.time()

            kwargs = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if response_format:
                kwargs["response_format"] = response_format

            response = await self.client.chat.completions.create(**kwargs)

            latency = time.time() - start_time
            content = response.choices[0].message.content

            # Track actual token usage from response
            output_tokens = response.usage.completion_tokens if response.usage else len(content.split())
            actual_input_tokens = response.usage.prompt_tokens if response.usage else int(input_tokens)

            # Track in telemetry
            tracker = CostTracker.get_instance()
            tracker.track(
                model=self.model,
                input_tokens=actual_input_tokens,
                output_tokens=output_tokens,
                latency=latency,
            )

            logger.debug(f"Received response from OpenAI ({len(content)} chars, {latency:.2f}s)")
            return content

        except Exception as e:
            logger.error(f"OpenAI generation failed: {e}")
            tracker = CostTracker.get_instance()
            tracker.track_error(self.model)
            raise


def create_provider(
    provider_type: Provider,
    api_key: str,
    model: Optional[str] = None,
    max_rpm: Optional[int] = None,
    max_tpm: Optional[int] = None,
) -> LLMProvider:
    """Factory function to create LLM provider instances.

    Args:
        provider_type: Provider enum (GROQ, CEREBRAS, OPENAI)
        api_key: API key for the provider
        model: Optional model override
        max_rpm: Optional RPM limit override
        max_tpm: Optional TPM limit override

    Returns:
        Configured LLMProvider instance

    Raises:
        ValueError: If provider_type is unsupported
    """
    if provider_type == Provider.GROQ:
        return GroqProvider(
            api_key=api_key,
            model=model or "llama-3.3-70b-versatile",
            max_rpm=max_rpm or 30,
            max_tpm=max_tpm or 12000,
        )
    elif provider_type == Provider.CEREBRAS:
        return CerebrasProvider(
            api_key=api_key,
            model=model or "coder-70b",
            max_rpm=max_rpm or 30,
            max_tpm=max_tpm or 10000,
        )
    elif provider_type == Provider.OPENAI:
        return OpenAIProvider(
            api_key=api_key,
            model=model or "gpt-3.5-turbo",
            max_rpm=max_rpm or 200,
            max_tpm=max_tpm or 90000,
        )
    else:
        raise ValueError(f"Unsupported provider type: {provider_type}")
