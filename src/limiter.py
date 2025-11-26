"""Rate limiting module implementing dual RPM/TPM constraints for API calls."""

import asyncio
import time

from loguru import logger


class DualRateLimiter:
    """Thread-safe async rate limiter handling both Requests Per Minute (RPM) and Tokens Per Minute (TPM).

    Uses a token bucket algorithm to smoothly distribute requests and maintain both rate limits
    concurrently. Acquiring permission blocks until both RPM and TPM constraints are satisfied.

    Attributes:
        max_rpm: Maximum requests allowed per minute
        max_tpm: Maximum tokens allowed per minute
    """

    def __init__(
        self,
        max_rpm: int,
        max_tpm: int,
    ) -> None:
        """Initialize the dual rate limiter.

        Args:
            max_rpm: Maximum requests per minute (must be > 0)
            max_tpm: Maximum tokens per minute (must be > 0)

        Raises:
            ValueError: If max_rpm or max_tpm is <= 0
        """
        if max_rpm <= 0:
            raise ValueError("max_rpm must be greater than 0")
        if max_tpm <= 0:
            raise ValueError("max_tpm must be greater than 0")

        self.max_rpm = max_rpm
        self.max_tpm = max_tpm

        # Token bucket state for RPM
        self._rpm_tokens = float(max_rpm)
        self._rpm_last_refill = time.monotonic()

        # Token bucket state for TPM
        self._tpm_tokens = float(max_tpm)
        self._tpm_last_refill = time.monotonic()

        # Async lock for thread-safety
        self._lock = asyncio.Lock()

        logger.debug(
            f"DualRateLimiter initialized: max_rpm={max_rpm}, max_tpm={max_tpm}"
        )

    def _refill_tokens(
        self,
        current_tokens: float,
        max_tokens: float,
        last_refill: float,
    ) -> tuple[float, float]:
        """Refill bucket tokens based on elapsed time.

        Implements token bucket algorithm: tokens refill at a constant rate
        determined by (max_tokens / 60 seconds).

        Args:
            current_tokens: Current token count
            max_tokens: Maximum tokens in bucket
            last_refill: Timestamp of last refill

        Returns:
            Tuple of (new_token_count, current_time)
        """
        now = time.monotonic()
        elapsed = now - last_refill

        if elapsed <= 0:
            return current_tokens, now

        # Tokens refill at rate of max_tokens per 60 seconds
        refill_rate = max_tokens / 60.0
        tokens_to_add = elapsed * refill_rate
        new_tokens = min(current_tokens + tokens_to_add, max_tokens)

        return new_tokens, now

    async def acquire(
        self,
        tokens: int = 1,
        estimated_response_tokens: int = 0,
    ) -> None:
        """Acquire permission to make a request with estimated token usage.

        This is an async context-friendly method that waits until both RPM and TPM
        constraints allow the request. It blocks the caller until constraints are satisfied.

        Args:
            tokens: Number of tokens to acquire for this request (input tokens)
            estimated_response_tokens: Estimated output tokens for response

        Raises:
            ValueError: If requested tokens exceed bucket capacity
        """
        total_tokens = tokens + estimated_response_tokens

        if total_tokens > self.max_tpm:
            raise ValueError(
                f"Requested tokens ({total_tokens}) exceed max_tpm ({self.max_tpm})"
            )

        async with self._lock:
            # Refill tokens based on elapsed time
            self._rpm_tokens, self._rpm_last_refill = self._refill_tokens(
                self._rpm_tokens,
                float(self.max_rpm),
                self._rpm_last_refill,
            )
            self._tpm_tokens, self._tpm_last_refill = self._refill_tokens(
                self._tpm_tokens,
                float(self.max_tpm),
                self._tpm_last_refill,
            )

            # Check if we have capacity
            rpm_available = self._rpm_tokens >= 1.0
            tpm_available = self._tpm_tokens >= total_tokens

            if rpm_available and tpm_available:
                # Deduct tokens
                self._rpm_tokens -= 1.0
                self._tpm_tokens -= total_tokens

                logger.debug(
                    f"Acquired tokens: rpm_remaining={self._rpm_tokens:.2f}, "
                    f"tpm_remaining={self._tpm_tokens:.2f}"
                )
                return

        # Calculate wait time and retry
        wait_time = self._calculate_wait_time(tokens, estimated_response_tokens)
        logger.debug(f"Rate limit hit, waiting {wait_time:.2f}s before retry")
        await asyncio.sleep(wait_time)

        # Recursive retry after waiting
        await self.acquire(tokens, estimated_response_tokens)

    def _calculate_wait_time(
        self,
        input_tokens: int,
        estimated_response_tokens: int,
    ) -> float:
        """Calculate estimated wait time before retry.

        Uses a simplified heuristic: wait until the next token becomes available
        in the most constrained bucket.

        Args:
            input_tokens: Number of input tokens
            estimated_response_tokens: Estimated response tokens

        Returns:
            Wait time in seconds
        """
        total_tokens = input_tokens + estimated_response_tokens

        # Time to refill 1 RPM token
        rpm_refill_rate = self.max_rpm / 60.0
        rpm_wait = (1.0 - self._rpm_tokens) / rpm_refill_rate if self._rpm_tokens < 1.0 else 0.0

        # Time to refill requested TPM tokens
        tpm_refill_rate = self.max_tpm / 60.0
        tpm_wait = (
            (total_tokens - self._tpm_tokens) / tpm_refill_rate
            if self._tpm_tokens < total_tokens
            else 0.0
        )

        # Return maximum of the two waits (most constrained)
        return max(rpm_wait, tpm_wait, 0.1)  # Minimum 0.1s to avoid busy loops

    def get_stats(self) -> dict:
        """Get current limiter statistics.

        Returns:
            Dictionary with current state:
                - rpm_tokens: Current RPM tokens available
                - tpm_tokens: Current TPM tokens available
                - max_rpm: Maximum RPM limit
                - max_tpm: Maximum TPM limit
                - rpm_utilization: Percentage of RPM capacity used (0-100)
                - tpm_utilization: Percentage of TPM capacity used (0-100)
        """
        rpm_tokens, _ = self._refill_tokens(
            self._rpm_tokens,
            float(self.max_rpm),
            self._rpm_last_refill,
        )
        tpm_tokens, _ = self._refill_tokens(
            self._tpm_tokens,
            float(self.max_tpm),
            self._tpm_last_refill,
        )

        return {
            "rpm_tokens": rpm_tokens,
            "tpm_tokens": tpm_tokens,
            "max_rpm": self.max_rpm,
            "max_tpm": self.max_tpm,
            "rpm_utilization": ((self.max_rpm - rpm_tokens) / self.max_rpm) * 100,
            "tpm_utilization": ((self.max_tpm - tpm_tokens) / self.max_tpm) * 100,
        }
