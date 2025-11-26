"""Telemetry and cost tracking system for LLM provider usage."""

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger


@dataclass
class ProviderMetrics:
    """Metrics for a specific provider.

    Attributes:
        input_tokens: Total input tokens used
        output_tokens: Total output tokens used
        estimated_cost: Estimated cost in USD
        request_count: Number of successful requests
        error_count: Number of failed requests
        latencies: List of request latencies in seconds
    """
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost: float = 0.0
    request_count: int = 0
    error_count: int = 0
    latencies: list[float] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        """Total tokens used by this provider."""
        return self.input_tokens + self.output_tokens

    @property
    def average_latency(self) -> float:
        """Average request latency in seconds."""
        if not self.latencies:
            return 0.0
        return sum(self.latencies) / len(self.latencies)


class CostTracker:
    """Singleton class for tracking API usage and costs across providers.

    Provides centralized tracking of token usage, estimated costs, and latencies
    for all LLM providers used in the pipeline.

    Pricing reference (as of 2024):
    - Per 1M tokens (input/output prices may differ)
    """

    _instance: Optional["CostTracker"] = None
    _initialized: bool = False

    # Pricing dictionary: {provider_model: {"input": price_per_1m, "output": price_per_1m}}
    PRICING = {
        # Groq models - very cost-effective
        "groq:llama-3.3-70b-versatile": {
            "input": 0.59,  # $0.59 per 1M input tokens
            "output": 0.79,  # $0.79 per 1M output tokens
        },
        "groq:llama-3.1-70b-versatile": {
            "input": 0.59,
            "output": 0.79,
        },
        "groq:llama-3.1-8b-instant": {
            "input": 0.05,
            "output": 0.10,
        },

        # Cerebras models - low-cost inference
        "cerebras:coder-70b": {
            "input": 0.50,  # $0.50 per 1M input tokens
            "output": 0.50,  # $0.50 per 1M output tokens
        },
        "cerebras:llama-3.3-70b": {
            "input": 0.50,
            "output": 0.50,
        },

        # OpenAI models - premium pricing
        "openai:gpt-4o": {
            "input": 5.00,  # $5 per 1M input tokens
            "output": 15.00,  # $15 per 1M output tokens
        },
        "openai:gpt-4o-mini": {
            "input": 0.15,  # $0.15 per 1M input tokens
            "output": 0.60,  # $0.60 per 1M output tokens
        },
        "openai:gpt-4-turbo": {
            "input": 10.00,
            "output": 30.00,
        },
        "openai:gpt-3.5-turbo": {
            "input": 0.50,
            "output": 1.50,
        },
    }

    def __new__(cls) -> "CostTracker":
        """Ensure only one instance of CostTracker exists (singleton pattern)."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        """Initialize the CostTracker (only once due to singleton)."""
        if self._initialized:
            return

        self._initialized = True
        self.metrics: dict[str, ProviderMetrics] = defaultdict(ProviderMetrics)
        self.session_start_time: float = time.time()

        logger.info("CostTracker initialized")

    @staticmethod
    def get_instance() -> "CostTracker":
        """Get the singleton CostTracker instance.

        Returns:
            CostTracker: The singleton instance
        """
        return CostTracker()

    def track(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency: float = 0.0,
    ) -> None:
        """Track token usage and latency for a model.

        Args:
            model: Model identifier (e.g., "gpt-4o" or full "provider:model")
            input_tokens: Number of input tokens used
            output_tokens: Number of output tokens generated
            latency: Request latency in seconds
        """
        # Normalize model key to include provider if not present
        if ":" not in model:
            # Infer provider from common naming patterns
            if "llama" in model.lower() or "mixtral" in model.lower():
                model = f"groq:{model}"
            elif "coder" in model.lower():
                model = f"cerebras:{model}"
            else:
                model = f"openai:{model}"

        metrics = self.metrics[model]
        metrics.input_tokens += input_tokens
        metrics.output_tokens += output_tokens
        metrics.request_count += 1

        if latency > 0:
            metrics.latencies.append(latency)

        # Calculate cost
        cost = self._calculate_cost(model, input_tokens, output_tokens)
        metrics.estimated_cost += cost

        logger.debug(
            f"Tracked {model}: {input_tokens} input, {output_tokens} output tokens "
            f"(${cost:.6f}, latency: {latency:.2f}s)"
        )

    def track_error(self, model: str) -> None:
        """Track a failed request for a model.

        Args:
            model: Model identifier
        """
        # Normalize model key
        if ":" not in model:
            if "llama" in model.lower() or "mixtral" in model.lower():
                model = f"groq:{model}"
            elif "coder" in model.lower():
                model = f"cerebras:{model}"
            else:
                model = f"openai:{model}"

        self.metrics[model].error_count += 1
        logger.debug(f"Tracked error for {model}")

    def _calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate estimated cost for token usage.

        Args:
            model: Model identifier (provider:model format)
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens

        Returns:
            Estimated cost in USD
        """
        if model not in self.PRICING:
            logger.warning(f"Model {model} not in pricing dictionary, cost set to $0")
            return 0.0

        pricing = self.PRICING[model]
        input_cost = (input_tokens / 1_000_000) * pricing["input"]
        output_cost = (output_tokens / 1_000_000) * pricing["output"]

        return input_cost + output_cost

    def get_metrics(self, model: Optional[str] = None) -> dict:
        """Get metrics for a specific model or all models.

        Args:
            model: Optional model identifier. If None, returns all metrics.

        Returns:
            Dictionary of metrics for the requested model(s)
        """
        if model is not None:
            if model in self.metrics:
                m = self.metrics[model]
                return {
                    "input_tokens": m.input_tokens,
                    "output_tokens": m.output_tokens,
                    "total_tokens": m.total_tokens,
                    "estimated_cost": m.estimated_cost,
                    "request_count": m.request_count,
                    "error_count": m.error_count,
                    "average_latency": m.average_latency,
                }
            return {}

        # Return all metrics
        result = {}
        for model_key, metrics in self.metrics.items():
            result[model_key] = {
                "input_tokens": metrics.input_tokens,
                "output_tokens": metrics.output_tokens,
                "total_tokens": metrics.total_tokens,
                "estimated_cost": metrics.estimated_cost,
                "request_count": metrics.request_count,
                "error_count": metrics.error_count,
                "average_latency": metrics.average_latency,
            }
        return result

    def get_summary(self) -> dict:
        """Get overall session summary.

        Returns:
            Dictionary with total metrics across all providers
        """
        total_input = sum(m.input_tokens for m in self.metrics.values())
        total_output = sum(m.output_tokens for m in self.metrics.values())
        total_cost = sum(m.estimated_cost for m in self.metrics.values())
        total_requests = sum(m.request_count for m in self.metrics.values())
        total_errors = sum(m.error_count for m in self.metrics.values())

        # Calculate overall average latency
        all_latencies = []
        for m in self.metrics.values():
            all_latencies.extend(m.latencies)
        avg_latency = sum(all_latencies) / len(all_latencies) if all_latencies else 0.0

        session_duration = time.time() - self.session_start_time

        return {
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_tokens": total_input + total_output,
            "total_requests": total_requests,
            "total_errors": total_errors,
            "estimated_total_cost": total_cost,
            "average_latency": avg_latency,
            "session_duration_seconds": session_duration,
            "models_used": len(self.metrics),
        }

    def reset(self) -> None:
        """Reset all metrics. Useful for testing."""
        self.metrics.clear()
        self.session_start_time = time.time()
        logger.info("CostTracker reset")
