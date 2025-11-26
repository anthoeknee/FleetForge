"""Configuration management using pydantic-settings for environment variables."""

from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables.

    Manages API keys, model configurations, and runtime parameters for FleetForge.
    All settings are loaded from environment variables with optional defaults.

    Attributes:
        groq_api_key: API key for Groq provider
        cerebras_api_key: API key for Cerebras provider
        openai_api_key: API key for OpenAI provider
        default_model_groq: Default model ID for Groq
        default_model_cerebras: Default model ID for Cerebras
        default_model_openai: Default model ID for OpenAI
        max_concurrency: Maximum number of concurrent tasks
        batch_size: Number of tasks to process per batch
        output_file: Path to output dataset file
        log_level: Logging verbosity level
    """

    # API Keys
    groq_api_key: Optional[str] = None
    cerebras_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None

    # Model Configurations
    default_model_groq: str = "mixtral-8x7b-32768"
    default_model_cerebras: str = "coder-70b"
    default_model_openai: str = "gpt-3.5-turbo"

    # Runtime Parameters
    max_concurrency: int = 10
    batch_size: int = 32
    output_file: str = "output/dataset.jsonl"
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


# Global constants
DEFAULT_OUTPUT_FILE: str = "output/dataset.jsonl"
MAX_CONCURRENCY: int = 10
BATCH_SIZE: int = 32
DEFAULT_RETRY_COUNT: int = 3
REQUEST_TIMEOUT: int = 30  # seconds
QUEUE_MAX_SIZE: int = 1000

# Load settings
settings = Settings()
