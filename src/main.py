"""Main CLI entry point for FleetForge synthetic data generator."""

import asyncio
from pathlib import Path
from typing import Optional

import typer
from loguru import logger

from src.config import settings
from src.models import Provider
from src.pipeline import Pipeline
from src.providers import create_provider
from src.telemetry import CostTracker

app = typer.Typer(help="FleetForge: High-throughput synthetic data generator for LLM fine-tuning")


def setup_logging(log_file: Optional[str] = None) -> None:
    """Configure loguru logging to console and file.

    Args:
        log_file: Optional path to log file (default: logs/fleetforge.log)
    """
    # Remove default handler
    logger.remove()

    # Console handler with formatted output
    logger.add(
        lambda msg: print(msg, end=""),
        format="<level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>\n",
        level=settings.log_level,
    )

    # File handler
    if log_file is None:
        log_file = "logs/fleetforge.log"

    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger.add(
        log_path,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
    )

    logger.info(f"Logging configured: console={settings.log_level}, file={log_path}")


def print_session_summary() -> None:
    """Print a formatted session summary including costs and performance metrics.

    Displays:
    - Total tokens used (input/output)
    - Estimated total cost ($)
    - Per-provider breakdown
    - Average latency across all providers
    """
    tracker = CostTracker.get_instance()
    summary = tracker.get_summary()

    # Print summary header
    typer.echo("\n" + "=" * 80)
    typer.echo("SESSION SUMMARY - TELEMETRY & COSTS")
    typer.echo("=" * 80)

    # Overall metrics
    typer.echo("\nTotal Tokens Used:")
    typer.echo(f"  Input:           {summary['total_input_tokens']:,} tokens")
    typer.echo(f"  Output:          {summary['total_output_tokens']:,} tokens")
    typer.echo(f"  Total:           {summary['total_tokens']:,} tokens")

    typer.echo("\nCost Estimate:")
    typer.echo(f"  Total Cost:      ${summary['estimated_total_cost']:.6f}")

    typer.echo("\nPerformance:")
    typer.echo(f"  Total Requests:  {summary['total_requests']}")
    typer.echo(f"  Failed Requests: {summary['total_errors']}")
    typer.echo(f"  Avg Latency:     {summary['average_latency']:.3f}s")
    typer.echo(f"  Session Time:    {summary['session_duration_seconds']:.2f}s")

    # Per-provider breakdown
    metrics = tracker.get_metrics()
    if metrics:
        typer.echo("\nPer-Provider Breakdown:")
        typer.echo(f"  {'Provider':<30} {'Tokens':<15} {'Cost':<15} {'Latency (avg)':<15}")
        typer.echo(f"  {'-' * 75}")

        for provider, data in sorted(metrics.items()):
            tokens = data["total_tokens"]
            cost = data["estimated_cost"]
            latency = data["average_latency"]
            typer.echo(f"  {provider:<30} {tokens:<15,} ${cost:<14.6f} {latency:<14.3f}s")

    typer.echo("\n" + "=" * 80 + "\n")


async def run_pipeline(
    count: int,
    output: str,
) -> None:
    """Run the FleetForge pipeline with proper resource cleanup.

    Args:
        count: Number of samples to generate
        output: Output JSONL file path
    """
    # Initialize providers
    logger.info("Initializing LLM providers...")

    brain_provider = create_provider(
        Provider.GROQ,
        api_key=settings.groq_api_key or "",
    )
    actor_provider = create_provider(
        Provider.CEREBRAS,
        api_key=settings.cerebras_api_key or "",
    )
    judge_provider = create_provider(
        Provider.OPENAI,
        api_key=settings.openai_api_key or "",
    )

    try:
        # Initialize pipeline
        pipeline = Pipeline(
            brain_provider=brain_provider,
            actor_provider=actor_provider,
            judge_provider=judge_provider,
            output_file=output,
            quality_threshold=4.0,
        )

        logger.info(f"Pipeline initialized: generating {count} samples to {output}")

        # Run pipeline
        valid_samples = await pipeline.run(
            num_scenarios=count,
            num_actors=min(settings.max_concurrency, 5),
        )

        logger.info(
            f"✓ Pipeline completed successfully: {valid_samples} valid samples generated"
        )
        typer.echo(f"\n✓ Generated {valid_samples}/{count} valid samples to {output}")

        # Print telemetry summary
        print_session_summary()

    finally:
        # Cleanup: close async clients
        logger.debug("Cleaning up async resources...")
        await brain_provider.client.close()
        await actor_provider.client.close()
        await judge_provider.client.close()
        logger.info("Async resources cleaned up")


@app.command()
def generate(
    count: int = typer.Option(
        100,
        "--count",
        "-c",
        help="Number of samples to generate",
        min=1,
    ),
    output: str = typer.Option(
        settings.output_file,
        "--output",
        "-o",
        help="Output JSONL file path",
    ),
) -> None:
    """Generate synthetic training data for LLM fine-tuning.

    This command orchestrates the Brain->Actor->Judge pipeline to produce
    high-quality synthetic QA pairs with quality scoring.

    Example:
        python -m src.main generate --count 1000 --output data/dataset.jsonl
    """
    # Setup logging
    setup_logging()

    logger.info("=" * 80)
    logger.info("FleetForge Synthetic Data Generator")
    logger.info("=" * 80)
    logger.info(f"Configuration: count={count}, output={output}")

    # Validate API keys
    if not settings.groq_api_key:
        logger.warning("GROQ_API_KEY not set, Brain provider may fail")
    if not settings.cerebras_api_key:
        logger.warning("CEREBRAS_API_KEY not set, Actor provider may fail")
    if not settings.openai_api_key:
        logger.warning("OPENAI_API_KEY not set, Judge provider may fail")

    # Run async pipeline with signal handling
    try:
        asyncio.run(run_pipeline(count=count, output=output))
    except KeyboardInterrupt:
        logger.warning("Pipeline interrupted by user")
        typer.echo("\n✗ Generation cancelled by user")
        raise typer.Exit(code=130)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        typer.echo(f"\n✗ Generation failed: {e}")
        raise typer.Exit(code=1)


@app.command()
def validate(
    file: str = typer.Option(
        ...,
        "--file",
        "-f",
        help="JSONL file to validate",
    ),
) -> None:
    """Validate a generated dataset JSONL file.

    Checks for required fields and provides summary statistics.
    """
    setup_logging()

    logger.info(f"Validating dataset: {file}")

    try:
        file_path = Path(file)
        if not file_path.exists():
            logger.error(f"File not found: {file}")
            raise typer.Exit(code=1)

        valid_count = 0
        invalid_count = 0
        total_quality = 0.0

        with open(file_path) as f:
            for line_num, line in enumerate(f, 1):
                try:
                    import json
                    sample = json.loads(line)

                    # Check required fields
                    required = ["id", "system_prompt", "user_prompt", "assistant_response", "quality_score"]
                    if all(field in sample for field in required):
                        valid_count += 1
                        total_quality += sample["quality_score"]
                    else:
                        invalid_count += 1
                        logger.warning(f"Line {line_num}: missing required fields")

                except json.JSONDecodeError:
                    invalid_count += 1
                    logger.warning(f"Line {line_num}: invalid JSON")

        total = valid_count + invalid_count
        avg_quality = total_quality / valid_count if valid_count > 0 else 0.0

        logger.info(f"Validation complete: {valid_count}/{total} valid samples (avg quality: {avg_quality:.2f})")
        typer.echo("\n✓ Dataset validation results:")
        typer.echo(f"  Valid samples: {valid_count}/{total}")
        typer.echo(f"  Average quality: {avg_quality:.2f}/5.0")

    except Exception as e:
        logger.error(f"Validation failed: {e}")
        raise typer.Exit(code=1)


def main() -> None:
    """Entry point for the CLI application."""
    app()


if __name__ == "__main__":
    main()
