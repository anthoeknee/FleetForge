"""Core pipeline orchestrating Brain (scenario) -> Actor (response) -> Judge (quality) flow."""

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Optional

from loguru import logger
from tqdm.asyncio import tqdm

from src.brain import TaxonomyGenerator
from src.config import settings
from src.models import DatasetSample, EvaluationResult, GenerationTask, Role
from src.providers import LLMProvider


class Pipeline:
    """Core async pipeline orchestrating the Brain-Actor-Judge workflow.

    Implements a three-stage producer-consumer pattern using asyncio.Queue:
    1. Brain: Generates diverse scenarios from taxonomy
    2. Actor: Generates LLM responses to scenarios
    3. Judge: Evaluates response quality and writes valid samples

    Uses queue-based decoupling for flexible parallelism and backpressure handling.
    Supports state recovery from interrupted runs and deduplication.

    Attributes:
        scenario_queue: Queue for Brain->Actor communication
        judge_queue: Queue for Actor->Judge communication
        valid_samples_count: Counter for successfully validated samples
        output_file: Path to JSONL output file
        prompt_hashes: Set of hashes for deduplication of user prompts
        existing_samples_count: Number of samples from previous runs
    """

    def __init__(
        self,
        brain_provider: LLMProvider,
        actor_provider: LLMProvider,
        judge_provider: LLMProvider,
        output_file: Optional[str] = None,
        scenario_queue_size: int = 100,
        judge_queue_size: int = 100,
        quality_threshold: float = 4.0,
    ) -> None:
        """Initialize the Pipeline with LLM providers and configuration.

        Args:
            brain_provider: Provider for scenario generation
            actor_provider: Provider for response generation
            judge_provider: Provider for quality evaluation
            output_file: Path to JSONL output file (default from config)
            scenario_queue_size: Max size for scenario queue (default: 100)
            judge_queue_size: Max size for judge queue (default: 100)
            quality_threshold: Minimum quality score to save (default: 4.0)
        """
        self.brain_provider = brain_provider
        self.actor_provider = actor_provider
        self.judge_provider = judge_provider

        self.scenario_queue: asyncio.Queue = asyncio.Queue(maxsize=scenario_queue_size)
        self.judge_queue: asyncio.Queue = asyncio.Queue(maxsize=judge_queue_size)

        self.output_file = Path(output_file or settings.output_file)
        self.quality_threshold = quality_threshold

        self.valid_samples_count = 0
        self.taxonomy = TaxonomyGenerator()

        # Deduplication and state recovery
        self.prompt_hashes: set[str] = set()
        self.existing_samples_count = 0
        self._load_existing_state()

        logger.info(
            f"Initialized Pipeline: output_file={self.output_file}, "
            f"quality_threshold={quality_threshold}, "
            f"existing_samples={self.existing_samples_count}, "
            f"unique_prompts_cached={len(self.prompt_hashes)}"
        )

    def _load_existing_state(self) -> None:
        """Load existing samples from output file for state recovery and deduplication.

        Reads the output JSONL file (if it exists) and:
        - Counts valid samples already generated
        - Extracts hashes of user prompts for deduplication

        Enables resuming interrupted runs without data loss.
        """
        if not self.output_file.exists():
            logger.info(f"No existing output file: {self.output_file} (fresh start)")
            return

        try:
            with open(self.output_file, "r") as f:
                for line_num, line in enumerate(f, 1):
                    try:
                        sample = json.loads(line)
                        self.existing_samples_count += 1

                        # Extract and hash the user prompt for deduplication
                        user_prompt = sample.get("user_prompt", "")
                        if user_prompt:
                            prompt_hash = self._hash_prompt(user_prompt)
                            self.prompt_hashes.add(prompt_hash)

                    except json.JSONDecodeError:
                        logger.warning(f"Line {line_num}: invalid JSON, skipping")
                        continue

            logger.info(
                f"Loaded state from {self.output_file}: "
                f"{self.existing_samples_count} samples, "
                f"{len(self.prompt_hashes)} unique prompts cached"
            )

        except Exception as e:
            logger.error(f"Error loading existing state: {e}")
            # Don't fail initialization, just log and continue

    @staticmethod
    def _hash_prompt(prompt: str) -> str:
        """Generate a hash for a prompt string for deduplication.

        Uses SHA256 to create a content-based hash. This allows detection
        of exact duplicates even if the prompt was regenerated.

        Args:
            prompt: The prompt string to hash

        Returns:
            Hexadecimal hash string
        """
        return hashlib.sha256(prompt.encode()).hexdigest()

    def _is_duplicate_prompt(self, prompt: str) -> bool:
        """Check if a prompt has already been seen.

        Args:
            prompt: The prompt to check

        Returns:
            True if prompt is a duplicate, False if new
        """
        prompt_hash = self._hash_prompt(prompt)
        return prompt_hash in self.prompt_hashes

    def _register_prompt(self, prompt: str) -> None:
        """Register a new prompt in the deduplication set.

        Args:
            prompt: The prompt to register
        """
        prompt_hash = self._hash_prompt(prompt)
        self.prompt_hashes.add(prompt_hash)

    async def brain_worker(self, num_scenarios: int) -> None:
        """Producer worker: generates diverse scenarios and queues them.

        Generates scenarios using the taxonomy with varied topics and difficulty levels.
        Implements deduplication to ensure no duplicate prompts are generated.
        Each unique scenario becomes a GenerationTask pushed to the scenario_queue.

        Args:
            num_scenarios: Target number of unique scenarios to generate
        """
        import random

        logger.info(f"Brain worker starting: generating {num_scenarios} unique scenarios")
        logger.info(f"Target: {num_scenarios} new samples (plus {self.existing_samples_count} existing)")

        queued_count = 0
        retry_count = 0
        max_retries = num_scenarios * 5  # Allow multiple retries per scenario

        for attempt in range(max_retries):
            if queued_count >= num_scenarios:
                logger.info(f"Successfully queued {queued_count} unique scenarios")
                break

            try:
                # Get random topic and difficulty from taxonomy
                topic_name = random.choice(self.taxonomy.get_topic_list())
                difficulty_name = random.choice(
                    [d.level for d in self.taxonomy.difficulties]
                )

                # Generate seed prompt
                seed_prompt = self.taxonomy.generate_seed_prompt(
                    topic=topic_name,
                    difficulty=difficulty_name,
                    include_subtopic=True,
                )

                # Check for duplicate prompt
                if self._is_duplicate_prompt(seed_prompt):
                    retry_count += 1
                    logger.debug(
                        f"Duplicate prompt detected (retry {retry_count}), "
                        f"regenerating... ({queued_count}/{num_scenarios} unique)"
                    )
                    continue

                # Register the new prompt
                self._register_prompt(seed_prompt)

                # Create generation task with global counter
                task_id = f"task_{self.existing_samples_count + queued_count:06d}"
                task = GenerationTask(
                    id=task_id,
                    role=Role.BRAIN,
                    scenario_prompt=seed_prompt,
                    system_context=f"Topic: {topic_name}, Difficulty: {difficulty_name}",
                    status="pending",
                )

                # Queue the task
                await self.scenario_queue.put(task)
                queued_count += 1
                logger.debug(
                    f"Brain queued unique scenario {task.id}: {topic_name} ({difficulty_name}) "
                    f"({queued_count}/{num_scenarios})"
                )

            except Exception as e:
                logger.error(f"Brain worker error at attempt {attempt}: {e}")
                continue

        # Log summary
        if queued_count < num_scenarios:
            logger.warning(
                f"Only generated {queued_count}/{num_scenarios} unique scenarios "
                f"after {attempt + 1} attempts (retries due to duplicates: {retry_count})"
            )
        else:
            logger.info(
                f"Generated {queued_count} unique scenarios "
                f"(retries due to duplicates: {retry_count})"
            )

        # Signal completion
        for _ in range(settings.max_concurrency):
            await self.scenario_queue.put(None)
        logger.info("Brain worker completed")

    async def actor_worker(self, worker_id: int) -> None:
        """Consumer-Producer worker: generates responses to scenarios.

        Pulls scenarios from scenario_queue, uses actor_provider to generate
        responses, and queues the enriched tasks for the Judge.

        Args:
            worker_id: Unique identifier for this actor worker
        """
        logger.info(f"Actor worker {worker_id} started")

        while True:
            try:
                task = await asyncio.wait_for(
                    self.scenario_queue.get(),
                    timeout=30.0,
                )

                if task is None:
                    logger.debug(f"Actor worker {worker_id} received sentinel, exiting")
                    break

                # Generate response using actor provider
                messages = [
                    {
                        "role": "system",
                        "content": task.system_context,
                    },
                    {
                        "role": "user",
                        "content": task.scenario_prompt,
                    },
                ]

                response = await self.actor_provider.generate(
                    messages=messages,
                    max_tokens=2048,
                    temperature=0.7,
                )

                # Enrich task with response
                task.assistant_response = response
                task.role = Role.ACTOR
                task.status = "responded"

                # Queue for judge
                await self.judge_queue.put(task)
                logger.debug(f"Actor {worker_id} generated response for {task.id}")

            except asyncio.TimeoutError:
                logger.warning(f"Actor worker {worker_id} timeout waiting for scenario")
                continue
            except Exception as e:
                logger.error(f"Actor worker {worker_id} error: {e}")
                continue

        # Signal completion to judge
        await self.judge_queue.put(None)
        logger.info(f"Actor worker {worker_id} completed")

    async def judge_worker(self) -> None:
        """Consumer worker: evaluates response quality and writes valid samples.

        Pulls enriched tasks from judge_queue, uses judge_provider with structured outputs
        to evaluate quality, and writes samples passing quality threshold to the output file.
        Initializes progress bar with existing sample count for state recovery.
        """
        logger.info("Judge worker started")

        # Ensure output directory exists
        self.output_file.parent.mkdir(parents=True, exist_ok=True)

        sentinel_count = 0
        # Initialize progress bar with existing samples count
        pbar = tqdm(
            desc="Valid Samples",
            unit="samples",
            initial=self.existing_samples_count,
        )

        try:
            with open(self.output_file, "a") as f:
                while True:
                    try:
                        task = await asyncio.wait_for(
                            self.judge_queue.get(),
                            timeout=30.0,
                        )

                        if task is None:
                            sentinel_count += 1
                            if sentinel_count >= settings.max_concurrency:
                                logger.debug("Judge received all sentinels, exiting")
                                break
                            continue

                        # Generate structured quality evaluation using JSON mode
                        eval_prompt = f"""Evaluate the quality of this QA pair on a scale of 1-5.

Question: {task.scenario_prompt[:300]}

Answer: {task.assistant_response[:300]}

Consider: clarity, accuracy, relevance, depth, and usefulness.

Respond with JSON containing:
- reasoning: Brief explanation of the assessment
- score: Integer score from 1 to 5
- pass_quality: Boolean (true if score >= 4)"""

                        messages = [
                            {
                                "role": "system",
                                "content": "You are an expert evaluator. Assess QA pair quality and respond with structured JSON.",
                            },
                            {
                                "role": "user",
                                "content": eval_prompt,
                            },
                        ]

                        eval_response = await self.judge_provider.generate(
                            messages=messages,
                            max_tokens=200,
                            temperature=0.0,
                            response_format={"type": "json_object"},
                        )

                        # Parse structured evaluation result
                        try:
                            eval_data = json.loads(eval_response)
                            evaluation = EvaluationResult(**eval_data)
                            score = float(evaluation.score)
                            reasoning = evaluation.reasoning
                        except (json.JSONDecodeError, ValueError) as e:
                            logger.warning(f"Failed to parse evaluation JSON for {task.id}: {e}")
                            score = 2.0
                            reasoning = "Failed to parse evaluation"

                        # Write if quality threshold met
                        if score >= self.quality_threshold:
                            sample = DatasetSample(
                                id=task.id,
                                system_prompt=task.system_context,
                                user_prompt=task.scenario_prompt,
                                assistant_response=task.assistant_response,
                                quality_score=score / 5.0,
                                provider=task.model_provider,
                                metadata={
                                    "topic": task.system_context.split(":")[1].strip()
                                    if ":" in task.system_context
                                    else "unknown",
                                    "evaluation_reasoning": reasoning,
                                },
                            )

                            f.write(sample.model_dump_json() + "\n")
                            self.valid_samples_count += 1
                            pbar.update(1)
                            logger.debug(
                                f"Judge saved {task.id} with score {score}/5 ({reasoning[:50]}...)"
                            )
                        else:
                            logger.debug(f"Judge rejected {task.id} with score {score}/5")

                    except asyncio.TimeoutError:
                        logger.warning("Judge timeout waiting for task")
                        continue
                    except Exception as e:
                        logger.error(f"Judge worker error: {e}")
                        continue

        finally:
            pbar.close()
            logger.info(
                f"Judge completed: {self.valid_samples_count} valid samples written to {self.output_file}"
            )

    async def run(
        self,
        num_scenarios: int = 100,
        num_actors: int = 3,
    ) -> int:
        """Execute the full pipeline orchestrating Brain, Actor, and Judge workers.

        Runs the three-stage pipeline concurrently with configurable parallelism.
        The Brain produces scenarios, Actors generate responses concurrently,
        and the Judge validates and persists the output.

        Supports state recovery: if output file exists, only generates the remaining
        samples needed to reach the target count.

        Args:
            num_scenarios: Total desired samples (including existing) (default: 100)
            num_actors: Number of concurrent actor workers (default: 3)

        Returns:
            Total number of valid samples (existing + newly generated)
        """
        # Calculate how many new scenarios we need to generate
        new_scenarios_needed = max(0, num_scenarios - self.existing_samples_count)
        self.existing_samples_count + self.valid_samples_count + new_scenarios_needed

        logger.info(
            f"Starting pipeline: target={num_scenarios} total, "
            f"existing={self.existing_samples_count}, "
            f"new_needed={new_scenarios_needed}, "
            f"actors={num_actors}"
        )

        try:
            # Only run pipeline if we need more samples
            if new_scenarios_needed > 0:
                # Create all worker tasks
                brain_task = asyncio.create_task(self.brain_worker(new_scenarios_needed))
                actor_tasks = [
                    asyncio.create_task(self.actor_worker(i))
                    for i in range(num_actors)
                ]
                judge_task = asyncio.create_task(self.judge_worker())

                # Wait for all to complete
                await asyncio.gather(brain_task, *actor_tasks, judge_task)
            else:
                logger.info(
                    f"Target already reached: existing={self.existing_samples_count}, "
                    f"target={num_scenarios}"
                )

            total_samples = self.existing_samples_count + self.valid_samples_count
            logger.info(
                f"Pipeline completed successfully: "
                f"{total_samples} total samples ({self.existing_samples_count} existing + "
                f"{self.valid_samples_count} newly generated)"
            )
            return total_samples

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise
