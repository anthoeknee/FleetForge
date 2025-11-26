"""Brain module for scenario generation and taxonomy-driven prompt creation."""

import random
from enum import Enum
from pathlib import Path
from typing import Optional

import yaml
from loguru import logger
from pydantic import BaseModel, Field


class DifficultyLevel(str, Enum):
    """Difficulty levels for generated scenarios.

    Attributes:
        BEGINNER: Foundational concepts and basic usage
        INTERMEDIATE: Intermediate patterns and best practices
        ADVANCED: Complex scenarios and edge cases
        EXPERT: Deep technical knowledge and optimization
    """
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"


class Topic(BaseModel):
    """Represents a technical topic for scenario generation.

    Attributes:
        name: Topic identifier (e.g., "Python Concurrency")
        description: Brief description of the topic
        keywords: Key terms associated with the topic
        subtopics: Related subtopics for additional context
    """
    name: str = Field(..., description="Topic name")
    description: str = Field(..., description="Topic description")
    keywords: list[str] = Field(default_factory=list, description="Related keywords")
    subtopics: list[str] = Field(default_factory=list, description="Related subtopics")


class Persona(BaseModel):
    """Represents a persona for scenario generation.

    Attributes:
        role: The persona role/title
        system_context: System prompt context for this persona
    """
    role: str = Field(..., description="Persona role")
    system_context: str = Field(..., description="System context for the persona")


class Difficulty(BaseModel):
    """Represents a difficulty level with characteristics.

    Attributes:
        level: The difficulty level name (e.g., "beginner")
        description: Description of this difficulty level
        characteristics: List of characteristics for this level
    """
    level: str = Field(..., description="Difficulty level name")
    description: str = Field(..., description="Difficulty description")
    characteristics: list[str] = Field(default_factory=list, description="Characteristics")


class TaxonomyGenerator:
    """Generates diverse scenarios using a taxonomy of topics and difficulty levels.

    This class loads configuration from taxonomy.yaml and manages personas, domains,
    and difficulty levels. It constructs meta-prompts for the Brain model by randomly
    sampling combinations from externalized configuration, ensuring high diversity
    in generated scenarios.

    Attributes:
        topics: List of Topic objects loaded from YAML
        personas: List of Persona objects loaded from YAML
        difficulties: List of Difficulty objects loaded from YAML
        config_path: Path to the taxonomy.yaml configuration file
    """

    def __init__(self, config_path: Optional[Path] = None) -> None:
        """Initialize the TaxonomyGenerator by loading YAML configuration.

        Args:
            config_path: Optional path to taxonomy.yaml (defaults to project root)

        Raises:
            FileNotFoundError: If taxonomy.yaml is not found
            yaml.YAMLError: If taxonomy.yaml is malformed
        """
        if config_path is None:
            config_path = Path(__file__).parent.parent / "taxonomy.yaml"

        self.config_path = config_path

        if not self.config_path.exists():
            raise FileNotFoundError(f"taxonomy.yaml not found at {self.config_path}")

        with open(self.config_path, "r") as f:
            config = yaml.safe_load(f)

        self.personas: list[Persona] = self._load_personas(config.get("personas", []))
        self.topics: list[Topic] = self._load_topics(config.get("domains", []))
        self.difficulties: list[Difficulty] = self._load_difficulties(config.get("difficulties", []))

        logger.info(
            f"Initialized TaxonomyGenerator: {len(self.topics)} domains, "
            f"{len(self.personas)} personas, {len(self.difficulties)} difficulties "
            f"(loaded from {self.config_path})"
        )

    @staticmethod
    def _load_personas(personas_data: list[dict]) -> list[Persona]:
        """Load personas from YAML data.

        Args:
            personas_data: List of persona dictionaries from YAML

        Returns:
            List of Persona objects
        """
        return [Persona(**p) for p in personas_data]

    @staticmethod
    def _load_topics(domains_data: list[dict]) -> list[Topic]:
        """Load topics from YAML domains data.

        Args:
            domains_data: List of domain dictionaries from YAML

        Returns:
            List of Topic objects
        """
        return [Topic(**d) for d in domains_data]

    @staticmethod
    def _load_difficulties(difficulties_data: list[dict]) -> list[Difficulty]:
        """Load difficulties from YAML data.

        Args:
            difficulties_data: List of difficulty dictionaries from YAML

        Returns:
            List of Difficulty objects
        """
        return [Difficulty(**d) for d in difficulties_data]

    def generate_seed_prompt(
        self,
        topic: Optional[str] = None,
        difficulty: Optional[str] = None,
        include_subtopic: bool = True,
    ) -> str:
        """Generate a meta-prompt for the Brain model to create scenarios.

        Constructs a detailed meta-prompt that guides the Brain model in generating
        diverse, high-quality scenarios. Randomly samples combinations from YAML
        configuration for topic, difficulty, subtopic, and persona when not specified.

        Args:
            topic: Specific domain name (if None, selects randomly)
            difficulty: Difficulty level name (if None, selects randomly)
            include_subtopic: Whether to include subtopic constraints

        Returns:
            Meta-prompt string for the Brain model
        """
        # Select topic/domain
        if topic is None:
            selected_topic = random.choice(self.topics)
        else:
            matching = [t for t in self.topics if t.name.lower() == topic.lower()]
            if not matching:
                logger.warning(f"Topic '{topic}' not found, selecting random topic")
                selected_topic = random.choice(self.topics)
            else:
                selected_topic = matching[0]

        # Select difficulty
        if difficulty is None:
            selected_difficulty = random.choice(self.difficulties)
        else:
            matching = [d for d in self.difficulties if d.level.lower() == difficulty.lower()]
            if not matching:
                logger.warning(f"Difficulty '{difficulty}' not found, selecting random difficulty")
                selected_difficulty = random.choice(self.difficulties)
            else:
                selected_difficulty = matching[0]

        # Select persona
        selected_persona = random.choice(self.personas)

        # Select subtopic if requested
        subtopic_constraint = ""
        if include_subtopic and selected_topic.subtopics:
            subtopic = random.choice(selected_topic.subtopics)
            subtopic_constraint = f"\n- Subtopic focus: {subtopic}"

        keywords_str = ", ".join(selected_topic.keywords[:4])

        prompt = f"""You are the Brain component of a synthetic data generation system for LLM fine-tuning.
Your task is to generate a diverse, high-quality user scenario (question/problem) in the following domain.

**Domain Information:**
- Topic: {selected_topic.name}
- Description: {selected_topic.description}
- Key Concepts: {keywords_str}
- Difficulty: {selected_difficulty.level.upper()}
- Focus: {selected_difficulty.description}{subtopic_constraint}

**Persona Context:**
- Role: {selected_persona.role}
- Context: {selected_persona.system_context}

**Requirements for the scenario:**
1. Create a realistic, self-contained problem that requires technical knowledge
2. Include specific context (e.g., constraints, error messages, or system limitations)
3. Avoid generic examples; use concrete details and realistic code snippets where relevant
4. The scenario should be answerable but non-trivial
5. Ensure the problem statement is clear and unambiguous

**Output format:**
Return ONLY the user scenario/question as a single paragraph or multi-part question.
Do NOT include explanations, solutions, or meta-commentary.
The scenario should directly reflect the difficulty level and topic specified above."""

        logger.debug(
            f"Generated seed prompt: topic={selected_topic.name}, "
            f"difficulty={selected_difficulty.level}, persona={selected_persona.role}, "
            f"include_subtopic={include_subtopic}"
        )

        return prompt

    def get_topic_list(self) -> list[str]:
        """Get a list of all available topic names.

        Returns:
            List of topic names
        """
        return [topic.name for topic in self.topics]

    def get_topic_by_name(self, name: str) -> Optional[Topic]:
        """Retrieve a specific topic by name.

        Args:
            name: Topic name to search for (case-insensitive)

        Returns:
            Topic object if found, None otherwise
        """
        matching = [t for t in self.topics if t.name.lower() == name.lower()]
        return matching[0] if matching else None
