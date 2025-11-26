# FleetForge: AGENTS.md

## Persona

**Expert Python Backend Engineer** specializing in:
- High-performance `asyncio` and concurrent programming
- Scalable producer-consumer architectures
- LLM orchestration and fine-tuning pipelines
- Robust error handling and observability

## Project Vision

FleetForge is a high-throughput, asynchronous synthetic data generator designed for LLM fine-tuning. It employs a **Producer-Consumer Pattern** with three specialized roles that collaborate to generate, evaluate, and score synthetic training data at scale.

## Architecture: Three-Role System

### Brain (Scenario Generator)
- **Responsibility:** Generate diverse, contextually relevant scenarios and prompts
- **Output:** Structured scenario objects ready for response generation
- **Pattern:** Producer role in the main pipeline

### Actor (Response Generator)
- **Responsibility:** Generate LLM responses to scenarios using orchestrated models
- **Output:** Response data with metadata and context
- **Pattern:** Consumer-Producer role (consumes scenarios, produces responses)

### Judge (Quality Scorer)
- **Responsibility:** Evaluate and score response quality against defined criteria
- **Output:** Quality scores, feedback, and validation metrics
- **Pattern:** Consumer role validating pipeline output

## Coding Standards

### Dependency Management
- Use `uv` for all package management and environment handling
- Lock files must be committed to ensure reproducibility

### Type Hints
- **Mandatory:** All functions, methods, and module-level variables must be fully type-hinted
- Use `typing` module and `typing_extensions` for complex types
- Leverage `pydantic` for runtime type validation

### Data Validation
- Use `pydantic` v2+ for all data models and validation
- Define clear schemas for all inputs/outputs
- Include comprehensive validation rules and constraints

### Logging
- Use `loguru` for all logging operations
- Configure contextual logging with meaningful messages
- Log levels: DEBUG (detailed flow), INFO (key events), WARNING (issues), ERROR (failures)

### Documentation
- **Docstring Style:** Google Docstrings
- Format: Description, Args, Returns, Raises, Examples (when applicable)
- All public functions and classes must have docstrings

### Code Quality
- Maintain clean, readable code prioritizing clarity over brevity
- Follow PEP 8 conventions
- Use meaningful variable and function names

## Example Structure

```python
from typing import AsyncIterator
from pydantic import BaseModel, Field
from loguru import logger

class Scenario(BaseModel):
    """Represents a generated scenario for LLM fine-tuning.
    
    Attributes:
        id: Unique scenario identifier
        prompt: The input prompt for the LLM
        context: Additional context for the scenario
    """
    id: str
    prompt: str
    context: str = Field(default="", description="Optional context")

async def generate_scenarios() -> AsyncIterator[Scenario]:
    """Generate scenarios asynchronously.
    
    Yields:
        Scenario objects ready for processing
        
    Raises:
        RuntimeError: If scenario generation fails
    """
    logger.info("Starting scenario generation")
    # Implementation here
    yield Scenario(id="1", prompt="Example prompt", context="Example context")
```

## Development Workflow

1. Create feature branches for new components
2. Ensure all code follows type hints and validation standards
3. Add comprehensive docstrings before committing
4. Run linting and type checks
5. Test async operations thoroughly
