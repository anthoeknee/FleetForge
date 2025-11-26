# FleetForge: High-Throughput Synthetic Data Generator for LLM Fine-Tuning

FleetForge is a production-grade synthetic data generation system that leverages a three-stage **producer-consumer architecture** to generate high-quality training data for Large Language Models (LLMs). It combines cost-effective inference providers (Groq, Cerebras) with premium models (OpenAI) in a flexible pipeline that prioritizes throughput, quality, and observability.

## Features

- **Three-Role Producer-Consumer Architecture**
  - **Brain**: Generates diverse scenarios from taxonomy with persona-based prompts
  - **Actor**: Generates LLM responses with configurable concurrency
  - **Judge**: Evaluates response quality with structured outputs (JSON mode)

- **Cost Tracking & Telemetry**
  - Real-time token usage tracking from API responses
  - Estimated cost calculation per request (supports Groq, Cerebras, OpenAI)
  - Session summary with per-provider breakdown
  - Average latency monitoring

- **State Recovery & Deduplication**
  - Automatic resume on interrupted runs (no data re-generation)
  - SHA256-based prompt deduplication
  - Progress bar reflects cumulative dataset growth
  - Seamless dataset extension to larger targets

- **Flexible Configuration**
  - YAML-based taxonomy with 11+ technical domains
  - 5 Personas for diverse generation perspectives
  - 4 Difficulty levels (beginner to expert)
  - Multiple LLM providers with independent rate limiting

- **Quality Assurance**
  - Structured output validation with Pydantic
  - Configurable quality thresholds (default: 4.0 / 5.0)
  - Error tracking and monitoring
  - Type hints throughout (mypy compatible)

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/your-org/FleetForge.git
cd FleetForge

# Install with UV (recommended)
uv sync

# Or with pip
pip install -r requirements.txt
```

### Environment Setup

Set up the required API keys:

```bash
export OPENAI_API_KEY="sk-..."
export GROQ_API_KEY="gsk-..."
export CEREBRAS_API_KEY="csk-..."
```

For persistent setup, create a `.env` file:

```env
OPENAI_API_KEY=sk-...
GROQ_API_KEY=gsk-...
CEREBRAS_API_KEY=csk-...
LOG_LEVEL=INFO
OUTPUT_FILE=data/dataset.jsonl
MAX_CONCURRENCY=10
```

### Generate Synthetic Data

#### Fresh Start (100 samples)

```bash
python -m src.main generate --count 100 --output data/dataset.jsonl
```

#### Resume Interrupted Run (reaches 100 total)

```bash
# If interrupted after 30 samples, this generates 70 more
python -m src.main generate --count 100 --output data/dataset.jsonl
```

#### Extend Existing Dataset (1000 samples total)

```bash
python -m src.main generate --count 1000 --output data/dataset.jsonl
```

### Validate Generated Dataset

```bash
python -m src.main validate --file data/dataset.jsonl
```

Output:
```
✓ Dataset validation results:
  Valid samples: 950/950
  Average quality: 4.25/5.0
```

## Architecture

### Pipeline Flow

```
Brain Worker (Groq)
    ↓
    [scenario_queue] (async.Queue)
    ↓
Actor Workers (Cerebras) ← Multiple concurrent workers
    ↓
    [judge_queue] (async.Queue)
    ↓
Judge Worker (OpenAI)
    ↓
    output.jsonl (JSONL samples with metadata)
```

### Module Structure

```
src/
├── main.py              # CLI entry point, session summary
├── pipeline.py          # Brain-Actor-Judge orchestration
├── brain.py             # Scenario generator with taxonomy
├── providers.py         # LLM provider implementations
├── models.py            # Pydantic models (Task, Sample, etc.)
├── telemetry.py         # Cost tracking and metrics
├── limiter.py           # Token-based rate limiting
├── config.py            # Settings from environment
├── utils.py             # Retry decorator, helpers
└── __init__.py          # Package exports
```

## Configuration Files

### `taxonomy.yaml` - Scenario Generation Configuration

The `taxonomy.yaml` file defines all the content that the Brain uses to generate diverse scenarios:

```yaml
personas:
  - role: "Technical Expert"
    system_context: "You are a technical expert specializing in..."
  - role: "Problem Solver"
    system_context: "You are a pragmatic problem solver..."

domains:
  - name: "Python"
    description: "Python programming language..."
    keywords: ["asyncio", "threading", ...]
    subtopics:
      - "Concurrency & Async Programming"
      - "Memory Management & GC"
      ...
  - name: "Rust"
    description: "Rust systems programming..."
    ...

difficulties:
  - level: "beginner"
    description: "Foundational concepts..."
    characteristics: ["Introduces core concepts", ...]
  - level: "intermediate"
    ...
```

**Customization**: Add new domains, personas, or difficulty levels by editing `taxonomy.yaml`. No code changes needed!

### `pyproject.toml` - Tool Configuration

#### Ruff Linting Rules

```toml
[tool.ruff]
line-length = 88
target-version = "py312"

[tool.ruff.lint]
select = ["E", "W", "F", "I", "C", "B"]
ignore = ["E501"]
```

#### Mypy Type Checking

```toml
[tool.mypy]
python_version = "3.12"
check_untyped_defs = true
no_implicit_optional = true
strict_equality = true
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key | Required |
| `GROQ_API_KEY` | Groq API key | Required |
| `CEREBRAS_API_KEY` | Cerebras API key | Required |
| `LOG_LEVEL` | Logging level | `INFO` |
| `OUTPUT_FILE` | Path to output JSONL | `data/dataset.jsonl` |
| `MAX_CONCURRENCY` | Max concurrent workers | `10` |

## Cost Estimation

Pricing per 1M tokens (2024 rates):

| Provider | Model | Input | Output |
|----------|-------|-------|--------|
| Groq | llama-3.3-70b | $0.59 | $0.79 |
| Cerebras | coder-70b | $0.50 | $0.50 |
| OpenAI | gpt-4o | $5.00 | $15.00 |
| OpenAI | gpt-4o-mini | $0.15 | $0.60 |

**Example**: Generating 1000 samples:
- Brain (Groq): ~2M tokens @ $0.69/M = ~$1.38
- Actor (Cerebras): ~5M tokens @ $0.50/M = ~$2.50
- Judge (OpenAI): ~1M tokens @ $2.70/M = ~$2.70
- **Total: ~$6.58** for 1000 samples

## Output Format

Generated samples are saved as JSONL (one JSON object per line):

```json
{
  "id": "task_000001",
  "system_prompt": "Topic: Python, Difficulty: advanced",
  "user_prompt": "How do asyncio event loops handle concurrency...",
  "assistant_response": "Asyncio uses a single-threaded event loop...",
  "quality_score": 0.88,
  "provider": "cerebras",
  "metadata": {
    "topic": "Python",
    "evaluation_reasoning": "Clear explanation with good depth"
  },
  "timestamp": "2025-01-01T12:34:56"
}
```

## Advanced Usage

### Custom Providers

Extend `src/providers.py` to add new LLM providers:

```python
from src.providers import LLMProvider

class AnthropicProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "claude-3-opus"):
        self.model = model
        self.client = Anthropic(api_key=api_key)
        
    async def generate(self, messages, max_tokens=None, temperature=0.7, response_format=None):
        # Implementation here
        pass
```

### Custom Difficulty Weights

Edit `src/pipeline.py` brain_worker to control difficulty distribution:

```python
# Currently uniform distribution
difficulty_name = random.choice([d.level for d in self.taxonomy.difficulties])

# Weighted distribution example
weights = {"beginner": 0.3, "intermediate": 0.4, "advanced": 0.2, "expert": 0.1}
difficulty_name = random.choices(
    [d.level for d in self.taxonomy.difficulties],
    weights=[weights[d.level] for d in self.taxonomy.difficulties],
    k=1
)[0]
```

## Monitoring & Debugging

### Enable Debug Logging

```bash
LOG_LEVEL=DEBUG python -m src.main generate --count 100
```

### Session Summary Example

```
================================================================================
SESSION SUMMARY - TELEMETRY & COSTS
================================================================================

Total Tokens Used:
  Input:           150,750 tokens
  Output:          75,875 tokens
  Total:           226,625 tokens

Cost Estimate:
  Total Cost:      $5.234

Performance:
  Total Requests:  100
  Failed Requests: 2
  Avg Latency:     0.845s
  Session Time:    512.34s

Per-Provider Breakdown:
  Provider                       Tokens          Cost            Latency (avg)
  ---------------------------------------------------------------------------
  groq:llama-3.3-70b-versatile   100,000         $0.738          0.450s
  cerebras:coder-70b             75,000          $0.375          0.320s
  openai:gpt-4o-mini             51,625          $4.121          1.200s

================================================================================
```

### Check Dataset Quality

```bash
# View sample
head -1 data/dataset.jsonl | python -m json.tool

# Count samples
wc -l data/dataset.jsonl

# Check quality score distribution
python -c "
import json
scores = []
with open('data/dataset.jsonl') as f:
    for line in f:
        scores.append(json.loads(line)['quality_score'])
print(f'Min: {min(scores):.2f}, Max: {max(scores):.2f}, Avg: {sum(scores)/len(scores):.2f}')
"
```

## Development

### Code Quality

```bash
# Format with ruff
ruff check . --fix

# Type checking with mypy
mypy .

# All checks
make check  # if Makefile available
```

### Running Tests

```bash
# Unit tests (if available)
pytest tests/

# Type checking
mypy src/

# Linting
ruff check src/
```

### Adding New Domains to Taxonomy

1. Edit `taxonomy.yaml` and add a new domain under `domains:`
2. Include: `name`, `description`, `keywords`, `subtopics`
3. Run the generator - new domain automatically available

Example:

```yaml
domains:
  - name: "WebAssembly"
    description: "WebAssembly (WASM) for high-performance web applications"
    keywords: ["wasm", "performance", "browser", "optimization"]
    subtopics:
      - "WASM Module Architecture"
      - "Memory Management in WASM"
      - "Performance Optimization"
```

## Troubleshooting

### "No existing output file" on first run

**Expected behavior!** Fresh start with `existing_samples=0`.

### High duplicate rate

Increase the retry factor in `src/pipeline.py`:
```python
max_retries = num_scenarios * 5  # Change to * 10 for more retries
```

### API Rate Limits

Adjust rate limiting in `src/limiter.py`:
```python
self.limiter = DualRateLimiter(max_rpm=30, max_tpm=12000)  # Increase limits
```

### Out of Memory

Reduce queue sizes in `src/main.py`:
```python
pipeline = Pipeline(..., scenario_queue_size=50, judge_queue_size=50)
```

## Performance Metrics

Typical performance on modern hardware:

- **Brain**: 500-1000 scenarios/min (limited by API)
- **Actor**: 10-50 responses/sec (depends on concurrency & model)
- **Judge**: 5-20 evaluations/sec (depends on provider)

For 1000 samples:
- Expected duration: 15-30 minutes
- Expected cost: $5-10 (depends on provider selection)
- Expected quality: 85-95% passing quality threshold

## License

MIT License - See LICENSE file for details

## Contributing

Contributions welcome! Please:
1. Follow the coding standards in AGENTS.md
2. Add type hints to all code
3. Write docstrings for public functions
4. Run `ruff check . --fix` before submitting
5. Ensure `mypy .` passes

## Support

For issues, questions, or contributions, please open an issue or submit a pull request on GitHub.

---

**FleetForge** - Generate high-quality synthetic training data at scale.
