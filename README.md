# Calibrated Response

A Python framework for building calibrated distribution predictions by combining multiple LLM-generated predictions using maximum entropy models.

## Overview

Given a forecasting question, this system:
1. Uses an LLM to identify relevant variables
2. Generates distributional queries about those variables
3. Collects predictions from the LLM
4. Combines them using maximum entropy methods into a coherent distribution
5. Evaluates calibration against resolved Metaculus questions

## Installation

Requires Python >= 3.10. Using [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12
uv pip install -e ".[dev,eval]"
```

`uv run <cmd>` then runs inside the venv without activating it.

On Apple Silicon, JAX uses the CPU backend — this is the supported setup.
Don't install `jax-metal`; the Metal backend doesn't cover the ops the
solvers need.

## Configuration

Copy `.env.example` to `.env` and add your API keys:

```bash
cp .env.example .env
# Edit .env with your GEMINI_API_KEY (or OPENROUTER_API_KEY)
```

## Usage

```python
from calibrated_response import Pipeline
from calibrated_response.llm import GeminiClient

# Initialize
client = GeminiClient()
pipeline = Pipeline(llm_client=client)

# Make a prediction
question = "How many people will take the train to work in San Francisco tomorrow?"
distribution = pipeline.predict(question)

print(distribution.summary())
```

## Project Structure

```
calibrated_response/
├── models/          # Data models (Question, Variable, Query, Distribution)
├── generation/      # LLM-based variable and query generation
├── maxent/          # Maximum entropy model for combining predictions
├── llm/             # LLM client implementations
├── evaluation/      # Evaluation pipeline and metrics
└── utils/           # Configuration and utilities
```

## Development

```bash
# Run tests (see TESTING_NOTES.md for known pre-existing failures)
uv run pytest

# Run evaluation
uv run python -m calibrated_response.evaluation.runner
```

## License

MIT
