# Contributing to Tarsis

Thank you for your interest in contributing to Tarsis! We welcome contributions from the community.

## How to Contribute

### Reporting Bugs

If you find a bug, please create an issue on GitHub with:

- A clear, descriptive title
- Steps to reproduce the issue
- Expected behavior vs actual behavior
- Your environment (OS, Python version, LLM provider)
- Relevant logs or error messages

### Suggesting Enhancements

We welcome feature suggestions! Please create an issue with:

- A clear description of the feature
- The problem it solves
- Potential implementation approach (optional)
- Any relevant examples or mockups

### Pull Requests

1. **Fork the repository** and create a new branch from `main`
2. **Make your changes** following our coding standards
3. **Test your changes** thoroughly
4. **Update documentation** if needed
5. **Submit a pull request** with a clear description

## Development Setup

### Prerequisites

- Python 3.11 or higher
- Git
- ripgrep (for code search functionality)
- An LLM provider (Ollama, Anthropic, or Google)

### Setup Steps

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/tarsis.git
cd tarsis

# Create virtual environment (using uv — recommended)
uv venv
source .venv/bin/activate  # Linux/macOS
# or: .venv\Scripts\activate  # Windows

# Install in editable mode with all providers and dev tools
uv pip install -e ".[all,dev]"

# Install ripgrep
sudo dnf install ripgrep  # Fedora/CentOS
# or
sudo apt install ripgrep  # Ubuntu/Debian
# or: brew install ripgrep  # macOS

# Copy environment template
cp .env.example .env
# Edit .env with your configuration

# Run the application
python run.py
```

## Coding Standards

### Python Style

- Code is formatted and linted with **ruff** (`line-length = 100`, `target-version = "py311"`)
- Type checking with **mypy** (`python_version = "3.11"`)
- Use type hints for function arguments and return values
- Write docstrings for all public functions and classes
- Keep functions focused and reasonably sized
- Import sorting is handled by ruff (`isort` rules)

### Code Organization

```python
# Example function structure
def function_name(arg1: str, arg2: int) -> bool:
    """
    Brief description of what the function does.

    Args:
        arg1: Description of first argument
        arg2: Description of second argument

    Returns:
        Description of return value
    """
    # Implementation
    pass
```

### Imports

- Group imports: standard library, third-party, local
- Use absolute imports for clarity
- Sort imports alphabetically within groups

```python
# Standard library
import os
import sys
from typing import Any

# Third-party
from fastapi import FastAPI
import httpx

# Local
from .agent import AgentTask
from .tools import ToolExecutor
```

### Logging

- Use the logging module, not print() statements
- Choose appropriate log levels:
  - `DEBUG`: Detailed information for debugging
  - `INFO`: General informational messages
  - `WARNING`: Warning messages for potentially problematic situations
  - `ERROR`: Error messages for failures

```python
import logging

logger = logging.getLogger(__name__)

# Good
logger.info("Processing issue #123")
logger.error(f"Failed to create branch: {e}")

# Avoid
print("Processing issue #123")
```

## Project Structure

```
tarsis/
├── pyproject.toml          # Package metadata, dependencies, tool config
├── src/tarsis/
│   ├── main.py             # FastAPI entry point
│   ├── context.py          # AppContext (dependency injection)
│   ├── logging_config.py   # Logging configuration
│   ├── agent/              # Recursive agent (task, types, context tracker, trials)
│   ├── llm/                # LLM providers + shared content preprocessing
│   ├── tools/              # Tool handlers
│   │   ├── github/         #   GitHub tools (split package, 6 tools)
│   │   ├── git_local/      #   Local git tools (split package, 6 tools)
│   │   └── *.py            #   File, search, discovery, edit, validation, task tools
│   ├── errors/             # Error categorization and formatting
│   ├── utils/              # Retry logic, content fixes
│   ├── observability/      # Reflection metrics
│   ├── github/             # GitHub API client
│   ├── repository/         # Code search and discovery
│   ├── commit/             # Conventional commits, multi-commit grouping
│   └── validation/         # Multi-tier validation system
├── tests/
│   ├── conftest.py         # Shared fixtures
│   ├── unit/               # Unit tests
│   └── integration/        # Integration tests
├── docs/                   # Documentation
└── run.py                  # Development entry point
```

## Adding New Features

### Adding a New Tool

Tools are the primary way the agent interacts with the system. To add a new tool:

1. Create a new handler class inheriting from `BaseToolHandler`
2. Implement required methods: `name`, `get_definition()`, `execute()`
3. Register the tool in `tools/__init__.py`

Example:

```python
# tools/my_new_tool.py
from .base import BaseToolHandler, ToolCategory, ToolDefinition, ToolResponse

class MyNewToolHandler(BaseToolHandler):
    @property
    def name(self) -> str:
        return "my_new_tool"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.TASK

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="Description of what this tool does",
            input_schema={
                "type": "object",
                "properties": {
                    "param1": {
                        "type": "string",
                        "description": "First parameter"
                    }
                },
                "required": ["param1"]
            },
            category=self.category,
        )

    async def execute(self, input_data: dict, context) -> ToolResponse:
        try:
            # Implementation
            result = do_something(input_data["param1"])
            return self._success_response(result)
        except Exception as e:
            return self._error_response(e)

# tools/__init__.py
from .my_new_tool import MyNewToolHandler

def create_default_tool_executor():
    executor = ToolExecutor()
    # ... existing tools
    executor.register(MyNewToolHandler())
    return executor
```

### Adding a New LLM Provider

To add support for a new LLM provider:

1. Create a new provider class inheriting from `BaseLLMProvider`
2. Implement required methods: `model_info`, `create_message()`, `create_message_stream()`
3. Add to the provider factory in `llm/__init__.py`

See `llm/anthropic_provider.py` or `llm/ollama_provider.py` for examples.

## Testing

Tarsis uses **pytest** with `pytest-asyncio` for async tests.

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=tarsis --cov-report=term-missing

# Run only unit tests
pytest tests/unit/ -v

# Run only integration tests
pytest tests/integration/ -v
```

### Test Structure

- **`tests/unit/`** — Unit tests for pure functions and isolated components (retry, content fixes, content preprocessor, tool executor, error formatter, agent types)
- **`tests/integration/`** — Integration tests that exercise larger subsystems (e.g., Ollama response parsing)
- **`tests/conftest.py`** — Shared fixtures (`mock_github_client`, `tool_executor`, `task_config`, etc.)

### Writing Tests

- Place unit tests in `tests/unit/test_<module>.py`
- Place integration tests in `tests/integration/test_<feature>.py`
- Use fixtures from `conftest.py` for common setup
- Async tests are auto-detected (configured via `asyncio_mode = "auto"` in `pyproject.toml`)

## Documentation

- Update relevant `.md` files when adding features
- Add docstrings to all new functions and classes
- Include usage examples in documentation

## Quality Checks

Before submitting a pull request, run these checks:

```bash
# Format code
ruff format src/tarsis/

# Lint
ruff check src/tarsis/

# Type check
mypy src/tarsis/ --ignore-missing-imports

# Run tests
pytest tests/ -v
```

## Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/) format:

```
feat: add support for GitLab webhooks

- Implement GitLab webhook parsing
- Add GitLab API client
- Update documentation with GitLab setup instructions
```

**Format:**
- First line: `type(scope): description` (72 chars or less)
- Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`, `perf`, `build`, `ci`
- Blank line
- Detailed description with bullet points if needed

## Code Review Process

1. All pull requests require review before merging
2. Reviewers will check for:
   - Code quality and style
   - Test coverage
   - Documentation updates
   - Potential bugs or security issues
3. Address review comments promptly
4. Keep PRs focused on a single feature or fix

## Questions?

If you have questions about contributing:

- Check existing documentation ([architecture.md](architecture.md), [quickstart.md](quickstart.md))
- Search existing issues on GitHub
- Create a new issue with your question

## License

By contributing to Tarsis, you agree that your contributions will be licensed under the Apache License 2.0.

---
