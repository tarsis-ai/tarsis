<p align="center">
  <img src="logo.png" alt="Tarsis" width="200">
</p>

# Tarsis

**AI-Powered GitHub Issue Implementation Assistant**

Tarsis is an autonomous AI agent that implements GitHub issues using a custom recursive agent architecture with tool calling. Simply comment `/implement` on an issue, and Tarsis will autonomously analyze, plan, code, validate, and create a pull request.

## Features

- **Autonomous Implementation**: Recursive agent loop with multi-step planning and execution
- **Multi-LLM Support**: Works with Anthropic Claude, Ollama (local), and Google Gemini
- **Intelligent Code Discovery**: Hybrid file discovery combining filesystem scanning, code search (ripgrep), and LLM reasoning
- **Advanced Multi-Tier Validation**: 5-tier validation system (tests → static analysis → linting → syntax → dependency validation)
- **Local Repository Operations**: Full local clone management with branch operations and lifecycle management
- **Conventional Commits**: AI-powered commit message generation with validation and formatting
- **Tool-Based Architecture**: 25 production tools for GitHub operations, file management, code search, validation, and local git operations
- **Extensible Design**: Modular prompt system and plugin-style tool architecture

## Quick Start

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd tarsis

# Create virtual environment and install (using uv — recommended)
uv venv
source .venv/bin/activate  # Linux/macOS
# or: .venv\Scripts\activate  # Windows

uv pip install -e ".[all,dev]"

# Or install with only the provider you need
uv pip install -e ".[anthropic]"   # Anthropic Claude
uv pip install -e ".[gemini]"      # Google Gemini
uv pip install -e "."              # Ollama only (no extras needed)

# Alternative: use pip instead of uv
# python -m venv venv && source venv/bin/activate
# pip install -e ".[all,dev]"

# Install ripgrep (required for code search)
sudo dnf install ripgrep  # Fedora/CentOS
# or
sudo apt install ripgrep  # Ubuntu/Debian
# or: brew install ripgrep  # macOS
```

### Configuration

Create a `.env` file (see `.env.example` for reference):

```bash
# GitHub credentials
GITHUB_TOKEN=ghp_your_token_here
GITHUB_REPO_OWNER=your-username
GITHUB_REPO_NAME=your-repo

# LLM Provider (choose one)
# Option 1: Ollama (Local, Free)
LLM_PROVIDER=ollama
LLM_MODEL_ID=qwen2.5-coder:7b
OLLAMA_BASE_URL=http://localhost:11434

# Option 2: Anthropic Claude
# LLM_PROVIDER=anthropic
# LLM_MODEL_ID=claude-sonnet-4-6
# ANTHROPIC_API_KEY=sk-ant-xxx

# Option 3: Google Gemini
# LLM_PROVIDER=gemini
# LLM_MODEL_ID=gemini-2.5-flash
# GEMINI_API_KEY=xxx
```

### Running Tarsis

```bash
# Start the server
python run.py

# The webhook endpoint will be available at:
# http://localhost:8000/webhook
```

Configure your GitHub repository to send issue comment webhooks to this endpoint.

### Usage

1. Create or open a GitHub issue
2. Comment `/implement` on the issue
3. Tarsis will:
   - Analyze the issue requirements
   - Discover relevant files in your codebase
   - Create a feature branch
   - Implement the changes
   - Run validation (tests, linting, type checking)
   - Create a pull request with the implementation

## Repository Requirements

**Important**: When enabling Tarsis for a repository, ensure that the test requirements and validation tools for that repository are installed **where Tarsis is running**.

### Why This Matters

Tarsis performs multi-tier validation (tests → static analysis → linting → syntax checking) on code changes before creating pull requests. To execute these validations, the necessary tools must be available in the environment where Tarsis is running.

### What to Install

Depending on your target repository's testing framework and language, install the following in Tarsis's environment:

**Python Repositories:**
```bash
# In Tarsis's virtual environment
pip install pytest              # If repository uses pytest
pip install unittest            # Usually included in Python stdlib
pip install mypy                # For type checking
pip install pylint flake8       # For linting
```

**JavaScript/TypeScript Repositories:**
```bash
# Install Node.js dependencies globally or in Tarsis's environment
npm install -g jest mocha vitest   # Test frameworks
npm install -g typescript          # For type checking
npm install -g eslint              # For linting
```

**Other Languages:**
- **Go**: `go test` (requires Go SDK installed)
- **Rust**: `cargo test` (requires Rust toolchain installed)
- **Ruby**: `rspec` or `minitest` (requires Ruby and gems installed)

### Validation Fallback

If test tools are not available, Tarsis will automatically fall back to:
1. **Static analysis** (if tools like `mypy`, `tsc` are available)
2. **Linting** (if tools like `pylint`, `eslint` are available)
3. **Syntax checking** (always available as final fallback)

### Example Setup

```bash
# For a Python repository with pytest
cd /path/to/tarsis
source venv/bin/activate
pip install pytest mypy pylint

# Now Tarsis can run full validation on Python repositories
python run.py
```

## Architecture

Tarsis uses a **recursive agent loop** with tool calling, inspired by modern AI coding assistants:

```
GitHub Webhook → AgentTask (recursive loop) → LLM Provider (Claude/Ollama/Gemini)
                       ↓
                 Tool Executor
                       ↓
    ┌──────────────────┼──────────────────────┐
    ↓                  ↓                      ↓
GitHub Tools     File Operations     Code Search & Discovery
(6 tools)           (5 tools)              (4 tools)
    ↓                  ↓                      ↓
Task Tools      Validation Tools      Local Git Operations
(3 tools)           (1 tool)              (6 tools)
```

The agent autonomously plans and executes tasks using **25 production tools** across multiple categories.

For detailed architecture documentation, see [docs/architecture.md](docs/architecture.md).

## Tools

Tarsis provides 25 production tools organized into 6 categories:

### GitHub Tools (6)
| Tool | Description |
|------|-------------|
| `read_issue` | Read GitHub issue details, title, description, and comments |
| `create_branch` | Create a new branch for implementing the issue |
| `modify_file` | Create or update a single file with AI-powered commit messages |
| `commit_changes` | Commit multiple files atomically (single or multi-commit modes) |
| `create_pull_request` | Create a pull request with validation status |
| `post_comment` | Post comments on GitHub issues for status updates |

### File Tools (5)
| Tool | Description |
|------|-------------|
| `read_file` | Read file contents with truncation protection for large files |
| `list_files` | List files with filtering by directory, extension, or category |
| `search_files` | Search for files by name pattern using glob syntax |
| `get_repository_overview` | Get comprehensive repository overview (structure, languages, key files) |
| `edit_file` | Edit files using precise SEARCH/REPLACE blocks (diff-based editing) |

### Code Search Tools (4)
| Tool | Description |
|------|-------------|
| `search_code` | Search within file contents for text or patterns |
| `find_symbol` | Find symbol definitions (functions, classes, methods, interfaces) |
| `grep_pattern` | Advanced regex pattern search with context lines |
| `discover_relevant_files` | Intelligent file discovery using hybrid search + LLM reasoning |

### Task Tools (3)
| Tool | Description |
|------|-------------|
| `attempt_completion` | Signal task completion and end the agent loop |
| `ask_followup_question` | Ask user for clarification (interactive mode only) |
| `create_plan` | Create a detailed implementation plan before coding |

### Validation Tools (1)
| Tool | Description |
|------|-------------|
| `run_validation` | Multi-tier validation: tests → static analysis → linting → syntax checking |

### Local Git Tools (6)
| Tool | Description |
|------|-------------|
| `rename_file` | Rename/move files while preserving complete git history |
| `create_symlink` | Create symbolic links in the repository |
| `modify_files_local` | Batch file operations (create/update/delete/rename) via local git |
| `create_branch_local` | Create branches via local git (faster, works offline) |
| `get_branches_local` | List and inspect local and remote branches |
| `get_diff_local` | Get git diff between commits, branches, or working directory |

## Current Status (v0.4.0)

- ✅ Core agentic architecture (recursive agent loop)
- ✅ 25 production tools (GitHub, file operations, code search, validation, local git operations)
- ✅ Multi-provider LLM support (Anthropic, Ollama, Google)
- ✅ Intelligent file discovery and code search (hybrid approach with ripgrep)
- ✅ **Advanced multi-tier validation system** (5 tiers: tests → static analysis → linting → syntax → dependency)
- ✅ **Local repository clone management** with lifecycle management and branch operations
- ✅ **Conventional commits support** with AI-powered message generation and validation
- ✅ Local git operations (file rename, symlink creation, local file modifications)
- ✅ Dependency and import validation
- ✅ Fully functional for basic to advanced tasks

## Tech Stack

- **Python 3.11+** with asyncio
- **FastAPI** - Web framework for webhooks
- **Anthropic/Ollama/Google** - LLM providers
- **ripgrep** - Fast code search
- **GitHub API** - Repository operations
- **ruff** - Linting and formatting
- **mypy** - Static type checking
- **pytest** - Testing framework

## Documentation

- [Architecture](docs/architecture.md) - System design and component details
- [Quick Start](docs/quickstart.md) - Detailed setup and usage guide
- [Contributing](docs/contributing.md) - Development setup and contribution guidelines

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with the modern agentic architecture pattern
- Inspired by AI coding assistants like Claude Code, Cursor, Cline, and Aider
- Uses tool calling for autonomous task execution
