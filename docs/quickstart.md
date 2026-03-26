# Tarsis Quick Start Guide

## Installation

Tarsis requires **Python 3.11+**.

```bash
# Clone the repository
git clone <your-repo-url>
cd tarsis

# Create and activate virtual environment (using uv -- recommended)
uv venv
source .venv/bin/activate  # Linux/macOS
# or
.venv\Scripts\activate  # Windows

# Install Tarsis with all LLM providers and dev tools
uv pip install -e ".[all,dev]"

# Or install with only the provider you need
uv pip install -e ".[anthropic]"   # Anthropic Claude
uv pip install -e ".[gemini]"      # Google Gemini
uv pip install -e "."              # Ollama only (no extras needed)

# Alternative: use pip instead of uv
# python -m venv venv && source venv/bin/activate
# pip install -e ".[all,dev]"

# Install ripgrep (required for code search)
# Linux/WSL
sudo apt install ripgrep  # Debian/Ubuntu
# or
sudo dnf install ripgrep  # Fedora/CentOS

# macOS
brew install ripgrep

# Windows
# Download from: https://github.com/BurntSushi/ripgrep/releases
# Or use: choco install ripgrep
```

## Configuration

Copy environment template:

```bash
cp .env.example .env
# Edit .env with your configuration
```

## Running Tarsis

From the project root, run `python run.py` after configuring your `.env` file.

The `run.py` script handles all setup automatically. Below are detailed instructions for different LLM providers.

## Running with Ollama (Recommended for Local)

### 1. Install Ollama

```bash
# Linux/WSL
curl -fsSL https://ollama.com/install.sh | sh

# macOS
brew install ollama

# Windows
# Download from https://ollama.com/download
```

### 2. Pull a Code Model

```bash
# Recommended: Qwen 2.5 Coder (excellent for coding tasks)
ollama pull qwen2.5-coder:7b

# Alternatives:
# ollama pull llama3.1:8b
# ollama pull deepseek-coder:6.7b
# ollama pull codellama:13b
```

### 3. Start Ollama

```bash
ollama serve
# Runs on http://localhost:11434
```

### 4. Run Tarsis

```bash
# From the project root directory
python run.py
```

**Note**: Use the `run.py` entry point script - it properly sets up Python paths and loads environment variables.

## Running with Anthropic (Claude)

### 1. Get API Key

Get your API key from: https://console.anthropic.com/

### 2. Configure

```bash
export ANTHROPIC_API_KEY=sk-ant-xxx
export LLM_PROVIDER=anthropic
export LLM_MODEL_ID=claude-sonnet-4-6  # or claude-opus-4-6
```

### 3. Run Tarsis

```bash
# From the project root directory
python run.py
```

## GitHub Webhook Setup

### Local Development (using smee.io)

1. **Create a Smee channel**:
   ```bash
   npm install -g smee-client
   smee -u https://smee.io/new -t http://localhost:8000/webhook
   ```

2. **Configure GitHub webhook**:
   - Go to your repo -> Settings -> Webhooks -> Add webhook
   - Payload URL: `https://smee.io/YOUR_CHANNEL_ID`
   - Content type: `application/json`
   - Events: Select "Issue comments"

3. **Test**: Comment `/implement` on any issue

### Production (Direct Webhook)

1. **Deploy Tarsis** to a server with public URL

2. **Configure webhook**:
   - Payload URL: `https://your-server.com/webhook`
   - Secret: Generate a secure secret
   - Events: "Issue comments"

3. **Add webhook validation** (see TODO in `main.py`)

## Repository Requirements for Validation

To enable full validation capabilities (tests, linting, type checking) for repositories that Tarsis works on, you must install the necessary test tools and validation dependencies **in the Tarsis environment** (where Tarsis is running).

Tarsis validates code changes before creating pull requests using a multi-tier validation system:

1. **Tier 1: Tests** - Runs pytest, jest, go test, etc.
2. **Tier 2: Static Analysis** - Runs mypy, tsc, flow, etc.
3. **Tier 3: Linting** - Runs pylint, eslint, rubocop, etc.
4. **Tier 4: Syntax** - Always available (Python, JS, Go, Rust, Ruby, Java)

For tiers 1-3 to work, the corresponding tools must be installed where Tarsis is running.

### Installation Guide

**For Python Repositories:**
```bash
# Activate Tarsis's virtual environment
source venv/bin/activate

# Install test frameworks
pip install pytest              # For pytest-based repositories
pip install coverage            # For coverage reporting (optional)

# Install static analysis tools
pip install mypy                # Type checking
pip install pyright             # Alternative type checker

# Install linters
pip install pylint flake8       # Code quality tools
```

**For JavaScript/TypeScript Repositories:**
```bash
# Install Node.js test frameworks globally
npm install -g jest             # Jest test framework
npm install -g mocha            # Mocha test framework
npm install -g vitest           # Vitest test framework

# Install type checking and linting
npm install -g typescript       # TypeScript compiler
npm install -g eslint           # Linting tool
```

**For Go Repositories:**
```bash
# Ensure Go SDK is installed
go version                      # Should show Go 1.18+

# go test is included with Go SDK
```

**For Rust Repositories:**
```bash
# Ensure Rust toolchain is installed
cargo --version                 # Should show cargo/rustc

# cargo test is included with Rust toolchain
```

**For Ruby Repositories:**
```bash
# Install RSpec test framework
gem install rspec

# Install linting tools
gem install rubocop
```

### What Happens Without Test Tools

If test tools are not installed, Tarsis will:
1. Detect that tests exist in the repository
2. Attempt to run the test framework
3. Receive a "command not found" error
4. **Automatically fall back** to syntax validation only
5. Log a message like: `"Tests detected but pytest not installed - using fallback validation"`

The validation will still pass with syntax checking, but you won't get the full test coverage.

## Example: Simple Bug Fix

**Issue**: "Fix typo in README.md - change 'instalation' to 'installation'"

**Agent execution**:

```
Iteration 1:
  Tool: read_issue(123)
  Result: Understands the typo fix needed

Iteration 2:
  Tool: read_file("README.md")
  Result: Reads current README content

Iteration 3:
  Tool: create_branch("fix/readme-typo")
  Result: Creates branch

Iteration 4:
  Tool: modify_file("README.md", corrected_content)
  Result: Fixes the typo

Iteration 5:
  Tool: create_pull_request(...)
  Result: Creates PR with changes

Iteration 6:
  Tool: attempt_completion("Fixed typo in README")
  Result: Task completes
```

## Example: Using Code Search

**Issue**: "Find all places where the `authenticate` function is called"

**Agent execution**:

```
Iteration 1:
  Tool: read_issue(456)
  Result: Understands need to find authenticate calls

Iteration 2:
  Tool: search_code(query="authenticate(", file_pattern="*.py")
  Result: Finds 12 matches across 5 files with context

Iteration 3:
  Tool: post_comment("Found 12 calls to authenticate() in: ...")
  Result: Posts summary to issue

Iteration 4:
  Tool: attempt_completion("Analysis complete")
  Result: Task completes
```

## Example: Intelligent File Discovery

**Issue**: "I need to understand how payment processing works in this codebase"

**Agent execution**:

```
Iteration 1:
  Tool: discover_relevant_files(query="payment processing and transactions", max_files=5)
  Result: Returns ranked list of 5 most relevant files:
    1. src/payments/processor.py (score: 0.95) - "Main payment processing logic"
    2. src/payments/stripe.py (score: 0.88) - "Stripe payment integration"
    3. src/models/payment.py (score: 0.82) - "Payment data models"
    4. tests/test_payments.py (score: 0.75) - "Payment processing tests"
    5. src/webhooks/stripe_webhook.py (score: 0.70) - "Stripe webhook handlers"

Iteration 2:
  Tool: read_file("src/payments/processor.py")
  Result: Reads main payment logic

Iteration 3:
  Tool: read_file("src/payments/stripe.py")
  Result: Reads Stripe integration

Iteration 4:
  Tool: post_comment("Payment processing is handled by processor.py which uses...")
  Result: Posts comprehensive analysis

Iteration 5:
  Tool: attempt_completion("Documented payment processing architecture")
  Result: Task completes
```

## Customization

### Add Custom Tools

```python
from tarsis.tools.base import BaseToolHandler, ToolDefinition, ToolResponse, ToolCategory

class MyCustomTool(BaseToolHandler):
    @property
    def name(self) -> str:
        return "my_tool"

    @property
    def category(self) -> ToolCategory:
        return ToolCategory.TASK

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description="My custom tool",
            input_schema={...},
            category=self.category
        )

    async def execute(self, input_data, context):
        # Your logic here
        return self._success_response("Done!")

# Register it
tool_executor.register(MyCustomTool())
```

### Customize Prompts

```python
from tarsis.prompts import PromptBuilder, PromptComponent

builder = PromptBuilder()
builder.register(PromptComponent(
    name="CUSTOM_RULES",
    content="Always add unit tests for new features.",
    required=True
))
```

### Change Model

```bash
# Try different Ollama models
export LLM_MODEL_ID=llama3.1:8b
# or
export LLM_MODEL_ID=deepseek-coder:6.7b

# Try different Claude models
export LLM_MODEL_ID=claude-opus-4-6              # More powerful
# or
export LLM_MODEL_ID=claude-haiku-4-5-20251001   # Faster/cheaper
```

## Debugging

### View Agent Logs

The agent prints detailed logs:

```
Starting iteration 1/25
Making LLM request...
Executing tool: read_issue
Tool result: [issue content]
...
```

### Check LLM Provider

```bash
# Test Ollama
curl http://localhost:11434/api/tags

# Test Anthropic
export ANTHROPIC_API_KEY=xxx
python -c "from anthropic import Anthropic; print(Anthropic().models.list())"
```

### Configuration Options

You can customize the server via environment variables:

```bash
# In your .env file or export before running
TARSIS_HOST=0.0.0.0  # Bind to all interfaces (default: 127.0.0.1)
TARSIS_PORT=3000     # Custom port (default: 8000)
LOG_LEVEL=debug      # Logging level (default: info)
```

## Troubleshooting

### Import Errors

If you see `ImportError: attempted relative import beyond top-level package`:

```bash
# Use run.py from project root
cd /path/to/tarsis
python run.py

# Don't run main.py directly
# cd src/tarsis && python main.py  # This will fail!
```

### Missing Dependencies

```bash
# Make sure virtual environment is activated
source .venv/bin/activate

# Install/reinstall dependencies
uv pip install -e ".[all,dev]"

# Verify installation
uv pip list | grep -E "(fastapi|uvicorn|anthropic|httpx)"
```

### Ollama not responding

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Restart Ollama
pkill ollama
ollama serve &
```

### GitHub API rate limits

```bash
# Check your rate limit
curl -H "Authorization: token $GITHUB_TOKEN" \
  https://api.github.com/rate_limit
```

### Agent stuck in loop

- Check `max_iterations` setting (default: 25)
- Review agent logs for errors
- Ensure tools are returning proper responses

## Next Steps

1. **Try it out** - Comment `/implement` on a simple issue
2. **Read [architecture.md](architecture.md)** - Understand the system design
3. **Contribute** - See [contributing.md](contributing.md) for development guidelines
