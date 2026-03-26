# Tarsis Architecture (v0.4.0)

## Overview

Tarsis is an AI-powered GitHub issue implementation assistant that uses a **custom agentic architecture**. Instead of using heavy frameworks like LangGraph or AutoGen, Tarsis implements a simple but powerful recursive agent loop with tool calling.

**Capabilities:**
- Autonomous issue implementation
- Local repository management with per-task isolation
- Advanced git operations (rename with history, symlinks, batch operations)
- AI-powered conventional commit messages
- Multi-commit support with intelligent grouping
- Multi-tier validation (tests, static analysis, linting, syntax)
- Intelligent code search and discovery
- 25 tools across 5 categories (24 active in webhook mode)

## Core Architecture

```
┌──────────────────────────────────────────────────────────┐
│  GitHub Webhook (FastAPI)                                │
│  - Listens for /implement command                        │
│  - Triggers agent task                                   │
└───────────────────────┬──────────────────────────────────┘
                        │
┌───────────────────────▼──────────────────────────────────┐
│  AgentTask (Recursive Loop)                              │
│  - Maintains conversation history                        │
│  - Makes LLM requests with tools                         │
│  - Executes tools based on responses                     │
│  - Manages task state & validation tracking              │
│  - Per-task clone manager (workspace isolation)          │
└───────────────────────┬──────────────────────────────────┘
                        │
     ┌──────────────────┴──────────────────┐
     │                                     │
┌────▼────────┐                    ┌───────▼───────┐
│ToolExecutor │                    │ LLM Provider  │
│ Coordinator │                    │  (Abstract)   │
└────┬────────┘                    └───────┬───────┘
     │                                     │
     ├─ GitHub Tools (6)                   ├─ Anthropic (Claude)
     ├─ File Tools (5)                     ├─ Ollama (Local)
     ├─ Code Search (3)                    └─ Gemini (Google)
     ├─ Discovery (1)
     ├─ Validation (1)
     ├─ Local Git Ops (6)
     └─ Task Management (3)
            │
            └─ Commit Message Generator
                      │
              ┌───────┴────────┐
              │                │
      Conventional        Validator
        Commits
```

## The Recursive Agent Loop

The core of Tarsis is the recursive request-response loop in `AgentTask`:

```python
while not done and iteration < max_iterations:
    # 1. Build system prompt with context
    system_prompt = build_system_prompt()
    tools = get_tool_definitions()

    # 2. Make LLM request
    response = await llm.create_message(
        system=system_prompt,
        messages=conversation_history,
        tools=tools
    )

    # 3. Extract and execute tools
    tool_results = []
    for tool_use in response.tool_uses:
        if tool_use.name == "attempt_completion":
            done = True
            break
        result = await tool_executor.execute(tool_use)
        tool_results.append(result)

    # 4. Add results to history and continue
    conversation_history.append(response)
    conversation_history.append(tool_results)
```

## Key Components

### 1. Agent Layer (`agent/`)

**Purpose**: Main orchestrator of the agent loop

The agent layer is split into focused modules:

- **`task.py`** — `AgentTask` class: recursive loop, LLM requests, tool execution
- **`types.py`** — `TaskStatus`, `TaskConfig`, `ToolUse`, `ToolResult` dataclasses
- **`context_tracker.py`** — `ContextTracker`: tracks files accessed/modified, branch, PR URL, tool usage, validation state
- **`trial_executor.py`** — `TrialExecutor`: multi-trial Reflexion execution for retry-based workflows
- **`reflection.py`** — `ReflectionTrigger`: triggers self-reflection on repeated errors

**Key Methods** (AgentTask):
- `execute(initial_prompt)` - Main entry point
- `_initiate_task_loop()` - Start the recursive loop
- `_recursively_make_requests()` - Single iteration of the loop

### 2. ToolExecutor (`tools/executor.py`)

**Purpose**: Coordinate tool execution (coordinator pattern)

**Responsibilities**:
- Register tool handlers
- Provide tool definitions to LLM (with category filtering)
- Route tool calls to appropriate handlers via typed `ToolUse` objects
- Handle execution errors

Tool handlers receive shared dependencies through `AppContext` (dependency injection) rather than module-level singletons. The execution context is typed via the `ToolContext` protocol.

**Tool Categories** (`ToolCategory` enum):
- **GITHUB** (`tools/github/`): Read issues, create branches, create PRs, modify files, commit changes, post comments
- **FILE** (`tools/file_tools.py`, `tools/edit_tools.py`): Read files, list directories, search filenames, repository overview, edit files
- **CODE_ANALYSIS** (`tools/search_tools.py`, `tools/discovery_tools.py`): Search code content, find symbols, pattern matching, intelligent discovery
- **GIT** (`tools/git_local/`): Rename, symlink, batch modify, branch management, diff
- **TASK** (`tools/task_tools.py`): Create plans, ask questions, signal completion

### 3. Code Search System (`repository/search.py`)

**Purpose**: Fast code search and symbol finding using ripgrep

**Components**:

**CodeSearcher** - Core search engine
- Executes ripgrep for fast content search
- Supports text and regex search
- Provides context lines around matches
- Filters by file patterns

**SymbolFinder** - Symbol discovery
- Finds function/class definitions
- Multi-language support (Python, JS, Go, Java, Rust, etc.)
- Language-specific regex patterns
- Symbol type detection

**ResultRanker** - Relevance scoring
- Scores results by match quality
- Prioritizes definitions over usages
- File importance weighting (source > test > docs)
- Position-based scoring

### 4. Local Repository Management (`repository/local.py`)

**Purpose**: Per-task workspace isolation with local git operations

**Components**:

**CloneManager** - Repository lifecycle management
- Async clone operations with GitPython
- Per-task workspace isolation (UUID-based paths)
- Shallow clone support for performance (`--depth=1`)
- Branch checkout and management
- Automatic cleanup on task completion
- Retry logic with exponential backoff
- Configurable workspace directory

**Configuration**:
- `TARSIS_WORKSPACE_DIR` - Workspace root (default: `/tmp/tarsis`)
- `TARSIS_CLEANUP_ON_EXIT` - Auto-cleanup (default: `true`)

### 5. Advanced File Operations (`repository/file_operations.py`)

**Purpose**: Local git operations impossible via GitHub API

**Components**:

- `rename_file()` - Rename with history preservation (uses `git mv`)
- `create_symlink()` - Native git symlinks (mode 120000)
- `can_create_symlinks()` - Platform detection (Windows Developer Mode check)
- `safe_push()` - Push with conflict detection
- `batch_modify_files()` - Atomic multi-file operations

### 6. Commit Message Generation (`commit/`)

**Purpose**: AI-powered conventional commit messages with validation

**Components**:

**Conventional Commits** (`conventional.py`)
- 11 standard commit types (feat, fix, docs, style, refactor, test, chore, perf, build, ci, revert)
- Automatic type detection from file paths and content
- Automatic scope detection from file structure
- Parsing and formatting utilities
- Breaking change support

**Validator** (`validator.py`)
- Comprehensive validation (error/warning/info severity)
- Imperative mood checking (30+ verbs)
- Length validation (header ≤72, body lines ≤100)
- Scope format validation
- Actionable improvement suggestions

**Message Generator** (`message_generator.py`)
- AI-powered generation using existing LLM providers
- Multi-attempt validation (max 3 tries)
- Heuristic fallback when AI unavailable
- Temperature control (default: 0.3)
- Confidence scoring

**Configuration**:
- `COMMIT_AUTO_GENERATE_DEFAULT` - Auto-gen by default (default: `false`)
- `COMMIT_VALIDATION_STRICTNESS` - strict/normal/lenient (default: `normal`)
- `COMMIT_MAX_HEADER_LENGTH` - Header limit (default: `72`)
- `COMMIT_MAX_LINE_LENGTH` - Body limit (default: `100`)
- `COMMIT_GENERATION_TEMPERATURE` - AI temperature (default: `0.3`)

### 7. Multi-Commit Support (`commit/grouping.py`)

**Purpose**: Intelligent grouping of file changes into logical commits

**Components**:

**CommitGroup** (`dataclass`)
- Tracks files for a single commit
- Commit type, scope, and description hint
- Metrics: file_count, total_additions, total_deletions, total_loc
- File path list for debugging

**Grouping Strategies** (`GroupingStrategy` abstract base):

1. **TypeBasedGrouping** - Group by commit type
   - Uses file patterns to detect type (test/, docs/, src/)
   - Smart merging of small groups (<3 files)
   - Never merges: test, docs, ci (critical separations)
   - Merges compatible: style+refactor, fix+test, feat+test
   - Configurable: min_files_per_group, merge_threshold

2. **DependencyAwareGrouping** - Order by logical dependencies
   - Priority map ensures safe commit sequences
   - Order: build/ci → refactor → perf → feat/fix → test → docs → style → chore
   - Prevents breaking intermediate states
   - Refines existing groups (doesn't create new ones)

3. **SizeBasedGrouping** - Split large groups
   - Max 15 files or 500 LOC per commit
   - Preserves directory locality (files in same dir stay together)
   - Respects size limits when splitting
   - Refines existing groups (doesn't create new ones)

4. **SingleCommitGrouping** - Fallback strategy
   - Puts all files in one commit
   - Used when multi-commit adds no value

**CommitGrouper** - Orchestrator
- Applies strategies in sequence
- Initial grouping → refinements → validation
- Enforces max_groups limit (merges smallest groups)
- Validates: all files included, no duplicates, no empty groups

**Heuristic Detection** (`should_use_multi_commit()`):
- <5 files → single commit (not worth splitting)
- All same type → single commit (no benefit)
- Returns bool recommendation

**Tool Integration**:
- `commit_changes` tool: multi_commit parameter (GitHub API)
- `modify_files_local` tool: multi_commit parameter (local git)
- Both require auto_generate_message=true
- Sequential commit creation (each commit parents the next)
- Fallback to single commit when beneficial

**Configuration**:
- `MULTI_COMMIT_DEFAULT` - Enable by default (default: `false`)
- `MULTI_COMMIT_MIN_FILES` - Min files to trigger (default: `5`)
- `MULTI_COMMIT_MAX_COMMITS` - Max commits to create (default: `5`)
- `MULTI_COMMIT_MIN_GROUP_SIZE` - Min files per group (default: `2`)
- `MULTI_COMMIT_MERGE_THRESHOLD` - Merge threshold (default: `2`)
- `MULTI_COMMIT_MAX_FILES_PER_COMMIT` - Max files/commit (default: `15`)
- `MULTI_COMMIT_MAX_LOC_PER_COMMIT` - Max LOC/commit (default: `500`)

**Example Workflow**:
```
Input: 12 files (3 src/, 4 test/, 2 docs/, 3 config/)
  ↓
TypeBasedGrouping → 4 groups (feat, test, docs, chore)
  ↓
DependencyAwareGrouping → Ordered (chore, feat, test, docs)
  ↓
SizeBasedGrouping → No splitting needed (all <15 files)
  ↓
Output: 4 commits with AI-generated messages
```

### 8. Validation System (`validation/`)

**Purpose**: Test execution and code validation with multi-tier fallback

**Components**:

**Detection:**
- **TestFrameworkDetector** - Multi-language test detection
  - Detects test frameworks (pytest, jest, go test, cargo test, rspec, junit)
  - Finds test files and directories
  - Identifies test commands
  - Supports 7 languages (Python, JS/TS, Go, Rust, Java, Ruby)
- **ValidationTierDetector** - Fallback validation detection
  - Detects static analysis tools (mypy, tsc, flow, pyright)
  - Detects linters (pylint, flake8, eslint, rubocop)
  - Determines available validation tiers

**Orchestration & User Interaction:**
- **ValidationOrchestrator** - Coordinates validation workflow
  - Detects tests and available tiers
  - Handles "no tests found" scenario
  - Manages multi-tier fallback chain
  - Returns unified validation results
- **NoTestsHandler** - User interaction when no tests
  - Asks user for decision (proceed/create tests/skip/abort)
  - Configurable behavior
  - Integration with ask_followup_question tool
- **ValidationReporter** - Result formatting
  - PR comment generation
  - Agent-facing feedback format
- **Result Types** - Comprehensive data structures
  - ValidationResult, TestResult, AnalysisResult, LintResult, SyntaxResult
  - Failure tracking, error details, metadata
- **run_validation Tool** - Agent-facing interface
  - Configurable parameters (no_tests_behavior, require_tests, modified_files)
  - Full integration with orchestrator and user interaction

**Execution Components**:
- **TestRunner** - Execute tests (pytest, jest, go test, cargo test, rspec, junit)
- **StaticAnalyzer** - Run type checking (mypy, tsc, flow, pyright)
- **Linter** - Run linters (pylint, flake8, eslint, rubocop, rustfmt)
- **SyntaxChecker** - Check syntax (all languages, always-available fallback)
- **DependencyValidator** - Validate imports/dependencies

**Validation Workflow**:
1. Detect test framework and available tiers
2. Run tests if available
3. Fallback to static analysis → linting → syntax if no tests
4. User interaction for "no tests found" scenario
5. Validation enforcement (prevents PRs with broken code)

### 9. LLM Provider (`llm/`)

**Purpose**: Abstract LLM API access

The LLM layer includes:

- **`provider.py`** — `ILLMProvider` interface, `BaseLLMProvider` base class, `Message`/`AssistantMessage` dataclasses, `ContentBlock`/`MessageContent` type aliases
- **`anthropic_provider.py`** — Anthropic Claude integration
- **`gemini_provider.py`** — Google Gemini integration
- **`ollama_provider.py`** — Local Ollama integration
- **`content_preprocessor.py`** — Shared tool-result truncation and message preprocessing (used by all providers)

**Supported Providers**:
- **Anthropic** (Claude Opus 4.6, Sonnet 4.6, Haiku 4.5) - Production recommended
- **Gemini** (Gemini 2.5 Pro, Flash, Flash Lite) - Fast and cost-effective
- **Ollama** (Local models: Qwen 2.5 Coder, Llama, DeepSeek) - Free, local

**Interface**:
```python
class ILLMProvider(ABC):
    @property
    @abstractmethod
    def model_info(self) -> ModelInfo: ...

    @abstractmethod
    async def create_message(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> AssistantMessage

    @abstractmethod
    async def create_message_stream(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> AsyncIterator[dict[str, Any]]
```

`BaseLLMProvider(ILLMProvider)` provides shared functionality (retry logic, content preprocessing) and is the base class used by all concrete providers.

**Features**:
- Unified interface across all providers
- Streaming support (real-time responses)
- Tool calling support (function calling)
- Retry logic with exponential backoff
- Configurable timeouts and limits
- Shared content preprocessing and truncation

### 10. PromptBuilder (`prompts/builder.py`)

**Purpose**: Modular system prompt construction

**Features**:
- Reusable prompt components
- Template variable substitution
- Context injection

**Components**:
- `AGENT_ROLE` - Identity and purpose
- `CAPABILITIES` - What the agent can do
- `RULES` - Behavioral guidelines
- `WORKFLOW` - Recommended process
- `TASK_CONTEXT` - Dynamic context injection

## Tool System

### Tool Handler Interface

All tools implement `IToolHandler`:

```python
class IToolHandler:
    @property
    def name(self) -> str

    @property
    def category(self) -> ToolCategory

    def get_definition(self) -> ToolDefinition

    async def execute(
        input_data: Dict,
        context: ToolContext | None = None
    ) -> ToolResponse
```

Tool handlers receive shared dependencies (GitHub client, config) via `AppContext` passed at construction time, rather than accessing module-level singletons.

### Available Tools

**GitHub Tools** (6 tools):
- `read_issue` - Read issue details and comments
- `create_branch` - Create a new branch
- `modify_file` - Create/update single file with commit (supports AI commit messages)
- `commit_changes` - Batch file operations with single commit (supports AI commit messages)
- `create_pull_request` - Submit PR (with validation enforcement)
- `post_comment` - Post comment on issue

**File Tools** (5 tools):
- `read_file` - Read file contents
- `list_files` - List directory contents
- `search_files` - Search by filename pattern (glob)
- `get_repository_overview` - Get repo structure overview
- `edit_file` - Edit files using SEARCH/REPLACE blocks

**Code Search Tools** (3 tools):
- `search_code` - Search within file contents (ripgrep)
- `find_symbol` - Find function/class definitions
- `grep_pattern` - Advanced regex pattern search

**Discovery Tools** (1 tool):
- `discover_relevant_files` - Intelligent file discovery with LLM reasoning

**Validation Tools** (1 tool):
- `run_validation` - Run tests/static analysis/linting/syntax checking with multi-tier fallback

**Local Git Operations** (6 tools):
- `rename_file` - Rename/move files with history preservation (supports AI commit messages)
- `create_symlink` - Create symbolic links (platform-aware, supports AI commit messages)
- `modify_files_local` - Batch operations via local git (supports AI commit messages)
- `create_branch_local` - Create branches via local git (faster, works offline)
- `get_branches_local` - List and inspect local and remote branches
- `get_diff_local` - Get git diff between commits, branches, or working directory

**Task Management Tools** (3 tools):
- `create_plan` - Create implementation plan
- `ask_followup_question` - Ask user for clarification (disabled in webhook mode)
- `attempt_completion` - Signal task is done

**Total**: 25 tools defined (24 active in webhook mode; `ask_followup_question` is disabled)

**AI-Powered Features**:
- 5 tools support automatic commit message generation (all file modification tools)
- Conventional commits format (feat, fix, docs, style, refactor, etc.)
- Automatic type and scope detection
- Validation and quality checking
- Heuristic fallback when AI unavailable

## Execution Flow

### Typical Task Flow

1. **Webhook receives /implement command**
2. **Agent initialized** with task config and tools
3. **Initial prompt built** from issue data
4. **Agent loop starts**:

   a. **Iteration 1**: Agent reads issue

   b. **Iteration 2**: Agent creates plan

   c. **Iteration 3**: Agent reads relevant files

   d. **Iteration 4-N**: Agent modifies files, creates branch

   e. **Iteration N+1**: Agent creates PR

   f. **Completion**: Agent uses `attempt_completion`

5. **Results posted** to GitHub issue

## Safety & Limits

### Iteration Limits
- **Max iterations**: 25 (configurable)
- **Max consecutive mistakes**: 3 (configurable)
- **Timeout**: Per LLM request timeout (180s)

## Configuration

### Environment Variables

```bash
# GitHub
GITHUB_TOKEN=ghp_xxx
GITHUB_REPO_OWNER=myorg
GITHUB_REPO_NAME=myrepo

# LLM Provider
LLM_PROVIDER=ollama  # or anthropic, gemini
LLM_MODEL_ID=qwen2.5-coder:7b  # optional, uses defaults
LLM_API_KEY=xxx  # for Anthropic/OpenAI

# Ollama (if using local)
OLLAMA_BASE_URL=http://localhost:11434
```

### Task Configuration

```python
TaskConfig(
    issue_number=123,
    repo_owner="myorg",
    repo_name="myrepo",
    default_branch="main",
    max_iterations=25,
    max_consecutive_mistakes=3,
    auto_approve=False
)
```

## Project Structure

```
tarsis/
├── pyproject.toml                # Package metadata, dependencies, tool config
├── src/tarsis/
│   ├── main.py                   # FastAPI entry point, webhook handler
│   ├── context.py                # AppContext (dependency injection)
│   ├── logging_config.py         # Logging configuration
│   ├── agent/
│   │   ├── task.py               # AgentTask (recursive agent loop)
│   │   ├── types.py              # TaskStatus, TaskConfig, ToolUse, ToolResult
│   │   ├── context_tracker.py    # ContextTracker (files, branch, validation state)
│   │   ├── trial_executor.py     # TrialExecutor (multi-trial Reflexion)
│   │   └── reflection.py         # ReflectionTrigger
│   ├── llm/
│   │   ├── provider.py           # ILLMProvider, BaseLLMProvider, Message, type aliases
│   │   ├── anthropic_provider.py # Claude integration
│   │   ├── gemini_provider.py    # Gemini integration
│   │   ├── ollama_provider.py    # Local LLM support
│   │   └── content_preprocessor.py # Shared truncation & message preprocessing
│   ├── tools/
│   │   ├── base.py               # IToolHandler, ToolContext Protocol, ToolDefinition
│   │   ├── executor.py           # ToolExecutor coordinator
│   │   ├── diff_editor.py        # SEARCH/REPLACE block parser
│   │   ├── github/               # GitHub operations (6 tools, split package)
│   │   │   ├── issues.py         #   ReadIssueHandler
│   │   │   ├── branches.py       #   CreateBranchHandler
│   │   │   ├── files.py          #   ModifyFileHandler
│   │   │   ├── commits.py        #   CommitChangesHandler
│   │   │   ├── pull_requests.py  #   CreatePullRequestHandler
│   │   │   └── comments.py       #   PostCommentHandler
│   │   ├── git_local/            # Local git operations (6 tools, split package)
│   │   │   ├── rename.py         #   RenameFileHandler
│   │   │   ├── symlink.py        #   CreateSymlinkHandler
│   │   │   ├── batch_modify.py   #   ModifyFilesLocalHandler
│   │   │   ├── branch.py         #   CreateBranchLocalHandler
│   │   │   ├── branches.py       #   GetBranchesLocalHandler
│   │   │   └── diff.py           #   GetDiffLocalHandler
│   │   ├── file_tools.py         # File operations (4 tools)
│   │   ├── edit_tools.py         # Diff-based editing (1 tool)
│   │   ├── search_tools.py       # Code search (3 tools)
│   │   ├── discovery_tools.py    # Intelligent file discovery (1 tool)
│   │   ├── validation_tools.py   # Multi-tier validation (1 tool)
│   │   └── task_tools.py         # Task management (3 tools)
│   ├── errors/
│   │   ├── categories.py         # ErrorCategory, categorize_error
│   │   └── formatter.py          # ErrorFormatter, format_error_for_user
│   ├── utils/
│   │   ├── retry.py              # Retry logic with exponential backoff
│   │   └── content_fixes.py      # Shared content unescaping/cleaning
│   ├── observability/
│   │   └── reflection_metrics.py # Reflection metrics tracking
│   ├── prompts/                  # Modular prompt construction
│   ├── github/                   # GitHub API client
│   ├── repository/               # Code search, discovery, local clones
│   ├── commit/                   # Conventional commits, multi-commit grouping
│   └── validation/               # Multi-tier validation system
├── tests/
│   ├── conftest.py               # Shared fixtures
│   ├── unit/                     # Unit tests
│   └── integration/              # Integration tests
├── docs/
│   ├── architecture.md           # This file
│   ├── quickstart.md             # Setup and usage guide
│   ├── contributing.md           # Contribution guidelines
│   └── reflexion_guide.md        # Reflexion execution guide
├── .env.example                  # Configuration template
└── run.py                        # Development entry point
```

---

**Version**: v0.4.0
