# Reflexion Framework Guide

## Overview

**Reflexion** is a framework that enables Tarsis to learn from its mistakes through verbal self-reflection. Instead of requiring model fine-tuning, Reflexion uses natural language feedback to improve the agent's performance iteratively.

---

## Quick Start

### 1. Enable Reflexion

Add to your `.env` file:

```bash
# Enable Reflexion framework
REFLEXION_ENABLED=true

# Choose execution mode
REFLEXION_MODE=within_task  # Options: within_task, multi_trial, hybrid
```

### 2. Run Tarsis

```bash
python run.py
```

That's it! Tarsis will now reflect on failures and learn from them.

### 3. See Learning in Action

When Tarsis encounters failures (validation errors, tool failures, etc.), it will:
1. Generate a self-reflection analyzing what went wrong
2. Store the insight in memory
3. Use the lesson to improve subsequent attempts

You'll see reflections in:
- **Logs**: `Reflection triggered: validation_failure`
- **Metrics**: Reflection counts and success rates

---

## How It Works

### The Reflexion Loop

```
┌─────────────────────────────────────────────┐
│ 1. Agent attempts task                      │
│    ↓                                        │
│ 2. Encounters failure (validation, tool)    │
│    ↓                                        │
│ 3. Triggers self-reflection                 │
│    ↓                                        │
│ 4. LLM generates verbal analysis            │
│    ↓                                        │
│ 5. Stores insight in memory                 │
│    ↓                                        │
│ 6. Injects insights into next prompts       │
│    ↓                                        │
│ 7. Makes better decisions                   │
└─────────────────────────────────────────────┘
```

### Example

**Trial 1**: Agent modifies code → Tests fail → Reflects:
> "Tests failed because I didn't handle null inputs. I assumed all inputs would be valid. Next time, add null checks before processing."

**Trial 2**: Agent reads reflection → Adds null checks → Tests pass

---

## Configuration

### Core Settings

```bash
# Enable/disable Reflexion
REFLEXION_ENABLED=true  # Default: true

# Execution mode
REFLEXION_MODE=within_task  # Default: within_task
# Options:
#   - within_task: Fast, learn during single execution
#   - multi_trial: Thorough, restart and retry multiple times
#   - hybrid: Try within_task first, escalate to multi_trial if needed

# Memory size (number of reflections to keep)
REFLEXION_MEMORY_SIZE=10  # Default: 10

# LLM temperature for reflection (higher = more creative)
REFLEXION_TEMPERATURE=0.5  # Default: 0.5
```

### Trigger Configuration

Control when reflections are triggered:

```bash
# Trigger after validation failures (highly recommended)
REFLEXION_TRIGGER_VALIDATION_FAILURE=true  # Default: true

# Trigger after tool execution errors
REFLEXION_TRIGGER_TOOL_ERROR=true  # Default: true

# Trigger after N consecutive mistakes (0 = disabled)
REFLEXION_TRIGGER_CONSECUTIVE_MISTAKES=3  # Default: 3

# Trigger periodic checkpoints every N iterations (0 = disabled)
REFLEXION_TRIGGER_PERIODIC_INTERVAL=5  # Default: 5

# Trigger pre-completion verification (highly recommended)
REFLEXION_TRIGGER_PRE_COMPLETION=true  # Default: true
```

### Multi-Trial Mode

```bash
# Maximum trials to attempt before giving up
REFLEXION_MAX_TRIALS=5  # Default: 5
```

### Repository-Level Learning

Enable cross-issue learning:

```bash
# Save reflections for future issues in same repository
REFLEXION_PERSIST_ACROSS_ISSUES=false  # Default: false

# Cache directory
REFLEXION_REPO_CACHE_DIR=.tarsis/reflections  # Default: .tarsis/reflections
```

---

## Execution Modes

### Within-Task Mode (Default)

**How it works**: Agent reflects during a single task execution. Reflections improve subsequent iterations within the same issue.

**Best for**:
- Most tasks
- Faster execution
- When you want immediate feedback

**Example**:
```
Iteration 1: Modify code
Iteration 2: Validation fails → Reflect
Iteration 3: Fix based on reflection
Iteration 4: Validation passes → Create PR
```

**Configuration**:
```bash
REFLEXION_MODE=within_task
```

### Multi-Trial Mode

**How it works**: Agent attempts the task multiple times with full state resets between trials. Each trial learns from previous trials' reflections.

**Best for**:
- Complex tasks with many moving parts
- When initial approach might be fundamentally flawed
- Research/experimentation

**Example**:
```
Trial 1: Try approach A → Fails → Reflect on why A failed
Trial 2: Try completely different approach B (learned from trial 1) → Succeeds
```

**Configuration**:
```bash
REFLEXION_MODE=multi_trial
REFLEXION_MAX_TRIALS=5
```

### Hybrid Mode (Recommended for Production)

**How it works**: Starts with within-task mode. If task fails, escalates to multi-trial mode for a fresh attempt.

**Best for**:
- Production environments
- Unknown task complexity
- Best of both worlds

**Example**:
```
Within-task: Iterations 1-10 → Fails
Multi-trial: Trial 2 with fresh state → Succeeds
```

**Configuration**:
```bash
REFLEXION_MODE=hybrid
```

---

## Reflection Triggers

### 1. Validation Failure

**When**: Tests, linting, or static analysis fail

**What it learns**:
- Which code changes caused failures
- Patterns in test failures
- How to fix specific error types

**Example Reflection**:
> "Validation failed because my import statement was incorrect. I wrote `from utils import helper` but the actual path is `from src.utils.helper import Helper`. Next time, I should verify import paths by reading the directory structure first."

### 2. Tool Execution Errors

**When**: Tools like `modify_file`, `commit_changes`, etc. fail

**What it learns**:
- Correct tool usage patterns
- File/branch existence checks
- Tool prerequisites

**Example Reflection**:
> "The `modify_file` tool failed because the branch doesn't exist yet. I tried to modify a file before creating the branch. Next time: 1) Create branch first, 2) Then modify files."

### 3. Consecutive Mistakes

**When**: Agent makes N mistakes in a row (default: 3)

**What it learns**:
- Fundamental misunderstandings
- Need for strategy change
- Missing context

**Example Reflection**:
> "I've made 3 consecutive mistakes trying to import from `config.py`. The pattern shows I'm misunderstanding the project structure. I should use `discover_relevant_files` to find the actual config module location before attempting imports."

### 4. Periodic Checkpoints

**When**: Every N iterations (default: 5)

**What it learns**:
- Progress assessment
- Strategy effectiveness
- Missing steps

**Example Reflection**:
> "After 5 iterations, I've modified the right files but haven't run validation yet. I should validate my changes before proceeding further to catch errors early."

### 5. Pre-Completion Verification

**When**: Before agent calls `attempt_completion` to mark task complete

**What it learns**:
- Missing requirements or deliverables
- Incomplete implementations
- Omitted files or tests
- Verification against original task

**Example Reflection**:
> "INCOMPLETE: The task requires creating TWO files: calculator.py AND test_calculator.py. I have only created calculator.py. The test file test_calculator.py is MISSING and must be created before completion. I need to: 1) Create test_calculator.py with pytest function-based tests, 2) Run validation, 3) Then attempt completion."

**Why this is critical**:
This trigger catches **omissions** (missing requirements) rather than **failures** (errors). Without it, the agent might complete tasks that appear successful but are actually incomplete.

---

## Repository-Level Learning

Enable Tarsis to learn from past issues in the same repository.

### Setup

```bash
# Enable repository-level learning
REFLEXION_PERSIST_ACROSS_ISSUES=true

# Set cache directory
REFLEXION_REPO_CACHE_DIR=.tarsis/reflections
```

### How It Works

1. **Issue #1**: Agent encounters validation error in `auth.py` → Reflects and learns
2. **Save**: Reflection saved to `.tarsis/reflections/{owner}/{repo}/issue_1.json`
3. **Issue #2**: Agent loads past reflections from Issue #1
4. **Apply**: Uses lessons learned to avoid same mistake

### Cache Structure

```
.tarsis/reflections/
└── {repo_owner}/
    └── {repo_name}/
        ├── issue_123.json
        ├── issue_124.json
        └── issue_125.json
```

### Cache Management

- **Automatic**: Reflections older than 30 days are auto-loaded
- **Cleanup**: Files older than 90 days are auto-deleted
- **Similarity**: Most relevant reflections are prioritized

---

## Monitoring and Metrics

### Logs

Watch for reflection events in logs:

```
Reflexion framework initialized (mode: hybrid)
Reflection triggered: validation_failure
Insight: Tests failed because I didn't handle null inputs...
Memory: 3/10
Success on trial 2!
```

### Metrics

Access metrics programmatically:

```python
from tarsis.observability import get_metrics

metrics = get_metrics()
summary = metrics.get_formatted_summary()
print(summary)
```

Output:
```
Reflexion Metrics Summary
==================================================

Triggers:
  - validation_failure: 5
  - tool_error: 2
  - periodic: 1
  Total: 8

Multi-Trial Performance:
  - Avg trials to success: 1.8
  - Success rate: 90.0%
  - Total trials: 10

Memory Usage:
  - Avg memory size: 4.2
  - Max memory size: 8

Learning:
  - Reflections generated: 15
  - Reflections applied: 12
  - Cross-issue learning hits: 3
  - Application rate: 80.0%
```

---

## Best Practices

### 1. Enable Validation Trigger

**Always keep this enabled:**
```bash
REFLEXION_TRIGGER_VALIDATION_FAILURE=true
```

This is the most valuable trigger - it catches code quality issues early.

### 2. Start with Within-Task Mode

For most use cases, start with `within_task` mode:
- Faster
- Less resource intensive
- Sufficient for 80% of tasks

Upgrade to `hybrid` or `multi_trial` for complex tasks.

### 3. Use Repository Learning for Long-Term Projects

If working on the same repository over time:
```bash
REFLEXION_PERSIST_ACROSS_ISSUES=true
```

The agent will get smarter with each issue.

### 4. Monitor Reflection Quality

Check PR descriptions to see what the agent learned. If reflections are too generic or unhelpful, consider:
- Increasing `REFLEXION_TEMPERATURE` for more creative reflections
- Decreasing `REFLEXION_MEMORY_SIZE` to focus on recent learnings

### 5. Balance Memory Size

- **Small** (3-5): Focused on recent failures, less context noise
- **Medium** (8-12): Balanced history, good for most tasks
- **Large** (15-20): Long-term patterns, but may exceed context limits

---

## Troubleshooting

### Reflections Not Triggering

**Symptoms**: No `Reflection triggered` logs

**Possible Causes**:
1. Reflexion disabled: Check `REFLEXION_ENABLED=true`
2. No failures occurring: Agent succeeding on first try
3. Triggers disabled: Check trigger configuration

**Solution**:
```bash
# Verify settings
REFLEXION_ENABLED=true
REFLEXION_TRIGGER_VALIDATION_FAILURE=true
REFLEXION_TRIGGER_TOOL_ERROR=true
```

### Generic/Unhelpful Reflections

**Symptoms**: Reflections like "I should be more careful"

**Possible Causes**:
- Low temperature (too conservative)
- Insufficient context in prompts

**Solution**:
```bash
# Increase creativity
REFLEXION_TEMPERATURE=0.7  # Try 0.5-0.8 range
```

### Memory Overflow

**Symptoms**: Context length errors

**Possible Causes**:
- Memory size too large
- Many long reflections

**Solution**:
```bash
# Reduce memory size
REFLEXION_MEMORY_SIZE=5  # Reduce from 10 to 5
```

### Multi-Trial Taking Too Long

**Symptoms**: Tasks timing out in multi-trial mode

**Solution**:
```bash
# Reduce max trials
REFLEXION_MAX_TRIALS=3  # Reduce from 5 to 3

# Or switch to hybrid mode
REFLEXION_MODE=hybrid
```

### Repository Cache Issues

**Symptoms**: Old reflections not loading

**Possible Causes**:
- Cache directory doesn't exist
- File permissions
- Files older than 30 days

**Solution**:
```bash
# Verify cache directory exists
mkdir -p .tarsis/reflections

# Check permissions
chmod -R u+rw .tarsis/reflections
```

---

## Advanced Usage

### Custom Reflection Intervals

Fine-tune when reflections occur:

```bash
# Reflect only on validation (disable others)
REFLEXION_TRIGGER_VALIDATION_FAILURE=true
REFLEXION_TRIGGER_TOOL_ERROR=false
REFLEXION_TRIGGER_CONSECUTIVE_MISTAKES=0  # 0 = disabled
REFLEXION_TRIGGER_PERIODIC_INTERVAL=0     # 0 = disabled
```

### High-Stakes Tasks

For critical tasks, use strict multi-trial:

```bash
REFLEXION_MODE=multi_trial
REFLEXION_MAX_TRIALS=10  # More attempts
REFLEXION_MEMORY_SIZE=15  # Larger memory
```

### Rapid Prototyping

For quick experimentation:

```bash
REFLEXION_MODE=within_task
REFLEXION_MEMORY_SIZE=5  # Small memory
REFLEXION_TRIGGER_PERIODIC_INTERVAL=0  # No periodic checks
```

---

For more details on the overall system, see the [Architecture Guide](architecture.md).
