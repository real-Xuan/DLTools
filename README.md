<!-- mcp-name: io.github.real-Xuan/dlpreflight -->

# DLPreflight

**Preflight checks & runtime diagnostics for deep learning.**
*Catch dataset leakage, corrupt files, VRAM OOM, and silent training bugs BEFORE you burn GPU hours — zero lock-in for any PyTorch workflow, with native MCP support for AI coding agents.*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://opensource.org/licenses/MIT)
[![Version 0.5.0](https://img.shields.io/badge/version-0.5.0-blue)](https://github.com/real-Xuan/DLPreflight)
[![Documentation](https://img.shields.io/badge/docs-online-blue)](https://real-xuan.github.io/DLPreflight/)

English | [简体中文](README_zh.md)

## 30-Second Sabotage Demo

![DLPreflight 30-second sabotage demo terminal output](https://raw.githubusercontent.com/real-Xuan/DLPreflight/master/docs/assets/demo-terminal.svg)

Reproduce all 5 planted bugs locally in one command: `python examples/demo_sabotage.py`

## Why DLPreflight?

Most failed deep learning runs do not crash on step 1 — they **fail silently** hours into GPU training:

| Silent Failure Mode | What Usually Happens | How DLPreflight Stops It in Seconds |
| :--- | :--- | :--- |
| **Train/Val Leakage** | Near-duplicate images leak across splits, inflating validation metrics until production. | `DATA002` hashes every file via streaming SHA-256 + perceptual dHash across splits. |
| **Corrupt / Empty Files** | A 0-byte or truncated image crashes epoch 12 overnight. | `DATA001` verifies every file before training starts, with zero PyTorch dependency. |
| **Broken Model / Frozen Layers** | Detached loss, dead ReLUs, or unused branches burn GPU hours without learning. | `MODEL001`–`MODEL003` run 1-batch overfit, $\ln C$ loss sanity, and gradient flow checks. |
| **Mid-Run OOM & Starved GPU** | Guessing `batch_size` causes OOM; slow DataLoaders leave GPUs idle. | `MODEL004`–`MODEL005` binary-search max safe `batch_size` and measure IO vs. compute ratio. |
| **Unstable LR & Sudden NaNs** | Training diverges to `NaN` with no clue which layer blew up. | `find_lr()` sweeps optimal LR; `with watch(model):` pinpoints the exact layer & phase. |

**Why a sidecar instead of another training framework?**
You never rewrite your training loop or adopt a new `Trainer` abstraction. Like `ruff` for Python, **DLPreflight** runs beside any PyTorch, HuggingFace, or custom script with three hard engineering guarantees:

- **Zero State Pollution**: Every `preflight` and `find_lr` probe runs inside `preserve_state(model)`, restoring weights, per-submodule `train()`/`eval()` modes, `.grad`, and Python/NumPy/PyTorch/CUDA RNG states on exit.
- **Zero-Dependency Core & Lazy Extras**: `dlpreflight.core` uses Python stdlib only; `import dlpreflight` never imports `torch`, `PIL`, `mcp`, or `pyarrow` until you call a feature that needs them.
- **Streaming & Bounded Memory**: Dataset checks stream files in 64 KiB chunks and cap `evidence` payloads so large datasets never blow up RAM or JSON reports.

## Installation

Install from PyPI with only the extras you need:

```bash
# Core CLI + dataset auditing (no PyTorch required)
pip install dlpreflight

# Add image decoding / perceptual dHash (Pillow)
pip install "dlpreflight[vision]"

# Add PyTorch preflight & training doctor
pip install "dlpreflight[torch]"

# Add streaming Parquet inspection
pip install "dlpreflight[parquet]"

# Everything (Vision + PyTorch + MCP server + Parquet)
pip install "dlpreflight[all]"
```

## Quickstart

### 1. Audit a Dataset Before Training (CLI, No PyTorch Needed)

DLPreflight automatically recognizes standard split/class directory layouts (`train/`, `val/` or `valid/`, `test/`):

```text
data/
├── train/
│   ├── cat/  (001.jpg, ...)
│   └── dog/  (002.jpg, ...)
└── val/
    ├── cat/  (003.jpg, ...)
    └── dog/  (004.jpg, ...)
```

Run a full audit from the terminal, export an interactive offline HTML report, or use native CI formats:

```bash
# Rich terminal report + standalone single-file HTML report
dlpreflight audit ./data --html report.html

# CI-friendly JSON output (exits 0 on PASS, 1 on ERROR)
dlpreflight audit ./data --format json --fail-fast
dlpreflight audit ./data --format sarif
dlpreflight audit ./data --format github --summary-md "$GITHUB_STEP_SUMMARY"

# Run or skip specific rules
dlpreflight audit ./data --include DATA001 --include DATA002
dlpreflight audit ./data --exclude DATA004

# List all registered rules across audit / preflight / doctor
dlpreflight rules
dlpreflight rules --scope preflight
```

Project settings can go in `dlpreflight.toml` or `pyproject.toml` under
`[tool.dlpreflight]`:

```toml
[tool.dlpreflight]
include = ["DATA001", "DATA006", "DATA007"]
max_evidence = 10
fail_fast = false
plugins = ["./checks/custom_rules.py:RULES"]
```

`DATA006` also inspects Parquet files when installed with `dlpreflight[parquet]`.
Custom rules can also be installed through the `dlpreflight.rules` package
entry-point group. See the [five-minute plugin guide](docs/plugins.md).

### 2. Run 10-Second PyTorch Preflight Checks (2 Lines)

Drop `dlpreflight.preflight()` right before your training loop. Your model weights, `train()`/`eval()` modes, gradients, and RNG state remain untouched afterward:

```python
import dlpreflight
from dlpreflight.core.render import render_terminal, write_html_report

report = dlpreflight.preflight(model, train_loader, loss_fn)
render_terminal(report)
write_html_report(report, "preflight-report.html")

assert report.passed, report.to_json()
```

The same check can be launched from a factory on the command line:
`dlpreflight preflight file.py:factory`.

Need only specific checks or custom batch unpacking (e.g. HuggingFace `dict` batches)?

```python
report = dlpreflight.preflight(
    model,
    train_loader,
    loss_fn,
    include={"MODEL001", "MODEL003", "MODEL004"},
    batch_unpacker=lambda batch: (batch["input_ids"], batch["labels"]),
    fail_fast=True,
)
```

### 3. Training Doctor: LR Range Test & Real-Time Layer Watchdog

```python
import dlpreflight

# 1) Non-invasive LR range test (model & RNG restored automatically)
lr_res = dlpreflight.find_lr(model, train_loader, loss_fn, min_lr=1e-6, max_lr=1.0)
print("Suggested LR:", lr_res.suggested_lr)

# 2) Pinpoint the exact layer where NaN / Inf / explosion first appears
with dlpreflight.watch(model, max_abs=1e6, raise_on_error=False) as wd:
    for x, y in train_loader:
        loss = loss_fn(model(x), y)
        loss.backward()

if not wd.to_report().passed:
    print(wd.to_report().to_json())  # exact step, phase, layer name & max_abs
```

### 4. Native AI Coding Agent Integration (MCP Server)

Expose DLPreflight dataset auditing and rule discovery directly to Cursor, Claude Code, Copilot, or any MCP-compatible agent:

```bash
dlpreflight mcp
```

MCP tools include `tool_audit_dataset`, `tool_list_rules`, `tool_run_preflight`,
`tool_find_lr`, and `tool_doctor`.

Example MCP client configuration (`stdio`):

```json
{
  "mcpServers": {
    "dlpreflight": {
      "command": "dlpreflight",
      "args": ["mcp"]
    }
  }
}
```

## Built-in Rule Catalog

Version 0.5.0 includes 17 built-in diagnostics across dataset audit, model
preflight, and training doctor workflows.

| Code | Scope | What It Checks | Status |
| :--- | :--- | :--- | :--- |
| `DATA001` | `audit` | Zero-byte, truncated, or unreadable image/data files (Pillow + magic-byte fallback) | Implemented |
| `DATA002` | `audit` | Exact (SHA-256) & perceptual (64-bit dHash) cross-split leakage | Implemented |
| `DATA003` | `audit` | Image mode/channel & extreme resolution outliers | Implemented |
| `DATA004` | `audit` | Severe class imbalance ratio, empty class folders & singleton classes | Implemented |
| `DATA005` | `audit` | Missing holdout split, cross-split class mismatch, and orphan files | Implemented |
| `DATA006` | `audit` | CSV/NumPy/Parquet NaN/Inf, constant columns, high missingness, and schema drift | Implemented |
| `DATA007` | `audit` | Train vs. val/test numeric feature distribution drift | Implemented |
| `DATA008` | `audit` | LLM SFT/JSONL corrupt lines, empty responses, cross-split prompt leakage, and overlong records | Implemented |
| `MODEL001` | `preflight` | 1-batch overfit smoke test (verifies the model can actually learn) | Implemented |
| `MODEL002` | `preflight` | Initial loss finiteness & sanity vs. random classification baseline ($\ln C$) | Implemented |
| `MODEL003` | `preflight` | Gradient flow: `NaN`/`Inf`, disconnected (`grad is None`), dead & exploding params | Implemented |
| `MODEL004` | `preflight` | Exponential growth + binary search for max OOM-safe `batch_size` | Implemented |
| `MODEL005` | `preflight` | DataLoader IO latency vs. forward/backward compute time ratio | Implemented |
| `MODEL006` | `preflight` | AMP (`bf16`/`fp16`) forward and gradient numerical stability | Implemented |
| `MODEL007` | `preflight` | BatchNorm batch-size-one, degenerate weights, and DDP unused parameters | Implemented |
| `DOCTOR001` | `doctor` | Non-invasive exponential learning rate range test (`find_lr`) | Implemented |
| `DOCTOR002` | `doctor` | Real-time forward/backward layer `NaN`/`Inf`/explosion watchdog (`watch`) | Implemented |

## Development

```bash
git clone https://github.com/real-Xuan/DLPreflight.git
cd DLPreflight
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1"
pip install -e ".[dev,vision]"
ruff check .
pytest
```

See [docs/architecture.md](docs/architecture.md) for the rule-engine design and [docs/specs/](docs/specs/) for atomic task specifications.

## License

MIT
