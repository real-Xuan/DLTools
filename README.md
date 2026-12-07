# DLTools

**Preflight checks & runtime diagnostics for deep learning.**  
*Catch dataset leakage, corrupt files, VRAM OOM, and silent training bugs BEFORE you burn GPU hours. Works with any PyTorch workflow & AI coding agents.*

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](https://opensource.org/licenses/MIT)
[![Status](https://img.shields.io/badge/version-0.2.0a0-blue)](https://github.com/real-Xuan/DLTools)

English | [简体中文](README_zh.md)

---

## Why DLTools?

Most failed deep learning runs don't fail with a stack trace — they fail silently:

- A few duplicated images leaked from `train/` into `val/`, inflating validation accuracy.
- A zero-byte image or `NaN` column crashes epoch 12.
- A frozen backbone or detached loss graph burns 6 hours of GPU time without learning anything.
- Picking the wrong `batch_size` triggers OOM mid-run.

**DLTools** is a lightweight, zero-lock-in sidecar (like `ruff` for deep learning) that sits beside your existing PyTorch, HuggingFace, or custom training scripts — no new training framework to learn.

---

## Quickstart Preview

```bash
# Audit a dataset before training (no PyTorch required)
uvx dltools audit ./data --html report.html

# Or install with optional PyTorch / Vision / MCP extras
pip install "dltools[vision,torch]"
```

### 2-Line PyTorch Preflight & Diagnostics

```python
import dltools

# Run 10s preflight checks (OOM-safe batch size, 1-batch overfit, grad flow, IO)
report = dltools.preflight(model, train_loader, loss_fn)
assert report.passed, report.to_json()

# Non-invasive LR range test & NaN watchdog
lr_suggestion = dltools.find_lr(model, train_loader, loss_fn)
with dltools.watch(model):
    train_one_epoch(...)
```

### AI Agent / MCP Integration

```bash
# Expose dataset auditing and rule listing to coding agents over MCP
dltools mcp
```

---

## Built-in Rule Catalog & Roadmap

| Code | Scope | Check | Status |
| :--- | :--- | :--- | :--- |
| `DATA001` | `audit` | Zero-byte, truncated, or unreadable image/data files | M1 (Implemented) |
| `DATA002` | `audit` | Exact (SHA-256) & perceptual (dHash) cross-split leakage | M1 (Implemented) |
| `DATA003` | `audit` | Image mode/channel & resolution outlier detection | M1+ |
| `DATA004` | `audit` | Class imbalance, empty classes & singleton classes | M1 (Implemented) |
| `DATA006` | `audit` | Array/CSV `NaN`, `Inf`, and constant feature columns | M1+ |
| `MODEL001` | `preflight` | 1-batch overfit smoke test | M2 (Implemented) |
| `MODEL002` | `preflight` | Initial loss sanity vs. random baseline ($\ln C$) | M2 (Implemented) |
| `MODEL003` | `preflight` | Gradient flow & dead/frozen parameter detection | M2 (Implemented) |
| `MODEL004` | `preflight` | Binary search for max OOM-safe `batch_size` | M2 (Implemented) |
| `MODEL005` | `preflight` | DataLoader IO throughput vs. forward/backward latency | M2 (Implemented) |
| `DOCTOR001` | `doctor` | Learning rate range test (`find_lr`) | M3 (Implemented) |
| `DOCTOR002` | `doctor` | Real-time layer NaN/explosion watchdog (`watch`) | M3 (Implemented) |
| `dltools mcp` | `mcp` | Dataset auditing and rule listing for coding agents | M3 (Implemented) |

> **Shipped milestones**: M1 dataset auditing, M2 PyTorch preflight checks, and M3 training diagnostics and the optional MCP server are implemented.

---

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

See [docs/architecture.md](docs/architecture.md) for the rule-engine design and [docs/specs/](docs/specs/) for implementation specs.

## License

MIT
