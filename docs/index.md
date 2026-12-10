# DLPreflight: a pre-flight checklist for deep learning

DLPreflight is a **pre-flight checklist and stethoscope for PyTorch training — a
zero-lock-in sidecar, not a training framework**. It checks data before training,
sanity-checks a model before a long run, and helps diagnose learning-rate and
numerical problems while training.

```mermaid
flowchart LR
    A["audit<br/>data, before training"] --> B["preflight<br/>model, before training"]
    B --> C["doctor<br/>LR & NaN watchdog, during training"]
    C --> D["mcp<br/>Cursor, Claude Code, Copilot"]
```

## What DLPreflight is — and is not

| It is | It is not |
| --- | --- |
| A sidecar that checks datasets, models, and training behavior | A training framework or replacement for your loop |
| A way to catch common silent failures before spending GPU hours | An experiment tracker or model registry |
| A CLI, Python API, and MCP tool bridge | An inference server or UI |

## Get a first result in three steps

Install the base CLI and optional image/PyTorch support:

```bash
pip install "dlpreflight[vision,torch]"
```

Audit your dataset; JSON is useful for scripts and CI:

```bash
dlpreflight audit ./data --format json
```

Run the model checks before the training loop:

```python
import dlpreflight

report = dlpreflight.preflight(model, train_loader, loss_fn)
assert report.passed, report.to_dict()
```

The preflight probes restore model state when they finish. Install `dlpreflight[parquet]`
for Parquet checks or `dlpreflight[mcp]` to connect an MCP client.

## Choose a workflow

- [Audit images, tabular data, or LLM JSONL](guides/dataset-audit.md)
- [Check a PyTorch model before training](guides/model-preflight.md)
- [Find a starting learning rate and watch for NaNs](guides/training-doctor.md)
- [Add CI reports or connect an AI agent through MCP](guides/ci-and-mcp.md)
- [Write a custom rule plugin](plugins.md)
- [Browse the 17 built-in rules](reference/rules.md)
- [Read the CLI and configuration reference](reference/cli-and-config.md)

需要中文？请前往[中文文档](zh/index.md)。
