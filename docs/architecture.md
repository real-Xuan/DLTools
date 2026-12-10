# DLPreflight Architecture

This architecture describes the v0.5.0 feature-complete rule and reporting surface.

## 1. Product Positioning

DLPreflight is **Preflight Checks & Diagnostics for Deep Learning** — a zero-lock-in sidecar tool that sits alongside any PyTorch / ML workflow. Instead of replacing training frameworks, DLPreflight catches silent failure modes **before** and **during** GPU runs:

1. **Audit (`DATA001`–`DATA008`)**: Offline dataset checks (corrupt files, cross-split leakage, class imbalance, split/class layout, format/numeric anomalies, tabular quality, feature drift, and LLM JSONL integrity) with zero PyTorch dependency.
2. **Preflight (`MODEL001`–`MODEL007`)**: 10-second pre-training sanity suite (1-batch overfit, initial loss sanity, gradient flow, max safe batch size, DataLoader IO bottleneck, AMP stability, and architecture/DDP readiness).
3. **Doctor (`DOCTOR`)**: Non-invasive training-time helpers (LR range test, NaN/explosion watchdog).
4. **MCP Server**: Exposes `audit`, `preflight`, `find_lr` (`tool_find_lr`), and rule discovery as tools for AI coding agents.

---

## 2. Module Layout

```text
src/dlpreflight/
├── core/
│   ├── report.py     # Severity, Finding, Report (stdlib only)
│   ├── rule.py       # RuleSpec, RuleRegistry (stdlib only)
│   ├── runner.py     # run_rules() sequential executor with timings & fail-fast (stdlib only)
│   ├── render.py     # Rich terminal & interactive offline single-file HTML renderer
│   └── ci_render.py  # SARIF, GitHub Actions, and Markdown renderers (stdlib only)
├── plugins.py        # Entry-point and project-local custom rule loader
├── audit/            # Dataset quality & anti-leakage rules (M1)
├── preflight/        # PyTorch pre-training sanity checks (M2)
├── doctor/           # LR finder & training watchdog (M3)
├── mcp_server.py     # MCP tool bridge (M3)
├── utils/
│   └── optional.py   # Lazy optional dependency loader
└── cli.py            # Typer CLI entrypoint
```

---

## 3. Rule Taxonomy

| Code | Scope | Description | Milestone |
| :--- | :--- | :--- | :--- |
| `DATA001` | `audit` | Corrupt, zero-byte, or unreadable image/data files | M1 (`T01`) |
| `DATA002` | `audit` | Exact (SHA-256) & near-duplicate (dHash) cross-split leakage | M1 (`T02`) |
| `DATA003` | `audit` | Image mode/channel & extreme resolution outliers | M1 (`T23`) |
| `DATA004` | `audit` | Class imbalance ratio, empty classes, singleton classes | M1 (`T03`) |
| `DATA005` | `audit` | Missing holdout splits, class mismatch, and orphan data files | M1 (`T25`) |
| `DATA006` | `audit` | Tabular CSV/NumPy/Parquet NaN/Inf, constant columns, high missingness, and schema drift | M1 (`T19`–`T24`) |
| `DATA007` | `audit` | Streaming numeric train vs. val/test feature distribution drift | M1 (`T24`) |
| `DATA008` | `audit` | LLM SFT/JSONL corrupt lines, empty responses, cross-split prompt leakage, and overlong records | M1 (`T20`–`T22`) |
| `MODEL001` | `preflight` | 1-batch overfit smoke test (verifies model can learn) | M2 |
| `MODEL002` | `preflight` | Initial loss sanity vs. theoretical random baseline ($\ln C$) | M2 |
| `MODEL003` | `preflight` | Gradient flow & dead/frozen parameter check | M2 |
| `MODEL004` | `preflight` | Binary search for max OOM-safe `batch_size` | M2 |
| `MODEL005` | `preflight` | DataLoader IO throughput vs. model step latency | M2 |
| `MODEL006` | `preflight` | AMP (`bf16`/`fp16`) forward and gradient numerical stability | M2 (`T24`) |
| `MODEL007` | `preflight` | BatchNorm batch-size-one, degenerate weights, and DDP unused parameters | M2 (`T25`) |
| `DOCTOR001` | `doctor` | LR Range Test (`find_lr`) | M3 |
| `DOCTOR002` | `doctor` | Non-invasive training-time NaN/Inf layer watchdog (`watch`) | M3 |
| `DOCTOR002` | `doctor` | Non-invasive NaN/explosion layer watchdog (`watch`) | M3 |

---

## 4. Dependency Tiers

- **Core library (`dlpreflight.core`)**: Python >= 3.10 standard library only.
- **Default CLI install (`dlpreflight`)**: `numpy`, `rich`, `typer`.
- **Optional extras**:
  - `dlpreflight[vision]`: `pillow` (image decoding & perceptual hashing)
  - `dlpreflight[torch]`: `torch` (`preflight` & `doctor`)
  - `dlpreflight[mcp]`: `mcp` (Agent/MCP server)
  - `dlpreflight[parquet]`: `pyarrow` (streaming Parquet inspection in `DATA006`/`DATA007`)

  Custom rules are loaded from `dlpreflight.rules` package entry points or project
  configuration (`plugins = ["path/to/rules.py:RULES"]`). CLI reports support
  terminal, JSON, SARIF 2.1.0, GitHub Actions annotations, Markdown summaries, and
  interactive offline HTML.

---

## 5. AI Development Workflow

1. **Architect (Spec Author)**: Produces an atomic spec in `docs/specs/Txx-*.md` specifying exact target files, function signatures, edge cases, and `pytest` acceptance criteria.
2. **GitHub Copilot Cloud Coding Agent (Primary Issue-to-PR Builder & Reviewer)**: Receives an Issue linked to `docs/specs/Txx-*.md`, bootstraps via `.github/workflows/copilot-setup-steps.yml`, implements the module + `pytest` tests within `Allowed Files`, verifies `ruff check .` + `pytest`, and enforces `.github/copilot-instructions.md` during PR review.
3. **Local Gemma via `dsh` (Optional Offline / Quota-Saving Prototype Path)**: Can execute the same atomic `docs/specs/Txx-*.md` specs locally when conserving cloud quota or prototyping offline, before submitting PRs to CI + Copilot Review.
