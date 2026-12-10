# T25: v0.5.0 Feature-Complete Milestone — Plugin System, CI/SARIF Outputs, DATA005 & MODEL007, Interactive HTML, MCP E2E & Release Prep

## Context & Strategic Focus
DLPreflight (`v0.4.0`, commit `57cb39d`) already ships 15 built-in rules (`DATA001`–`DATA004`, `DATA006`–`DATA008`; `MODEL001`–`MODEL006`; `ENV001`–`ENV002`), streaming audit I/O, `dlpreflight.toml` config, `doctor --watch`, and an official MCP server.

This milestone (`v0.5.0`) completes the core feature surface for **PyTorch algorithm engineers and AI Coding Agent (MCP) workflows** before real-world field testing toward `v1.0.0`.

## Non-Negotiable Architecture Guardrails
1. **Pure stdlib core**: `src/dlpreflight/core/` (`report.py`, `rule.py`, `runner.py`, `render.py`, and new `ci_render.py`) MUST use **Python standard library only** — zero third-party imports (`torch`, `PIL`, `pyarrow`, `rich`, `typer`, `mcp`).
2. **Zero eager optional imports**: `python -c "import dlpreflight"` MUST NEVER eagerly import `torch`, `PIL`, `pyarrow`, `mcp`, `rich`, or `typer`.
3. **Flat, concise modules**: Keep every new or modified module flat and ideally `<= 200` lines (split helpers cleanly if needed).
4. **Zero state pollution**: All preflight rules MUST run inside `preserve_state(ctx.model)` and leave weights, grads, `training` flag, RNG, and device untouched.
5. **Streaming & bounded evidence**: All audit rules MUST stream large files/directories and strictly respect `max_evidence`.
6. **Python 3.10–3.12 & offline CI compatibility**: All tests MUST run fast, deterministically, offline, on CPU-only runners with `pip install -e ".[dev,vision]"` (and gracefully handle optional `torch`/`pyarrow`/`mcp` presence or absence).

---

## Deliverable 1: Custom Rule Plugin System (`src/dlpreflight/plugins.py`)

### Requirements
1. Create `src/dlpreflight/plugins.py` (pure Python stdlib, using `importlib.metadata` and `importlib.util`):
   - Support two plugin discovery mechanisms:
     a. **Installed package entry points**: `importlib.metadata.entry_points(group="dlpreflight.rules")`.
     b. **Project-local / explicit config specs**: `plugins = ["path/to/my_rules.py:RULES", "my_pkg.rules:CUSTOM_RULE"]` in `dlpreflight.toml` or `[tool.dlpreflight]` in `pyproject.toml`.
   - Support loading:
     - A single `RuleSpec` instance.
     - An iterable (list/tuple) of `RuleSpec` instances.
     - A zero-argument callable returning a `RuleSpec` or iterable of `RuleSpec`.
   - For file-path specs (`path/to/file.py:ATTR`), resolve relative paths against the config file directory (or CWD when passed directly), load cleanly via `importlib.util.spec_from_file_location`, and validate every returned object is a `RuleSpec` with valid `domain` (`"audit"`, `"preflight"`, or `"doctor"`), non-empty `code`, `title`, and callable `check`.
   - **Fault isolation**:
     - Broken third-party entry points MUST NOT crash `dlpreflight`; catch exceptions, record a warning/diagnostic helper (or return them in a loader result) so built-in rules still run.
     - Invalid explicitly configured `plugins` entries MUST raise a clear `ValueError` with the offending spec string.
   - **Duplicate rule code protection**: Reject plugins that attempt to overwrite an existing built-in rule code (raise `ValueError` for explicit plugins; skip with diagnostic for entry points).
2. **Config integration (`src/dlpreflight/config.py`)**:
   - Add `plugins: list[str] = field(default_factory=list)` to `DLPreflightConfig` (and support parsing string list `plugins = [...]` in both `tomllib` and Python 3.10 fallback parser).
   - Keep existing config fields and behavior 100% backward compatible.
3. **Registry, API, CLI & MCP wiring**:
   - Update `get_audit_registry(plugins=None)`, `get_preflight_registry(plugins=None)`, and `get_doctor_registry(plugins=None)` (or a shared helper) to register discovered entry-point plugins + any explicit `plugins` specs matching that domain.
   - Ensure `audit_dataset(..., plugins=...)`, `preflight_model(..., plugins=...)`, `dlpreflight audit`, `dlpreflight preflight`, `dlpreflight rules`, and MCP `tool_list_rules` / `tool_audit_dataset` all surface loaded custom plugin rules cleanly (including `source="plugin"` or plugin visibility in `dlpreflight rules`).

---

## Deliverable 2: CI/CD Native Outputs — SARIF 2.1.0 & GitHub Actions (`src/dlpreflight/core/ci_render.py`)

### Requirements
1. Create `src/dlpreflight/core/ci_render.py` (100% pure Python stdlib):
   - `render_sarif(report: Report) -> str`:
     - Emits valid **SARIF 2.1.0** JSON (`"$schema"`, `"version": "2.1.0"`, `"runs"` with `tool.driver.name = "DLPreflight"`, `version = __version__`, `rules` deduplicated from findings, and `results`).
     - Severity mapping: `ERROR -> "error"`, `WARN -> "warning"`, `INFO -> "note"`, `PASS` omitted from `results` (or configurable `include_pass: bool = False`, default `False` so GitHub Code Scanning only flags actionable findings).
     - Extract file path from `finding.evidence` when present (e.g. `path`, `file`, `sample_files[0]`, `corrupted_files[0]`, `files[0]`) into `locations[0].physicalLocation.artifactLocation.uri`; omit `locations` cleanly when no file path applies.
     - Must serialize with `json.dumps(..., allow_nan=False)`.
   - `render_github_annotations(report: Report) -> str`:
     - Emits GitHub Actions workflow commands (`::error title=<CODE>: <TITLE>::<SUMMARY>`, `::warning ...`, `::notice ...`) with proper `%0A`/`%0D`/`%25` escaping and `file=...` parameter when a file path is present.
     - Skips `PASS` findings so CI logs stay clean; outputs a concise summary line at the end.
   - `render_markdown_summary(report: Report) -> str`:
     - Emits a clean GitHub Step Summary Markdown table (status badge/emoji, counts by severity, target, findings table with Rule, Severity, Summary, and Recommendation).
2. **CLI integration (`src/dlpreflight/cli.py`)**:
   - Extend `--format` on `dlpreflight audit` and `dlpreflight preflight` (and `doctor` if applicable) to support: `terminal`, `json`, `sarif`, `github`.
   - Add `--summary-md <path>` option on `audit` and `preflight` that writes `render_markdown_summary(report)` to the given file path (creating parent directories if needed).
   - Export `render_sarif`, `render_github_annotations`, and `render_markdown_summary` from `dlpreflight.core` and top-level `dlpreflight` (lazily or via pure-stdlib `core`).

---

## Deliverable 3: Two Final High-Signal Engineering Rules (`DATA005` & `MODEL007`)

### 3A. `DATA005` — Dataset Layout & Split Consistency (`src/dlpreflight/audit/layout_rules.py`)
Completes `DATA001`–`DATA008` with zero numbering gaps.
- **What it checks** (streaming directory walk, bounded evidence via `max_evidence`):
  1. **Split completeness**: If a dataset root has a `train/` directory (or `train` split) but is missing any validation/test split (`val/`, `valid/`, `validation/`, `test/`), emit `WARN` noting no holdout split was found.
  2. **Cross-split class mismatch**: When `train/` and `val/`/`valid/`/`validation/`/`test/` contain class subdirectories:
     - Classes present in `val`/`test` that are **missing from `train`** (unseen classes at eval time -> crash or silent accuracy drop) -> `ERROR`.
     - Classes present in `train` that are **missing from `val`/`test`** (unevaluated classes) -> `WARN`.
  3. **Orphan / unlabeled files in classified layout**: When a directory contains class subdirectories with data files AND also has stray data files (images/tabular/tensors) sitting directly in the parent/split root alongside class folders -> `WARN` with bounded sample paths.
  4. **Flat / single-file datasets**: If the target is a single file or a flat folder with no split/class subdirectories, return `PASS` cleanly (never false-positive on flat datasets).
- Wire `DATA005` into `get_audit_registry()` (now **8 built-in audit rules**: `DATA001`–`DATA008`).

### 3B. `MODEL007` — PyTorch DDP, Normalization & Weight Initialization Traps (`src/dlpreflight/preflight/arch_rules.py`)
- Runs strictly inside `preserve_state(ctx.model)` with lazy `torch` import.
- **What it checks**:
  1. **BatchNorm + `batch_size == 1` trap**: Inspects `ctx.model.modules()` for `nn.modules.batchnorm._BatchNorm` layers (excluding `InstanceNorm`). If any BatchNorm layer is present and the first tensor input in `ctx.sample_batch` has `dim() >= 2` and `shape[0] == 1` while `ctx.model.training` is True (or would fail in `train()` mode), emit `ERROR` explaining BatchNorm requires `batch_size >= 2` in training mode (or `eval()` / `GroupNorm` / `LayerNorm`).
  2. **All-zero / degenerate trainable weights**: Scans `named_parameters()` where `requires_grad=True` and `ndim >= 2` (weight matrices/kernels, excluding biases and norm weights). If any weight tensor has `numel() > 1` and is identically zero (or constant with zero variance across all elements), emit `WARN` flagging symmetry-breaking / dead-init risk with bounded parameter names.
  3. **DDP unused trainable parameter risk**: Runs a guarded forward + backward pass (reusing existing safe loss extraction patterns, skipping cleanly if batch has no differentiable scalar output) and checks if any `requires_grad=True` parameter received `grad is None`. Emit `WARN` warning that `DistributedDataParallel(..., find_unused_parameters=False)` will raise a runtime error unless unused branches are removed or `find_unused_parameters=True` is set.
  - Note: Keep `MODEL007` focused and complementary to `MODEL002` (gradient flow) — specifically frame DDP `find_unused_parameters` readiness, BatchNorm batch-size-1 crash, and degenerate all-zero weight initialization.
- Wire `MODEL007` into `get_preflight_registry()` (now **7 built-in preflight rules**: `MODEL001`–`MODEL007`, **17 built-in rules total**).

---

## Deliverable 4: Interactive Single-File HTML Report Upgrade (`src/dlpreflight/core/render.py`)

### Requirements
Upgrade `render_html(report: Report) -> str` while staying **100% pure Python stdlib** and **100% offline** (zero CDN links, zero external fonts/JS):
- Interactive severity filter buttons (`ALL`, `ERROR`, `WARN`, `PASS`, `INFO`) with live counts.
- Real-time client-side search box filtering findings by rule code, title, summary, or evidence text.
- Collapsible `<details><summary>Evidence</summary>...</details>` blocks for structured evidence JSON.
- Timing badges showing per-rule execution duration when `report.metadata.get("timings_ms")` is present.
- "Copy JSON" button (using `navigator.clipboard.writeText` with safe fallback) embedding the report JSON safely (escaping `</script>` and HTML entities).
- Strict XSS safety: every user/file/evidence string MUST be escaped via `html.escape` so `<script>` payloads in paths/titles/summaries can never execute.
- Preserve compatibility with all existing HTML tests (`tests/test_html_report.py` or equivalent).

---

## Deliverable 5: Comprehensive Test Suite + MCP Protocol-Level E2E Tests

Add thorough, fast, deterministic, offline CPU-only tests:
1. `tests/test_plugins.py`:
   - Loading single `RuleSpec`, list of `RuleSpec`, and factory callable from a temporary `.py` file via `plugins = ["path:ATTR"]`.
   - Mocking `importlib.metadata.entry_points` for third-party plugin discovery + broken entry point isolation (does not crash built-in rules).
   - Duplicate built-in code rejection.
   - End-to-end execution via `dlpreflight.toml`, `audit_dataset`, `cli.py` (`rules` and `audit`), and MCP `tool_list_rules`.
2. `tests/test_ci_formats.py`:
   - SARIF 2.1.0 schema structure validation (`version == "2.1.0"`, `runs[0].tool.driver`, `results`, `locations`, `allow_nan=False`, PASS exclusion).
   - GitHub Actions annotations escaping (`%0A`, `file=`, `::error`, `::warning`).
   - Markdown step summary formatting & CLI `--format sarif`, `--format github`, `--summary-md <path>`.
3. `tests/test_audit_data005.py`:
   - Missing `val`/`test` split (`WARN`), unseen class in `val` (`ERROR`), missing class in `val` (`WARN`), orphan root files alongside class folders (`WARN`), clean split layout (`PASS`), flat dataset (`PASS`).
4. `tests/test_preflight_model007.py` (skipped cleanly if `torch` not installed):
   - BatchNorm + `batch_size=1` (`ERROR`), BatchNorm + `batch_size=2` (`PASS`), all-zero weight matrix (`WARN`), unused trainable parameter DDP trap (`WARN`), and strict `preserve_state` verification (weights/grads/training mode unchanged).
5. `tests/test_html_report_interactive.py`:
   - Verifies filter controls, search input, `<details>` evidence blocks, timing badges, copy-JSON payload, zero external URLs (`http://`/`https://` script/link tags), and XSS escaping.
6. `tests/test_mcp_e2e.py` (skipped cleanly if `mcp` not installed):
   - Protocol-level verification of the MCP server instance (`create_server()` / registered tool list, schemas, and end-to-end invocation of `tool_list_rules`, `tool_audit_dataset`, `tool_doctor`, and plugin visibility through MCP).

---

## Deliverable 6: Docs, Plugin Authoring Guide, v0.4.0 Doc Nit Fixes & Version Bump to `0.5.0`

1. Create `docs/plugins.md`: concise "Write a Custom Rule in 5 Minutes" guide covering `RuleSpec`, local `dlpreflight.toml` loading, and pip-installable `pyproject.toml` `[project.entry-points."dlpreflight.rules"]` packaging.
2. Fix two minor doc nits from `v0.4.0`:
   - `README.md` & `README_zh.md`: update `pip install "dlpreflight[all]"` comment to mention Parquet (`Vision + PyTorch + MCP server + Parquet`).
   - `AGENTS.md`: fix line 11 finding field list to `(code, severity, title, summary, evidence)`.
3. Bump version consistently to `"0.5.0"` in:
   - `pyproject.toml`
   - `server.json` (both top-level `version` and `packages[0].version`)
   - `src/dlpreflight/__init__.py`
4. Sync `README.md`, `README_zh.md`, `llms.txt`, `AGENTS.md`, and `docs/architecture.md` to reflect:
   - Version `0.5.0`
   - All **17 built-in rules** (`DATA001`–`DATA008`, `MODEL001`–`MODEL007`, `ENV001`–`ENV002`)
   - Custom rule plugins (`dlpreflight.toml` + `entry_points`)
   - CI/CD formats (`--format sarif`, `--format github`, `--summary-md`)
   - Interactive offline HTML reports

---

## Acceptance Criteria & Verification Commands
Before opening the PR, verify all of the following pass with zero errors:
```bash
python -c "import sys, dlpreflight; mods=[m for m in ('torch','PIL','pyarrow','mcp','rich','typer') if m in sys.modules]; assert not mods, mods; print('OK', dlpreflight.__version__)"
ruff check src tests
pytest -q
```
