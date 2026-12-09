# T23: v0.4.0 Mega-Package A — Project Config, Real CLI `preflight`, MCP `tool_find_lr`, and `DATA003`

## Goal
Deliver four high-leverage v0.4.0 upgrades in one cohesive PR: (1) project-level `[tool.dlpreflight]` / `dlpreflight.toml` configuration, (2) real executable `dlpreflight preflight <target>` CLI command via a shared factory loader, (3) MCP `tool_find_lr` closing the `audit -> preflight -> doctor` agent loop, and (4) `DATA003` image mode/channel & extreme resolution outlier detection wired into the audit registry.

## Allowed Files
- `src/dlpreflight/config.py`
- `src/dlpreflight/preflight/loader.py`
- `src/dlpreflight/audit/image_stats_rules.py`
- `src/dlpreflight/audit/__init__.py`
- `src/dlpreflight/cli.py`
- `src/dlpreflight/mcp_server.py`
- `tests/test_config.py`
- `tests/test_audit_data003.py`
- `tests/test_render_and_cli.py`
- `tests/test_mcp_server.py`

## Dependencies & Constraints
- Keep `src/dlpreflight/core/` (`report.py`, `rule.py`, `runner.py`, `render.py`) completely untouched.
- Keep `import dlpreflight` free of eager `torch`, `PIL`, or `mcp` imports.
- Python 3.10 compatibility is mandatory (CI tests Python 3.10, 3.11, 3.12): `tomllib` is stdlib only in Python >= 3.11, so `src/dlpreflight/config.py` MUST use `tomllib` when available and fall back to a compact pure-stdlib TOML parser on Python 3.10 (zero new external dependencies).
- Keep every new/modified module flat, readable, and `<= 200` lines.
- All `pytest` tests must be deterministic, offline, and CPU-only (`pytest.importorskip("torch")` where PyTorch is required).

## Part 1: Project Configuration (`src/dlpreflight/config.py`)

### Exact Public Interface
```python
@dataclass(frozen=True, slots=True)
class DLPreflightConfig:
    include: tuple[str, ...] | None = None
    exclude: tuple[str, ...] | None = None
    fail_fast: bool = False
    max_evidence: int = 20
    source: Path | None = None


def load_config(start_dir: str | Path | None = None) -> DLPreflightConfig: ...
```

### Behavior & Edge Cases
- Search `start_dir` (default `Path.cwd()`) and its parent directories up to filesystem root:
  1. If `dlpreflight.toml` exists in a directory, load its top-level keys (`include`, `exclude`, `fail_fast`, `max_evidence`; also accept a `[dlpreflight]` table if present).
  2. Otherwise if `pyproject.toml` exists in that directory and contains a `[tool.dlpreflight]` table, load from `[tool.dlpreflight]`.
  3. Stop at the nearest matching directory; if none found, return default `DLPreflightConfig()`.
- Single-point validation:
  - `include` / `exclude`: must be `None` or a list/tuple of non-empty strings (normalize to `tuple[str, ...]`).
  - `fail_fast`: must be `bool`.
  - `max_evidence`: must be non-negative `int` (not `bool`).
  - Raise `ValueError` on invalid config values or malformed TOML.
- Python 3.10 stdlib fallback parser: support comments (`#`), `[section]` / `[tool.dlpreflight]` headers, string values (`"..."` / `'...'`), booleans (`true`/`false`), integers/floats, and string lists (`["DATA001", "DATA002"]`, including multi-line lists).

## Part 2: Shared Factory Loader (`src/dlpreflight/preflight/loader.py`) & Real CLI `preflight`

### Exact Public Interface
In `src/dlpreflight/preflight/loader.py`:
```python
@dataclass(frozen=True, slots=True)
class PreflightBundle:
    model: Any
    dataloader: Any
    loss_fn: Any
    device: str | None = None
    max_evidence: int | None = None
    batch_unpacker: Callable[[Any], tuple[Any, Any]] | None = None


def load_preflight_bundle(target: str) -> PreflightBundle: ...
```
- Extract the existing `target` (`"path/to/file.py:factory"` or `"pkg.mod:factory"`) loading and bundle unpacking logic from `src/dlpreflight/mcp_server.py` into `load_preflight_bundle(target)` without changing any exception types (`ValueError`, `FileNotFoundError`, `TypeError`, `ImportError`) or Windows drive-letter `rsplit(":", 1)` behavior. Do not permanently mutate `sys.path`.

In `src/dlpreflight/cli.py`:
- Update `audit` command to load project config via `load_config(Path(path) if Path(path).is_dir() else Path.cwd())` and apply `config.include`, `config.exclude`, `config.fail_fast` when the corresponding CLI flags are not explicitly passed (CLI flags always take precedence).
- Upgrade `preflight` command signature:
  - `target: str | None = typer.Argument(None, help="Optional 'file.py:factory' or 'pkg.mod:factory' target.")`
  - Add options: `--device` (`str | None = None`), `--format` (`"terminal"` or `"json"`), `--html` (`str | None = None`), `--include` (`list[str]`), `--exclude` (`list[str]`), `--fail-fast` (`bool = False`).
  - **Backward compatibility**: when `target is None`, keep printing the concise Python API usage guide mentioning `dlpreflight.preflight(model, train_loader, loss_fn)` (and also mention `dlpreflight preflight file.py:factory`) and exit with code `0`.
  - When `target` is provided: load config (`load_config()`), load bundle via `load_preflight_bundle(target)`, run `dlpreflight.preflight.preflight(...)`, optionally write HTML report, render terminal or JSON, and exit with `report.exit_code` (or print clean error to stderr and exit with code `2` on `FileNotFoundError`, `ValueError`, `TypeError`, `ImportError`, `OSError`).

## Part 3: MCP `tool_find_lr` (`src/dlpreflight/mcp_server.py`)

### Exact Public Interface
```python
def tool_find_lr(
    target: str,
    *,
    min_lr: float = 1e-6,
    max_lr: float = 1.0,
    num_steps: int = 30,
    smooth_beta: float = 0.05,
    diverge_factor: float = 4.0,
    device: str | None = None,
) -> dict[str, Any]: ...
```
- Reuse `load_preflight_bundle(target)` for both `tool_run_preflight` and `tool_find_lr`.
- Lazily import `find_lr` from `dlpreflight.doctor`, run it with `device=device if device is not None else bundle.device` and `batch_unpacker=bundle.batch_unpacker`, and return a JSON-serializable dict:
  `{"scope": "doctor", "suggested_lr": ..., "min_loss_lr": ..., "min_loss": ..., "lrs": list(result.lrs), "losses": list(result.losses), "finding": result.finding.to_dict()}`.
- Register `tool_find_lr` in `build_mcp_server()` in order:
  `[tool_audit_dataset, tool_run_preflight, tool_find_lr, tool_list_rules]`.

## Part 4: `DATA003` — Image Mode/Channel & Extreme Resolution Outliers (`src/dlpreflight/audit/image_stats_rules.py`)

### Exact Public Interface
```python
def check_image_consistency(
    ctx: AuditContext,
    *,
    max_aspect_ratio: float = 5.0,
    min_side: int = 16,
) -> list[Finding]: ...

DATA003_RULE = RuleSpec(
    code="DATA003",
    name="image-consistency",
    scope="audit",
    description="Detect mixed image color modes/channels and extreme resolution or aspect-ratio outliers.",
    fn=check_image_consistency,
)
```

### Behavior & Edge Cases
- Validate `max_aspect_ratio` (finite float/int `> 1.0`, not `bool`) and `min_side` (`int >= 1`, not `bool`) once at entrypoint.
- Collect `records = ctx.iter_records()`.
  - If `not records`: return 1 `Finding(code="DATA003", severity=Severity.INFO, title="No image files found", ..., evidence={"scanned_count": 0})`.
- Import `PIL.Image` lazily via `optional_import("PIL.Image", "pip install dlpreflight[vision]")`.
  - If `ImportError`: return 1 `Finding(code="DATA003", severity=Severity.INFO, title="Image consistency check skipped", summary="Pillow is required to inspect image modes and dimensions.", evidence={"scanned_count": len(records), "pillow_available": False}, fix_hint="Install with: pip install dlpreflight[vision]")`.
- Stream images one-by-one using `with image_module.open(record.path) as img:` and read only header metadata (`img.mode`, `img.size`); never decode full pixel arrays into RAM. Catch unreadable/corrupt image errors cleanly and increment `unreadable_count`.
- Track:
  - `mode_counts: dict[str, int]` (sorted keys in `evidence`).
  - `tiny_count` & `tiny_samples` (capped at `ctx.max_evidence`): images where `min(width, height) < min_side`.
  - `extreme_aspect_count` & `extreme_aspect_samples` (capped at `ctx.max_evidence`): images where `max(width, height) / max(min(width, height), 1) > max_aspect_ratio`.
- Severity:
  - If `len(mode_counts) > 1` or `tiny_count > 0` or `extreme_aspect_count > 0`: `Severity.WARN` with actionable `fix_hint`.
  - Else: `Severity.PASS`.
- Wire `DATA003_RULE` into `get_audit_registry()` and `__all__` in `src/dlpreflight/audit/__init__.py` (total 6 built-in audit rules: `DATA001`, `DATA002`, `DATA003`, `DATA004`, `DATA006`, `DATA008`).

## Acceptance Criteria (`pytest`)
1. `tests/test_config.py`:
   - Loads `dlpreflight.toml` over `pyproject.toml` in the same directory; discovers parent `pyproject.toml` `[tool.dlpreflight]`; returns defaults when neither exists.
   - Verifies invalid config values raise `ValueError`.
   - Verifies the Python 3.10 fallback TOML parser directly on comments, `[tool.dlpreflight]`, booleans, ints, and multi-line lists.
2. `tests/test_audit_data003.py`:
   - Uniform `32x32` RGB PNGs -> `Severity.PASS`, `mode_counts == {"RGB": 2}`.
   - Mixed RGB + RGBA (or grayscale `L`) -> `Severity.WARN`, `len(mode_counts) == 2`.
   - Tiny `8x8` image (`min_side=16`) or extreme `100x10` aspect ratio (`max_aspect_ratio=5.0`) -> `Severity.WARN` with capped samples and exact counts.
   - No images -> `Severity.INFO`; Pillow unavailable (monkeypatched) -> `Severity.INFO`; invalid thresholds -> `ValueError`.
3. `tests/test_render_and_cli.py`:
   - Update expected audit rule set to `{"DATA001", "DATA002", "DATA003", "DATA004", "DATA006", "DATA008"}`.
   - `dlpreflight preflight` with no args still exits `0` and mentions `dlpreflight.preflight`.
   - `dlpreflight preflight <script.py:make_bundle> --format json` runs `MODEL001`–`MODEL005` on CPU (`pytest.importorskip("torch")`) and outputs valid JSON with `scope == "preflight"`.
   - `dlpreflight preflight missing.py:fn` exits cleanly with code `2` and no traceback.
   - `dlpreflight audit` honors `dlpreflight.toml` (`exclude = ["DATA004"]`) when CLI flags are omitted, and CLI `--include` overrides config.
4. `tests/test_mcp_server.py`:
   - Update expected audit rule codes to include `DATA003` and `server.tools` to `[tool_audit_dataset, tool_run_preflight, tool_find_lr, tool_list_rules]`.
   - `tool_find_lr(f"{script}:make_bundle", num_steps=6, device="cpu")` (`pytest.importorskip("torch")`) returns `scope == "doctor"`, `suggested_lr`, `lrs`, `losses`, and `finding["code"] == "DOCTOR001"`.
5. `ruff check .` and `pytest` pass with 0 errors and zero eager `torch`/`PIL`/`mcp` imports on `import dlpreflight`.
