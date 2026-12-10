# T26: Bilingual MkDocs Material Documentation Site (GitHub Pages) + Minor v0.5.0 Polish

## Goal
Build a clear, scenario-driven, bilingual (English + Simplified Chinese) documentation website for **DLPreflight v0.5.0** powered by **MkDocs Material** and automatically deployed to **GitHub Pages** (`https://real-xuan.github.io/DLTools/`).

The primary purpose of this docs site is to make it immediately obvious to any PyTorch algorithm engineer (or AI coding agent user) **what DLPreflight can do, when to use it, and how to plug it into their workflow in under 5 minutes** — organized by real workflows rather than cryptic rule codes.

## Non-Negotiable Constraints
1. **Strict build cleanliness**: `mkdocs build --strict` MUST exit 0 with zero broken internal links, zero missing nav files, and zero warnings.
2. **Accurate grounding**: Every CLI flag, Python API signature, MCP tool name, config option, and rule code (`DATA001`–`DATA008`, `MODEL001`–`MODEL007`, `DOCTOR001`–`DOCTOR002`) MUST match the actual v0.5.0 codebase in `src/dlpreflight/` — never invent flags or capabilities.
3. **Zero external plugin fragility**: Use standard `mkdocs-material` built-in features only (`search` with `en`/`zh`, `navigation.tabs`, `navigation.sections`, `content.code.copy`, `pymdownx.superfences` with Mermaid support, `pymdownx.tabbed`, `admonition`). Do NOT add brittle third-party MkDocs plugins.
4. **Keep core code & tests green**: `ruff check src tests` and `pytest -q` MUST pass with zero errors.

---

## Deliverable 1: `mkdocs.yml` & Optional Docs Extra (`pyproject.toml`)

1. Add `docs = ["mkdocs-material>=9.5"]` to `[project.optional-dependencies]` in `pyproject.toml`.
2. Create `mkdocs.yml` at repository root:
   - `site_name: DLPreflight`
   - `site_url: https://real-xuan.github.io/DLTools/`
   - `repo_url: https://github.com/real-Xuan/DLTools`
   - `repo_name: real-Xuan/DLTools`
   - `edit_uri: edit/master/docs/`
   - `exclude_docs: |` excluding `specs/` so internal task specs in `docs/specs/` are not published as end-user docs or causing strict-mode orphan warnings.
   - `theme: name: material` with light/dark palette toggle, `navigation.tabs`, `navigation.sections`, `navigation.top`, `search.suggest`, `search.highlight`, `content.code.copy`.
   - `plugins`: `search` with `lang: [en, zh]`.
   - `markdown_extensions`: `admonition`, `pymdownx.details`, `pymdownx.superfences` (including Mermaid custom fence), `pymdownx.tabbed` (`alternate_style: true`), `tables`, `toc` (`permalink: true`).
   - Clear top-level `nav` with 4 tabs:
     - **Home**: `index.md`
     - **Guides**:
       - `Dataset Audit (Vision, Tabular, LLM)`: `guides/dataset-audit.md`
       - `PyTorch Model Preflight`: `guides/model-preflight.md`
       - `Training Doctor (LR & Watchdog)`: `guides/training-doctor.md`
       - `CI/CD & AI Agents (MCP)`: `guides/ci-and-mcp.md`
       - `Custom Rule Plugins`: `plugins.md`
     - **Reference**:
       - `Built-in Rules (17)`: `reference/rules.md`
       - `CLI, Config & Formats`: `reference/cli-and-config.md`
       - `Architecture`: `architecture.md`
     - **中文文档**:
       - `5 分钟看懂 DLPreflight`: `zh/index.md`
       - `场景 1：开训前数据集体检`: `zh/guides/dataset-audit.md`
       - `场景 2：PyTorch 模型 10 秒安检`: `zh/guides/model-preflight.md`
       - `场景 3：训练炸了怎么查 (LR & Watchdog)`: `zh/guides/training-doctor.md`
       - `场景 4：接入 GitHub CI 与 MCP`: `zh/guides/ci-and-mcp.md`
       - `编写自定义规则插件`: `zh/plugins.md`
       - `17 条内置规则速查手册`: `zh/reference/rules.md`

---

## Deliverable 2: English Scenario-Driven Documentation (`docs/`)

Create concise, crystal-clear, practical pages with real copy-pasteable commands and Python snippets:
1. `docs/index.md`:
   - Plain-English explanation of **what DLPreflight does** ("a pre-flight checklist and stethoscope for PyTorch training — zero framework lock-in").
   - Mermaid workflow diagram showing the 4 stages: `audit` (before training: data) -> `preflight` (before training: model) -> `doctor` (during training: LR & NaN watchdog) -> `mcp` (for Cursor / Claude Code / Copilot).
   - "What DLPreflight IS vs. IS NOT" comparison table (e.g., sidecar diagnostics vs. training framework / experiment tracker / inference UI).
   - 3-step Quickstart (Install -> Audit -> Preflight) + direct cards/links to the 4 scenario guides + link to `中文文档` (`zh/index.md`).
2. `docs/guides/dataset-audit.md`:
   - Covers all 3 dataset modalities with concrete folder layouts and exact CLI commands:
     - **Vision / Image folders** (`DATA001`, `DATA002`, `DATA003`, `DATA004`, `DATA005`)
     - **Tabular CSV / NumPy / Parquet** (`DATA006`, `DATA007`, installing `dlpreflight[parquet]`)
     - **LLM SFT / JSONL** (`DATA008`: messages/prompt-completion/text schemas, cross-split prompt leakage, empty responses, overlong records)
   - Shows how to inspect JSON, interactive offline HTML (`--html report.html`), and scope specific rules (`--include`/`--exclude`).
3. `docs/guides/model-preflight.md`:
   - 2-line Python integration (`dlpreflight.preflight(model, train_loader, loss_fn)`).
   - Explains what all 7 checks catch (`MODEL001`–`MODEL007`: 1-batch overfit, initial loss vs. ln(C), gradient flow, max safe batch size, DataLoader IO bottleneck, AMP bf16/fp16 overflow, BatchNorm batch-size-1 / degenerate weights / DDP unused params).
   - Custom `batch_unpacker` example for HuggingFace `dict` batches.
   - CLI factory runner example (`dlpreflight preflight train_setup.py:make_bundle --device cpu`).
   - Explains the `preserve_state(model)` zero-state-pollution guarantee.
4. `docs/guides/training-doctor.md`:
   - `dlpreflight.find_lr(...)` (`DOCTOR001`) non-invasive LR range test with example output fields (`suggested_lr`, `min_loss_lr`, `min_loss`).
   - `with dlpreflight.watch(model, max_abs=1e6):` (`DOCTOR002`) pinpointing exact step, phase (`forward`/`backward`), layer name, and magnitude.
5. `docs/guides/ci-and-mcp.md`:
   - Copy-pasteable GitHub Actions YAML running `dlpreflight audit` with `--format sarif` (upload via `github/codeql-action/upload-sarif@v3`), `--format github`, and `--summary-md "$GITHUB_STEP_SUMMARY"`.
   - `dlpreflight.toml` / `[tool.dlpreflight]` configuration reference.
   - Copy-pasteable MCP client JSON for Cursor / Claude Code / VS Code Copilot (`dlpreflight mcp`) + table of all 5 MCP tools (`tool_audit_dataset`, `tool_run_preflight`, `tool_find_lr`, `tool_doctor`, `tool_list_rules`) with example agent prompts.
6. `docs/reference/rules.md`:
   - Complete reference for all **17 built-in rules** (`DATA001`–`DATA008`, `MODEL001`–`MODEL007`, `DOCTOR001`–`DOCTOR002`).
   - For each rule: Scope, Severity triggers (`ERROR`/`WARN`/`INFO`/`PASS`), What bug it catches, Key `evidence` fields, and Recommended fix.
7. `docs/reference/cli-and-config.md`:
   - Complete CLI command & option table (`audit`, `preflight`, `rules`, `mcp`, `--version`), exit codes (`0` pass, `1` errors found, `2` usage/IO error), `dlpreflight.toml` schema, and output formats (`terminal`, `json`, `sarif`, `github`, `--html`, `--summary-md`).

---

## Deliverable 3: Simplified Chinese Documentation (`docs/zh/`)

Write idiomatic, natural Simplified Chinese (not stiff machine translation) tailored to Chinese PyTorch algorithm engineers:
1. `docs/zh/index.md` — **5 分钟看懂 DLPreflight 能干什么**（通俗场景地图 + Mermaid 流程图 + “它是什么 / 不是什么”边界 + 3 步快速上手 + 切回 English 链接）。
2. `docs/zh/guides/dataset-audit.md` — 场景 1：开训前数据集体检（图像分类 / 表格与 Parquet / LLM 微调 JSONL）。
3. `docs/zh/guides/model-preflight.md` — 场景 2：PyTorch 模型 10 秒起飞安检（2 行代码接入、HuggingFace dict `batch_unpacker`、CLI 工厂函数、零状态污染原理）。
4. `docs/zh/guides/training-doctor.md` — 场景 3：训练炸了怎么查（`find_lr` 找学习率 + `watch` 定位首个 NaN/爆炸层）。
5. `docs/zh/guides/ci-and-mcp.md` — 场景 4：接入 GitHub Actions CI（SARIF / Step Summary）与 Cursor / Claude Code MCP。
6. `docs/zh/plugins.md` — 5 分钟编写自定义规则插件（中文版，对齐 `docs/plugins.md`）。
7. `docs/zh/reference/rules.md` — 17 条内置规则完整速查手册（每条写清：抓什么暗雷、触发级别、关键 evidence 字段、怎么修）。

---

## Deliverable 4: GitHub Pages Auto-Deploy Workflow (`.github/workflows/docs.yml`)

Create `.github/workflows/docs.yml`:
- Triggers on `push` to `master` (paths: `docs/**`, `mkdocs.yml`, `.github/workflows/docs.yml`) and `workflow_dispatch`.
- `permissions`: `contents: read`, `pages: write`, `id-token: write`.
- `concurrency`: `group: pages`, `cancel-in-progress: true`.
- Job `build`: checkout, `actions/setup-python@v5` (Python 3.11), `pip install "mkdocs-material>=9.5"`, `mkdocs build --strict`, `actions/configure-pages@v5`, `actions/upload-pages-artifact@v3` (`path: site`).
- Job `deploy`: `needs: build`, `environment: name: github-pages, url: ${{ steps.deployment.outputs.page_url }}`, `actions/deploy-pages@v4`.

---

## Deliverable 5: 3 Minor v0.5.0 Polish Fixes & README Docs Links

1. `src/dlpreflight/core/ci_render.py`: add `"sample_paths"` to the tuple in `_file_path` (`("sample_files", "sample_paths", "corrupted_files", "files")`) so `DATA001` corrupt file findings also populate SARIF `locations` and GitHub annotations `file=`. Add a quick unit test in `tests/test_ci_formats.py`.
2. `docs/architecture.md`: remove the duplicate `DOCTOR002` row in the Rule Taxonomy table.
3. `README.md` & `README_zh.md`:
   - Add a Documentation badge / link to `https://real-xuan.github.io/DLTools/` (and `https://real-xuan.github.io/DLTools/zh/` in `README_zh.md`).
   - Fix `README_zh.md` Quickstart section 2 text from "6 项安检" to "7 项安检".

---

## Acceptance Criteria & Verification Commands
Before opening the PR, verify all of the following pass with zero errors:
```bash
pip install "mkdocs-material>=9.5"
mkdocs build --strict
ruff check src tests
pytest -q
```
