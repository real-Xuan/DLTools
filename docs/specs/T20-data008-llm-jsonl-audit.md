# T20: `DATA008` — LLM SFT & JSONL Dataset Audit Rule

## Goal
Implement pure-stdlib streaming rule `DATA008` to catch malformed JSONL lines, missing/empty SFT fields, cross-split prompt leakage, and overlong truncation-risk records before LLM fine-tuning.

## Allowed Files
- `src/dlpreflight/audit/jsonl_rules.py`
- `tests/test_audit_data008.py`

## Dependencies & Constraints
- Import `Finding`, `RuleSpec`, `Severity` from `dlpreflight.core`; `AuditContext` from `dlpreflight.audit.context`.
- Pure Python stdlib only (`hashlib`, `json`, `pathlib`) — zero external dependencies.
- Keep `src/dlpreflight/core/` untouched and keep `jsonl_rules.py` concise (`<= 200` lines).
- Stream `.jsonl` files line-by-line (never load entire file content into RAM); store only SHA-256 digests + tiny metadata for cross-split leakage checks.
- Cap all list fields in `evidence` to `ctx.max_evidence` and always include exact counts.
- Validate `max_chars` once at entrypoint (`int >= 1`, not `bool`).

## Exact Public Interface

In `src/dlpreflight/audit/jsonl_rules.py`:
```python
def check_jsonl_dataset(
    ctx: AuditContext,
    *,
    max_chars: int = 32_000,
) -> list[Finding]: ...

DATA008_RULE = RuleSpec(
    code="DATA008",
    name="llm-jsonl-audit",
    scope="audit",
    description="Audit JSONL/SFT datasets for corrupt lines, empty responses, cross-split prompt leakage, and overlong records.",
    fn=check_jsonl_dataset,
)
```

## Behavior & Edge Cases
- Discover `.jsonl` files recursively under `ctx.root` (ignoring hidden files/dirs starting with `.`). Infer split from parent dir (`train`, `val`, `valid` -> `val`, `test`) or filename prefix/stem (`train`, `val`, `valid`, `test`, e.g. `train.jsonl`, `val_sft.jsonl`), normalizing `valid` -> `"val"`, else `"default"`.
- **No `.jsonl` files found**: return 1 `Finding(code="DATA008", severity=Severity.INFO, title="No JSONL files found", ...)` with `evidence={"files_scanned": 0, "records_scanned": 0}`.
- **Per-line validation** (skip blank whitespace-only lines):
  1. `json.loads(line)` fails or result is not a `dict` -> increment `invalid_json_count`.
  2. Supported SFT schemas:
     - **Chat format**: `"messages"` is a non-empty `list` of `dict`s each having string `"role"` and string `"content"`. Extract prompt text from non-assistant messages; flag `empty_response_count` if no assistant message has non-empty stripped content.
     - **Pair format**: prompt key in `("prompt", "instruction", "input")` AND completion key in `("completion", "response", "output")` (both strings). Flag `empty_response_count` if completion is empty/whitespace.
     - **Generic text format**: `"text"` is a non-empty string (valid pretraining JSONL; extract `"text"` as prompt text).
     - Otherwise -> increment `malformed_record_count`.
  3. **Cross-split prompt leakage**: compute SHA-256 of whitespace-normalized prompt text (`" ".join(prompt_text.split())`). If the same digest appears in `>= 2` distinct splits (e.g., `train` and `val`), increment `cross_split_leak_count` and record sample pair up to `ctx.max_evidence`.
  4. **Overlong records**: if total serialized line length (or extracted text length) `> max_chars`, increment `overlong_count`.
- **Severity aggregation**:
  - Any `invalid_json_count > 0`, `malformed_record_count > 0`, `empty_response_count > 0`, or `cross_split_leak_count > 0` -> `Severity.ERROR`.
  - Else if `overlong_count > 0` -> `Severity.WARN`.
  - Else -> `Severity.PASS`.
- `evidence` keys: `files_scanned`, `records_scanned`, `splits`, `invalid_json_count`, `malformed_record_count`, `empty_response_count`, `cross_split_leak_count`, `overlong_count`, `sample_issues` (capped at `ctx.max_evidence`).

## Acceptance Criteria (`pytest`)
In `tests/test_audit_data008.py`:
1. Clean `train.jsonl` and `val.jsonl` in OpenAI `messages` chat format -> `Severity.PASS`.
2. Clean `prompt`/`completion` pair JSONL -> `Severity.PASS`.
3. Corrupt JSON line -> `Severity.ERROR`, `invalid_json_count == 1`.
4. Empty assistant response (`{"role": "assistant", "content": "  "}`) -> `Severity.ERROR`, `empty_response_count == 1`.
5. Identical user prompt appearing in both `train.jsonl` and `val.jsonl` -> `Severity.ERROR`, `cross_split_leak_count >= 1`.
6. Record exceeding `max_chars=100` (with no errors) -> `Severity.WARN`, `overlong_count == 1`.
7. Directory with no `.jsonl` files -> `Severity.INFO`, `files_scanned == 0`.
8. Invalid `max_chars` (`0`, `True`, `-5`) raises `ValueError`.
