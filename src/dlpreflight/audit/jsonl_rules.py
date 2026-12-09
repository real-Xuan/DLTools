from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from dlpreflight.core import Finding, RuleSpec, Severity

from .context import AuditContext

_SPLITS = {"train": "train", "val": "val", "valid": "val", "test": "test"}


def _jsonl_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for directory, subdirs, names in os.walk(root):
        subdirs[:] = [name for name in subdirs if not name.startswith(".")]
        files.extend(Path(directory) / name for name in names
                     if not name.startswith(".") and Path(name).suffix.lower() == ".jsonl")
    return sorted(files)


def _split_for(path: Path, root: Path) -> str:
    for ancestor in path.relative_to(root).parts[:-1]:
        split = _SPLITS.get(ancestor.lower())
        if split is not None:
            return split
    prefix = path.stem.lower().replace("-", "_").replace(".", "_").split("_", 1)[0]
    return _SPLITS.get(prefix, "default")


def _extract_text(record: dict[str, object]) -> tuple[str, bool] | None:
    messages = record.get("messages")
    if isinstance(messages, list) and messages and all(
        isinstance(message, dict)
        and isinstance(message.get("role"), str)
        and isinstance(message.get("content"), str)
        for message in messages
    ):
        prompts = [message["content"] for message in messages if message["role"] != "assistant"]
        responses = [message["content"] for message in messages if message["role"] == "assistant"]
        return " ".join(prompts), not any(item.strip() for item in responses)

    prompt_key = next(
        (key for key in ("prompt", "instruction", "input") if isinstance(record.get(key), str)),
        None,
    )
    response_key = next(
        (key for key in ("completion", "response", "output") if isinstance(record.get(key), str)),
        None,
    )
    if prompt_key is not None and response_key is not None:
        return record[prompt_key], not record[response_key].strip()
    text = record.get("text")
    return (text, False) if isinstance(text, str) and text.strip() else None


def check_jsonl_dataset(ctx: AuditContext, *, max_chars: int = 32_000) -> list[Finding]:
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be an integer greater than or equal to 1")

    files = _jsonl_files(ctx.root)
    if not files:
        return [
            Finding(
                code="DATA008",
                severity=Severity.INFO,
                title="No JSONL files found",
                summary="No JSONL files were found in the dataset directory.",
                evidence={"files_scanned": 0, "records_scanned": 0},
                fix_hint="Add JSONL dataset files or verify the dataset root.",
            )
        ]

    counts = dict.fromkeys(
        ("invalid_json_count", "malformed_record_count", "empty_response_count",
         "cross_split_leak_count", "overlong_count"), 0)
    splits = {_split_for(path, ctx.root) for path in files}
    prompt_hashes: dict[str, dict[str, tuple[str, int]]] = {}
    leaked_hashes: set[str] = set()
    sample_issues: list[dict[str, object]] = []
    sample_issue_count = 0
    records_scanned = 0

    def add_issue(issue: dict[str, object]) -> None:
        nonlocal sample_issue_count
        sample_issue_count += 1
        if len(sample_issues) < ctx.max_evidence:
            sample_issues.append(issue)

    def add_line_issue(kind: str, path: str, line: int) -> None:
        add_issue({"type": kind, "path": path, "line": line})

    for path in files:
        split = _split_for(path, ctx.root)
        relative_path = path.relative_to(ctx.root).as_posix()
        with path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, 1):
                try:
                    line = raw_line.decode("utf-8")
                    if not line.strip():
                        continue
                    if len(line.rstrip("\r\n")) > max_chars:
                        counts["overlong_count"] += 1
                        add_line_issue("overlong", relative_path, line_number)
                    record = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    records_scanned += 1
                    counts["invalid_json_count"] += 1
                    add_line_issue("invalid_json", relative_path, line_number)
                    continue
                records_scanned += 1
                if not isinstance(record, dict):
                    counts["invalid_json_count"] += 1
                    add_line_issue("invalid_json", relative_path, line_number)
                    continue

                extracted = _extract_text(record)
                if extracted is None:
                    counts["malformed_record_count"] += 1
                    add_line_issue("malformed_record", relative_path, line_number)
                    continue
                prompt, empty_response = extracted
                if empty_response:
                    counts["empty_response_count"] += 1
                    add_line_issue("empty_response", relative_path, line_number)

                normalized_prompt = " ".join(prompt.split())
                if not normalized_prompt:
                    continue
                digest = hashlib.sha256(normalized_prompt.encode("utf-8")).hexdigest()
                prompt_splits = prompt_hashes.setdefault(digest, {})
                if split not in prompt_splits:
                    if prompt_splits and digest not in leaked_hashes:
                        counts["cross_split_leak_count"] += 1
                        leaked_hashes.add(digest)
                        first_split, (first_path, first_line) = next(iter(prompt_splits.items()))
                        add_issue(
                            {
                                "type": "cross_split_prompt_leak",
                                "path_a": first_path,
                                "line_a": first_line,
                                "split_a": first_split,
                                "path_b": relative_path,
                                "line_b": line_number,
                                "split_b": split,
                            }
                        )
                    prompt_splits[split] = (relative_path, line_number)

    if records_scanned == 0:
        severity = Severity.WARN
    else:
        has_errors = any(counts[key] for key in (
            "invalid_json_count", "malformed_record_count",
            "empty_response_count", "cross_split_leak_count",
        ))
        severity = (
            Severity.ERROR if has_errors
            else Severity.WARN if counts["overlong_count"] else Severity.PASS
        )

    evidence = {
        "files_scanned": len(files),
        "records_scanned": records_scanned,
        "splits": sorted(splits)[: ctx.max_evidence],
        "split_count": len(splits),
        **counts,
        "sample_issues": sample_issues,
        "sample_issues_count": sample_issue_count,
    }
    summary = (
        f"Found {len(files)} JSONL file(s) but scanned zero records."
        if records_scanned == 0
        else f"Scanned {records_scanned} records across {len(files)} JSONL file(s); "
        f"found {counts['invalid_json_count']} invalid, "
        f"{counts['malformed_record_count']} malformed, "
        f"{counts['empty_response_count']} empty response(s), "
        f"{counts['cross_split_leak_count']} leaking prompt(s), "
        f"and {counts['overlong_count']} overlong record(s)."
    )
    fix_hint = (
        "Ensure JSONL files contain at least one non-blank record."
        if records_scanned == 0
        else "Correct invalid or malformed records, provide non-empty assistant responses, "
        "remove prompts duplicated across splits, and review overlong records."
    ) if severity in {Severity.ERROR, Severity.WARN} else ""
    return [Finding("DATA008", severity, "LLM JSONL dataset audit",
                    summary, evidence, fix_hint)]


DATA008_RULE = RuleSpec(
    code="DATA008",
    name="llm-jsonl-audit",
    scope="audit",
    description="Audit JSONL/SFT datasets for corrupt lines, empty responses, cross-split prompt "
                "leakage, and overlong records.",
    fn=check_jsonl_dataset,
)
