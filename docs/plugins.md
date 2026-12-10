# Write a Custom Rule in 5 Minutes

DLPreflight rules use the same `RuleSpec` contract as built-ins: a code, name,
scope (`audit`, `preflight`, or `doctor`), description, and check function that
returns a list of `Finding` objects.

## 1. Write a rule

Create `my_checks.py`:

```python
from dlpreflight.core import Finding, RuleSpec, Severity


def check_dataset(context):
    return [
        Finding(
            code="CUSTOM001",
            severity=Severity.INFO,
            title="Custom check ran",
            summary=f"Inspected {context.root}.",
            evidence={"root": str(context.root)},
            fix_hint="",
        )
    ]


RULES = [
    RuleSpec(
        code="CUSTOM001",
        name="custom-dataset-check",
        scope="audit",
        description="Example project-specific dataset check.",
        fn=check_dataset,
    )
]
```

The check receives the scope's normal context. Keep audit checks streaming and
bound any example paths placed in `evidence`.

## 2. Load it from project configuration

Add a plugin spec to `dlpreflight.toml` (or `[tool.dlpreflight]` in
`pyproject.toml`):

```toml
plugins = ["./my_checks.py:RULES"]
```

File paths resolve relative to the configuration file. A spec can point to one
`RuleSpec`, an iterable of rules, or a zero-argument factory returning either.
Use `dlpreflight rules --scope audit` to confirm that the rule is discovered.
Explicit plugin errors and duplicate built-in codes fail with a clear error.

## 3. Package a reusable plugin

Install the package in the project environment and declare its entry point:

```toml
[project.entry-points."dlpreflight.rules"]
my_checks = "my_plugin.rules:RULES"
```

Installed entry points are discovered automatically. A broken third-party
entry point is skipped with a warning so built-in checks can still run.

Plugins can contribute to dataset audit, model preflight, and doctor registries.
CLI and MCP rule discovery and execution use the configured rules as well.
