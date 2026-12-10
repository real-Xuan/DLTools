# CLI, configuration, and report formats

## Commands

| Command | Purpose |
| --- | --- |
| `dlpreflight --version` | Print the installed version |
| `dlpreflight audit PATH` | Audit a dataset directory or manifest |
| `dlpreflight preflight [TARGET]` | Run model checks in Python or load a factory target |
| `dlpreflight rules [--scope SCOPE]` | List built-in and configured rules |
| `dlpreflight mcp [--transport TRANSPORT]` | Start the MCP server (`stdio` by default) |

`TARGET` is `file.py:factory` or `package.module:factory`. The no-argument
`preflight` command prints guidance for the Python API. A factory must return a
three-item `(model, dataloader, loss_fn)` tuple/list or a dictionary containing
those keys; an optional dictionary may include `device`, `max_evidence`, and
`batch_unpacker`.

## Audit and preflight options

| Option | Commands | Description |
| --- | --- | --- |
| `--format terminal\|json\|sarif\|github` | `audit`, `preflight` | Select stdout output; default is `terminal` |
| `--html PATH` | `audit`, `preflight` | Write an interactive, offline single-file HTML report |
| `--summary-md PATH` | `audit`, `preflight` | Write a GitHub Step Summary Markdown report |
| `--include RULE` | `audit`, `preflight` | Repeat to run only the listed rule codes |
| `--exclude RULE` | `audit`, `preflight` | Repeat to skip rule codes |
| `--fail-fast` | `audit`, `preflight` | Stop after the first error finding |
| `--device DEVICE` | `preflight` | Select the device for checks; overrides a factory device |
| `--scope audit\|preflight\|doctor` | `rules` | Filter the rule listing |
| `--transport TRANSPORT` | `mcp` | Select the MCP transport; default is `stdio` |

`--version` also accepts `-V`. An `ERROR` finding makes audit/preflight return
exit code `1`; usage, unsupported option values, and input/output failures use
exit code `2`.

## Configuration

The nearest `dlpreflight.toml` or `pyproject.toml` is used. At the same
directory, standalone `dlpreflight.toml` wins. Search proceeds upward from the
current directory (audit uses the dataset directory when it is a directory).
Standalone TOML accepts either top-level settings or a `[dlpreflight]` table.

```toml
# dlpreflight.toml
include = ["DATA001", "DATA008"]
exclude = []
fail_fast = false
max_evidence = 20
plugins = []
```

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `include` | list of rule-code strings or unset | unset | Restrict checks to these rules |
| `exclude` | list of rule-code strings or unset | unset | Skip these rules |
| `fail_fast` | boolean | `false` | Stop on first ERROR |
| `max_evidence` | non-negative integer | `20` | Maximum examples to retain in evidence |
| `plugins` | list of plugin specifications | `[]` | Load project-local rule plugins |

The same values may be placed under `[tool.dlpreflight]` in `pyproject.toml`.
CLI `--include`, `--exclude`, and `--fail-fast` values override their project
settings.

## Output formats

- **terminal**: readable console output.
- **json**: complete report as JSON, including `passed`, findings, evidence,
  and fix hints.
- **sarif**: SARIF 2.1.0 results for code-scanning integrations.
- **github**: GitHub Actions workflow annotations.
- **`--html PATH`**: interactive, offline HTML report.
- **`--summary-md PATH`**: concise Markdown summary; use
  `--summary-md "$GITHUB_STEP_SUMMARY"` in GitHub Actions.

For the full set of checks, see [Built-in Rules](rules.md).
