# CI/CD and AI coding agents

DLPreflight can emit machine-readable SARIF, GitHub workflow annotations, and a
Markdown step summary. Install the package in the workflow before invoking it.

## GitHub Actions reports

This example preserves the audit exit status while still uploading SARIF when
findings cause the audit step to fail:

```yaml
permissions:
  contents: read
  security-events: write

steps:
  - uses: actions/checkout@v4
  - uses: actions/setup-python@v5
    with:
      python-version: "3.11"
  - run: pip install "dlpreflight[vision]"
  - name: Audit dataset
    id: audit
    continue-on-error: true
    run: |
      set +e
      dlpreflight audit ./data --format sarif > dlpreflight.sarif
      status=$?
      dlpreflight audit ./data --format github
      dlpreflight audit ./data --format terminal --summary-md "$GITHUB_STEP_SUMMARY"
      exit "$status"
  - name: Upload SARIF
    if: always()
    uses: github/codeql-action/upload-sarif@v3
    with:
      sarif_file: dlpreflight.sarif
  - name: Fail if audit found errors
    if: steps.audit.outcome == 'failure'
    run: exit 1
```

`--format sarif` and `--format github` write to stdout. `--summary-md` writes a
GitHub Step Summary-compatible Markdown report; it can be combined with any
valid output format. Exit code `1` means error findings, so the example keeps
the SARIF artifact uploadable while making the job fail after the upload.

## Project configuration

Place shared defaults in `dlpreflight.toml` or in `pyproject.toml` under
`[tool.dlpreflight]`:

```toml
[tool.dlpreflight]
include = ["DATA001", "DATA006", "DATA007"]
exclude = []
fail_fast = false
max_evidence = 10
plugins = ["./checks/custom_rules.py:RULES"]
```

Configuration supports `include`, `exclude`, `fail_fast`, `max_evidence`, and
`plugins`. The nearest project config is loaded; `dlpreflight.toml` takes
precedence over `pyproject.toml` in the same directory. CLI include/exclude and
fail-fast options override configured values.

## Connect an MCP client

Install the optional server dependency and add this stdio server configuration
to an MCP-compatible client such as Cursor, Claude Code, or VS Code Copilot:

```bash
pip install "dlpreflight[mcp]"
```

```json
{
  "mcpServers": {
    "dlpreflight": {
      "command": "dlpreflight",
      "args": ["mcp"]
    }
  }
}
```

| MCP tool | Purpose | Example request to your agent |
| --- | --- | --- |
| `tool_audit_dataset` | Audit a local dataset path | “Audit `./data` and explain any ERROR findings.” |
| `tool_run_preflight` | Run preflight from a factory target | “Run preflight using `train_setup.py:make_bundle`.” |
| `tool_find_lr` | Return LR sweep results for a factory target | “Find a starting learning rate for this setup.” |
| `tool_doctor` | Convenience wrapper around the LR doctor | “Run the learning-rate doctor on `train_setup.py:make_bundle`.” |
| `tool_list_rules` | Discover rules, optionally filtered by scope | “List the audit rules available in this project.” |

The CLI starts the server with `dlpreflight mcp`; stdio is the default transport.
