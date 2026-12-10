# 场景 4：接入 GitHub Actions CI 与 MCP

DLPreflight 支持输出 SARIF、GitHub Actions 注释和 Markdown Step Summary。请先在 workflow 中安装包。

## GitHub Actions 报告

下面的例子会保留 audit 退出状态，同时让 SARIF 在 audit 失败时仍能上传：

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

`--format sarif` 和 `--format github` 写到 stdout；`--summary-md` 生成 GitHub Step Summary Markdown，可以和任一有效格式同时使用。发现 `ERROR` 时退出码为 `1`，示例会先上传 SARIF，再让 workflow 失败。

## 项目配置

可在 `dlpreflight.toml` 或 `pyproject.toml` 的 `[tool.dlpreflight]` 中配置默认值：

```toml
[tool.dlpreflight]
include = ["DATA001", "DATA006", "DATA007"]
exclude = []
fail_fast = false
max_evidence = 10
plugins = ["./checks/custom_rules.py:RULES"]
```

支持 `include`、`exclude`、`fail_fast`、`max_evidence` 和 `plugins`。程序从当前目录向上查找最近配置，同一目录下 `dlpreflight.toml` 优先；命令行的 include/exclude 和 fail-fast 参数会覆盖对应配置。

## 连接 MCP 客户端

安装可选依赖，然后把 stdio 服务配置添加到 Cursor、Claude Code 或 VS Code Copilot 等 MCP 客户端：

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

| MCP 工具 | 用途 | 可以这样问 Agent |
| --- | --- | --- |
| `tool_audit_dataset` | 检查本地数据集路径 | “检查 `./data`，解释所有 ERROR 发现。” |
| `tool_run_preflight` | 用工厂目标运行模型安检 | “用 `train_setup.py:make_bundle` 执行 preflight。” |
| `tool_find_lr` | 对工厂目标执行学习率范围测试 | “为这个训练配置找一个学习率起点。” |
| `tool_doctor` | 学习率 doctor 的便捷入口 | “对 `train_setup.py:make_bundle` 运行训练听诊。” |
| `tool_list_rules` | 按 scope 发现可用规则 | “列出当前项目的数据审计规则。” |

运行 `dlpreflight mcp` 即可启动服务；默认传输方式为 stdio。
