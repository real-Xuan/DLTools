# 5 分钟编写自定义规则插件

自定义规则与内置规则使用相同的 `RuleSpec` 和 `Finding` 契约：每个规则指定 code、name、scope（`audit`、`preflight` 或 `doctor`）、描述和检查函数；检查函数接收对应 scope 的 context，并返回 `Finding` 列表。

## 1. 编写规则

创建 `my_checks.py`：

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

审计规则应逐个流式处理文件，并限制放进 `evidence` 的路径示例数量。

## 2. 从项目配置加载

在 `dlpreflight.toml` 或 `pyproject.toml` 的 `[tool.dlpreflight]` 中添加：

```toml
plugins = ["./my_checks.py:RULES"]
```

文件路径相对于配置文件解析。插件目标可以是一个 `RuleSpec`、规则可迭代对象，或返回上述对象的无参工厂。运行 `dlpreflight rules --scope audit` 确认规则已加载。显式插件错误或与内置规则重复的 code 会报错。

## 3. 发布可复用插件

把插件安装到项目环境，并声明 Python entry point：

```toml
[project.entry-points."dlpreflight.rules"]
my_checks = "my_plugin.rules:RULES"
```

DLPreflight 会自动发现已安装的 entry point。损坏的第三方 entry point 会跳过并给出警告，以便内置规则仍可使用。

插件可以为数据审计、模型 preflight 或 doctor 添加规则。CLI 和 MCP 的规则发现及执行也会使用已配置插件。
