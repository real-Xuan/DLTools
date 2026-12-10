# 5 分钟看懂 DLPreflight 能干什么

DLPreflight 是深度学习训练前的**检查清单和训练中的听诊器**：它是一个零锁定的伴生工具，不替换你的 PyTorch 训练框架，也不要求重写训练循环。它能在开训前检查数据和模型，并在训练中辅助定位学习率与数值稳定性问题。

```mermaid
flowchart LR
    A["audit<br/>训练前：数据"] --> B["preflight<br/>训练前：模型"]
    B --> C["doctor<br/>训练中：学习率与 NaN 监控"]
    C --> D["mcp<br/>Cursor、Claude Code、Copilot"]
```

## 它是什么 / 不是什么

| 它是 | 它不是 |
| --- | --- |
| 可并行伴随现有流程运行的数据、模型与训练诊断工具 | 新的训练框架或训练循环 |
| 提前发现常见静默故障的 CLI、Python API 和 MCP 服务 | 实验追踪器、模型仓库或推理服务 |
| 尽量给出结构化证据和可执行修复提示的检查工具 | 替代完整验证、测试或监控的万能保证 |

## 三步快速上手

按需安装 CLI、图像和 PyTorch 支持：

```bash
pip install "dlpreflight[vision,torch]"
```

训练前先检查数据：

```bash
dlpreflight audit ./data --format json
```

在训练循环前检查模型：

```python
import dlpreflight

report = dlpreflight.preflight(model, train_loader, loss_fn)
assert report.passed, report.to_dict()
```

`preflight` 探测结束后会恢复模型状态。检查 Parquet 需安装
`dlpreflight[parquet]`；连接 MCP 客户端需安装 `dlpreflight[mcp]`。

## 按场景开始

- [场景 1：开训前数据集体检](guides/dataset-audit.md)
- [场景 2：PyTorch 模型起飞安检](guides/model-preflight.md)
- [场景 3：训练炸了怎么查](guides/training-doctor.md)
- [场景 4：接入 GitHub CI 与 MCP](guides/ci-and-mcp.md)
- [编写自定义规则插件](plugins.md)
- [17 条内置规则速查](reference/rules.md)

需要英文版？[Switch to English](../index.md)。
