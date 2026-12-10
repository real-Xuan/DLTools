# DLPreflight

**深度学习起飞前安检仪与训练听诊器。**
*在烧显卡前揪出数据泄漏、坏样本、显存 OOM 与模型静默 Bug。零侵入兼容任意 PyTorch 工作流，并原生支持 AI Coding Agent（MCP）。*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://opensource.org/licenses/MIT)
[![Version 0.5.0](https://img.shields.io/badge/version-0.5.0-blue)](https://github.com/real-Xuan/DLPreflight)
[![文档](https://img.shields.io/badge/文档-在线-blue)](https://real-xuan.github.io/DLPreflight/zh/)

[English](README.md) | 简体中文

## 30 秒埋雷演示效果

![DLPreflight 30 秒埋雷演示终端输出](https://raw.githubusercontent.com/real-Xuan/DLPreflight/master/docs/assets/demo-terminal.svg)

一行命令本地复现全部 5 个典型暗雷：`python examples/demo_sabotage.py`

## 为什么需要 DLPreflight？（核心价值）

大多数深度学习训练翻车并不会在第一步报错退出，而是**跑了几小时 GPU 才暴露的“静默失败”**：

| 常见静默翻车 | 传统痛点 | DLPreflight 如何在开训前几秒拦截 |
| :--- | :--- | :--- |
| **跨划分数据泄漏** | 重复或微调过的图片从 `train/` 混进 `val/`，验证集指标虚高。 | `DATA002` 流式计算 SHA-256 + 64 位感知哈希 dHash，精准抓出精确与近似泄漏对。 |
| **损坏 / 空文件** | 一张 0 字节或截断图片，跑到第 12 个 epoch 凌晨崩溃。 | `DATA001` 训练前逐文件扫描校验，无需安装 PyTorch。 |
| **模型断流 / 学不动** | 权重误冻结、Loss 断图、死神经元，白烧显卡一整晚。 | `MODEL001`–`MODEL003` 自动跑 1-batch 过拟合、$\ln C$ 初始 Loss 基线与全参数梯度流检查。 |
| **显存 OOM / GPU 饿死** | `batch_size` 凭感觉填导致中途 OOM，或 DataLoader 太慢拖垮吞吐。 | `MODEL004`–`MODEL005` 二分探测最大安全 `batch_size` 并量化 IO 与计算耗时占比。 |
| **学习率失控 / 突发 NaN** | Loss 突然变 `NaN`，完全不知道哪一层先炸。 | `find_lr()` 零污染探测推荐学习率；`with watch(model):` 精确锁定首个异常层与阶段。 |

**为什么做“伴生工具”而不是又一个训练框架？**
你不需要为了用它重构代码或学习新的 `Trainer` 封装。DLPreflight 就像深度学习领域的 `ruff`，直接挂在你现有的 PyTorch / HuggingFace / 自定义训练脚本旁边，并严守三条工程底线：

- **零状态污染**：所有 `preflight` 与 `find_lr` 探测均在 `preserve_state(model)` 内运行，退出时完整恢复权重、各子模块 `train()`/`eval()` 模式、`.grad` 以及 Python / NumPy / PyTorch / CUDA 随机数状态。
- **核心纯标准库 & 扩展懒加载**：`dlpreflight.core` 零外部依赖；`import dlpreflight` 不会提前加载 `torch`、`PIL`、`mcp` 或 `pyarrow`。
- **流式低内存 & 证据封顶**：数据集体检按 64 KiB 分块读取，所有 `evidence` 样本列表严格封顶，大数据集也不会撑爆内存或 JSON 报告。

## 安装方式

可从 PyPI 按需安装所需扩展：

```bash
# 基础版（CLI + 数据集体检，无需 PyTorch）
pip install dlpreflight

# 开启图像解码与感知哈希（Pillow）
pip install "dlpreflight[vision]"

# 开启 PyTorch 起飞安检与训练听诊
pip install "dlpreflight[torch]"

# 开启 Parquet 流式检查
pip install "dlpreflight[parquet]"

# 全量安装（Vision + PyTorch + MCP Server + Parquet）
pip install "dlpreflight[all]"
```

## 快速上手（怎么用）

### 1. 训练前一键体检数据集（CLI，无需安装 PyTorch）

支持标准划分/类别目录结构（自动识别 `train/`、`val/` 或 `valid/`、`test/`，也支持无划分平铺目录）：

```text
data/
├── train/
│   ├── cat/  (001.jpg, ...)
│   └── dog/  (002.jpg, ...)
└── val/
    ├── cat/  (003.jpg, ...)
    └── dog/  (004.jpg, ...)
```

命令行直接运行体检、导出交互式离线单文件 HTML 报告，或使用 CI 原生格式：

```bash
# 终端高亮表格 + 导出离线单文件 HTML 报告
dlpreflight audit ./data --html report.html

# CI 流水线模式（纯 JSON 输出；通过返回退出码 0，存在 ERROR 返回 1）
dlpreflight audit ./data --format json --fail-fast
dlpreflight audit ./data --format sarif
dlpreflight audit ./data --format github --summary-md summary.md

# 按需指定或排除规则
dlpreflight audit ./data --include DATA001 --include DATA002
dlpreflight audit ./data --exclude DATA004

# 查看所有已注册的内置规则（支持按阶段过滤）
dlpreflight rules
dlpreflight rules --scope preflight
```

项目配置可写入 `dlpreflight.toml`，或写入 `pyproject.toml` 的
`[tool.dlpreflight]` 段：

```toml
[tool.dlpreflight]
include = ["DATA001", "DATA006", "DATA007"]
max_evidence = 10
fail_fast = false
plugins = ["./checks/custom_rules.py:RULES"]
```

安装 `dlpreflight[parquet]` 后，`DATA006` 也会检查 Parquet 文件。
自定义规则也可通过 `dlpreflight.rules` Python 包 entry point 安装，详见
[五分钟插件开发指南](docs/plugins.md)。

### 2. 2 行接入 PyTorch 起飞前安检

在正式训练循环前加上两行代码即可完成 7 项安检，跑完后模型权重、模式与随机数状态丝毫不变：

```python
import dlpreflight
from dlpreflight.core.render import render_terminal, write_html_report

report = dlpreflight.preflight(model, train_loader, loss_fn)
render_terminal(report)
write_html_report(report, "preflight-report.html")

assert report.passed, report.to_json()
```

也可以通过工厂函数从命令行运行：`dlpreflight preflight file.py:factory`。

如果只想跑部分规则，或你的 DataLoader 返回 `dict`（如 HuggingFace 格式），传入 `include` 和 `batch_unpacker` 即可：

```python
report = dlpreflight.preflight(
    model,
    train_loader,
    loss_fn,
    include={"MODEL001", "MODEL003", "MODEL004"},
    batch_unpacker=lambda batch: (batch["input_ids"], batch["labels"]),
    fail_fast=True,
)
```

### 3. 训练期听诊：学习率探测 & 实时层间 NaN 监控

```python
import dlpreflight

# 1) 无污染学习率范围测试（自动恢复模型权重与 RNG）
lr_res = dlpreflight.find_lr(model, train_loader, loss_fn, min_lr=1e-6, max_lr=1.0)
print("推荐初始学习率:", lr_res.suggested_lr)

# 2) 实时挂钩监控前向/反向每一层，退出 with 块自动卸载全部 hook
with dlpreflight.watch(model, max_abs=1e6, raise_on_error=False) as wd:
    for x, y in train_loader:
        loss = loss_fn(model(x), y)
        loss.backward()

if not wd.to_report().passed:
    print(wd.to_report().to_json())  # 精确输出步数、前/反向阶段、异常层名与幅值
```

### 4. 原生 AI Coding Agent / MCP 集成

启动内置 MCP Server，让 Cursor、Claude Code、Copilot 等 Agent 直接调用数据集体检与规则查询工具：

```bash
dlpreflight mcp
```

MCP 工具包括 `tool_audit_dataset`、`tool_list_rules`、`tool_run_preflight`
、`tool_find_lr` 和 `tool_doctor`。

MCP 客户端配置示例（`stdio`）：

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

## 内置规则全景表

0.5.0 版本包含覆盖数据集体检、模型起飞前安检和训练期听诊的 17 项内置诊断。

| 规则编号 | 阶段 | 检查内容 | 状态 |
| :--- | :--- | :--- | :--- |
| `DATA001` | `audit` | 空文件、截断或无法解码的损坏图像/数据（Pillow + 魔数降级） | 已实现 |
| `DATA002` | `audit` | 跨划分（`train`/`val`/`test`）SHA-256 精确与 dHash 近似泄漏检测 | 已实现 |
| `DATA003` | `audit` | 图像通道/模式异常与极端分辨率离群值 | 已实现 |
| `DATA004` | `audit` | 类别严重不平衡比例、空类别目录与单样本类别告警 | 已实现 |
| `DATA005` | `audit` | 缺少留出集、跨划分类别不一致与孤立文件 | 已实现 |
| `DATA006` | `audit` | CSV/NumPy/Parquet 的 `NaN`/`Inf`、常量列、高缺失率与 Schema 漂移 | 已实现 |
| `DATA007` | `audit` | 训练集与验证/测试集数值特征分布漂移 | 已实现 |
| `DATA008` | `audit` | LLM SFT/JSONL 损坏行、空响应、跨划分提示词泄漏与超长记录 | 已实现 |
| `MODEL001` | `preflight` | 1-batch 过拟合冒烟测试（验证模型能真正学下去） | 已实现 |
| `MODEL002` | `preflight` | 初始 Loss 有限性及与理论随机基线（$\ln C$）偏离检查 | 已实现 |
| `MODEL003` | `preflight` | 梯度流检查：`NaN`/`Inf`、断流（`grad is None`）、死梯度与梯度爆炸 | 已实现 |
| `MODEL004` | `preflight` | 指数扩张 + 二分探测不 OOM 的最大安全 `batch_size` | 已实现 |
| `MODEL005` | `preflight` | DataLoader IO 耗时与前向/反向计算耗时占比分析 | 已实现 |
| `MODEL006` | `preflight` | AMP（`bf16`/`fp16`）前向与梯度数值稳定性 | 已实现 |
| `MODEL007` | `preflight` | BatchNorm 单样本批次、退化权重与 DDP 未使用参数风险 | 已实现 |
| `DOCTOR001` | `doctor` | 零污染指数学习率范围测试（`find_lr`） | 已实现 |
| `DOCTOR002` | `doctor` | 训练期前向/反向层间 `NaN`/`Inf`/爆炸实时听诊器（`watch`） | 已实现 |

## 本地开发与测试

```bash
git clone https://github.com/real-Xuan/DLPreflight.git
cd DLPreflight
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1"
pip install -e ".[dev,vision]"
ruff check .
pytest
```

核心规则引擎设计与原子任务开发流程请查看 [docs/architecture.md](docs/architecture.md) 与 [docs/specs/](docs/specs/)。

## 许可证

MIT
