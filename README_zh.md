# DLTools

**深度学习起飞前安检仪与训练听诊器。**  
*在烧显卡前揪出数据泄漏、坏样本、显存 OOM 与模型静默 Bug。零侵入兼容任意 PyTorch 工作流，并原生支持 AI Coding Agent (MCP)。*

[English](README.md) | 简体中文

---

## 为什么需要 DLTools？

大多数深度学习训练翻车并不会直接报错退出，而是“静默失败”：

- 几张重复样本从 `train/` 泄漏到了 `val/`，虚高指标直到上线才暴露；
- 损坏图片或 `NaN` 特征跑到第 12 个 epoch 才突然崩溃；
- 梯度断流或权重被误冻结，白烧 6 小时 GPU 却什么也没学到；
- `batch_size` 凭感觉乱填，训到一半显存 OOM。

**DLTools** 的定位是**深度学习领域的 `ruff` + 伴生诊断基础设施**：你不需要为了用它重写训练框架，只需一条 CLI 命令或两行 Python 代码，就能把关键雷区拦在正式开训前。

---

## 快速体验预览

```bash
# 训练前一键体检数据集（无需安装 PyTorch）
uvx dltools audit ./data --html report.html

# 或按需安装视觉 / PyTorch / MCP 扩展
pip install "dltools[vision,torch]"
```

### 2 行接入现有 PyTorch 训练循环

```python
import dltools

# 10 秒起飞前安检：最大安全 batch_size、1-batch 过拟合、梯度流、IO 瓶颈
report = dltools.preflight(model, train_loader, loss_fn)
assert report.passed, report.to_json()

# 学习率范围探测与实时 NaN 听诊
lr_suggestion = dltools.find_lr(model, train_loader, loss_fn)
with dltools.watch(model):
    train_one_epoch(...)
```

### AI Agent / MCP 原生集成

```bash
# 启动 MCP Server，向编程 Agent 提供数据集审计与规则列表
dltools mcp
```

---

## 内置规则与路线图

| 规则编号 | 阶段 | 检查内容 | 状态 |
| :--- | :--- | :--- | :--- |
| `DATA001` | `audit` | 空文件、截断或无法解码的损坏图像/数据 | M1（已实现） |
| `DATA002` | `audit` | 跨划分（`train`/`val`/`test`）精确与感知哈希泄漏检测 | M1（已实现） |
| `DATA003` | `audit` | 图像通道/模式异常与极端分辨率离群值 | M1+ |
| `DATA004` | `audit` | 类别严重不平衡、空类别与单样本类别告警 | M1（已实现） |
| `DATA006` | `audit` | 数组/CSV 中的 `NaN`、`Inf` 与常量特征列 | M1+ |
| `MODEL001` | `preflight` | 1-batch 过拟合冒烟测试（验证模型能学下去） | M2（已实现） |
| `MODEL002` | `preflight` | 初始 Loss 与理论随机基线（$\ln C$）偏离检测 | M2（已实现） |
| `MODEL003` | `preflight` | 梯度流与死神经元/未更新参数检测 | M2（已实现） |
| `MODEL004` | `preflight` | 二分探测不 OOM 的最大安全 `batch_size` | M2（已实现） |
| `MODEL005` | `preflight` | DataLoader IO 吞吐与前向耗时对比（排查 GPU 饿死） | M2（已实现） |
| `DOCTOR001` | `doctor` | 学习率范围测试（`find_lr`） | M3（已实现） |
| `DOCTOR002` | `doctor` | 训练中实时层间 NaN/梯度爆炸定位（`watch`） | M3（已实现） |
| `dltools mcp` | `mcp` | 为编程 Agent 提供数据集审计与规则列表 | M3（已实现） |

> **已交付里程碑**：M1 数据集审计、M2 PyTorch 起飞前检查，以及 M3 训练诊断与可选 MCP Server 均已实现。

---

## 本地开发

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

架构设计与三角色开发协作流程请查看 [docs/architecture.md](docs/architecture.md) 与 [docs/specs/](docs/specs/)。

## 许可证

MIT
