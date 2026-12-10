# 场景 2：PyTorch 模型 10 秒安检

在正式训练循环前加上检查：

```python
import dlpreflight

report = dlpreflight.preflight(model, train_loader, loss_fn)
assert report.passed, report.to_dict()
```

它会用给定模型和 DataLoader 执行短探测。`preserve_state` 在结束时恢复模型 `state_dict`、各子模块的训练/评估模式、参数梯度和 Python/PyTorch 随机数状态；如果 NumPy 已加载或 CUDA 可用，也会恢复对应随机数状态。它是快速诊断，不取代完整训练验证。

## 七项检查分别抓什么

| 规则 | 检查内容 |
| --- | --- |
| `MODEL001` | 用一个 batch 短暂训练，检查 Loss 能否下降 |
| `MODEL002` | 检查初始 Loss 是否有限；类别数可知时与随机分类基线 `ln(C)` 比较 |
| `MODEL003` | 查找缺失、非有限、过小或爆炸的梯度 |
| `MODEL004` | 逐步增大 batch，再用二分方式逼近最大安全 batch size |
| `MODEL005` | 对比 DataLoader 等待时间与前向/反向计算时间 |
| `MODEL006` | 检查 AMP 下前向输出、Loss 和梯度是否出现非有限值 |
| `MODEL007` | 检查 batch size 为 1 时的 BatchNorm、常量可训练权重和未参与样本 Loss 的参数 |

结果会附带严重级别、证据和修复提示。设备不支持的 AMP 模式会作为提示跳过，而不是误报为模型故障。

## 适配 HuggingFace 字典 batch

默认 batch 必须是二元 `(inputs, targets)` 元组或列表。若 DataLoader 返回字典，可以传入 `batch_unpacker`：

```python
report = dlpreflight.preflight(
    model,
    train_loader,
    loss_fn,
    batch_unpacker=lambda batch: (batch["input_ids"], batch["labels"]),
)
```

回调必须返回 `(inputs, targets)`。

## 用 CLI 调用工厂函数

工厂可以返回三项 `(model, dataloader, loss_fn)` 元组/列表，也可以返回包含这三个键的字典；字典还可选填 `device`、`max_evidence` 和 `batch_unpacker`：

```python
# train_setup.py
def make_bundle():
    return {
        "model": model,
        "dataloader": train_loader,
        "loss_fn": loss_fn,
        "device": "cpu",
        "batch_unpacker": lambda batch: (batch["input_ids"], batch["labels"]),
    }
```

```bash
dlpreflight preflight train_setup.py:make_bundle --device cpu
```

显式 `--device` 优先于工厂返回的设备。可用 `--include` / `--exclude` 选择规则，用 `--format json` 输出机器可读结果。
