# 场景 3：训练炸了怎么查（LR & Watchdog）

训练听诊器可以辅助定位问题，但推荐值只是后续调参的起点，并不保证适用于每个优化器、数据集或学习率调度器。

## 找一个学习率起点：`DOCTOR001`

```python
import dlpreflight

result = dlpreflight.find_lr(
    model,
    train_loader,
    loss_fn,
    min_lr=1e-6,
    max_lr=1.0,
    num_steps=30,
)
print(result.suggested_lr, result.min_loss_lr, result.min_loss)
```

`LRFinderResult` 还包含测试过的 `lrs`、平滑后的 `losses` 和结构化 `finding`。学习率按指数范围递增；Loss 非有限或明显发散时会提前停止。如果没有下降区间，`suggested_lr` 为 `None`。探测结束会恢复模型权重、模式、梯度和可用的随机数状态。

## 定位第一个 NaN 层：`DOCTOR002`

用上下文管理器包住训练步骤；离开代码块时会移除临时 hooks：

```python
with dlpreflight.watch(model, max_abs=1e6) as watchdog:
    logits = model(inputs)
    loss = loss_fn(logits, targets)
    loss.backward()
    optimizer.step()

for event in watchdog.events:
    print(event.step, event.phase, event.layer, event.kind, event.max_abs)
```

事件会记录步数、`forward`/`backward` 阶段、叶子层名称、异常类型（`nan`、`inf` 或 `explode`）和最大绝对值。`max_abs` 默认 `1e6`；保存的事件数量由 `max_events` 限制，但聚合计数仍会继续。可用 `watchdog.to_findings()` 或 `watchdog.to_report()` 获取结构化结果。NaN/Inf 是 `ERROR`，超过阈值的数值是 `WARN`。设置 `raise_on_error=True` 可在发现异常时立即抛错。
