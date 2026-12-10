# Training doctor: learning rate and NaN watchdog

Use the doctor helpers alongside your normal training workflow. `find_lr`
provides a starting point; it does not choose a final learning rate for every
schedule, dataset, or optimizer.

## Find a learning-rate starting point (`DOCTOR001`)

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

`LRFinderResult` also includes the tested `lrs`, smoothed `losses`, and a
structured `finding`. The exponential sweep stops early if loss becomes
non-finite or diverges. If there is no decreasing-loss region,
`suggested_lr` is `None`. The helper restores model weights, training modes,
gradients, and available RNG states after probing.

## Pinpoint the first unstable layer (`DOCTOR002`)

Wrap the training step with the watchdog. It installs hooks temporarily and
removes them when the context exits:

```python
with dlpreflight.watch(model, max_abs=1e6) as watchdog:
    logits = model(inputs)
    loss = loss_fn(logits, targets)
    loss.backward()
    optimizer.step()

for event in watchdog.events:
    print(event.step, event.phase, event.layer, event.kind, event.max_abs)
```

Each event identifies the step, `forward` or `backward` phase, leaf-layer name,
anomaly kind (`nan`, `inf`, or `explode`), and maximum absolute magnitude.
`max_abs` defaults to `1e6`; stored event count is capped by `max_events` even
though aggregate counts continue. `watchdog.to_findings()` and
`watchdog.to_report()` provide structured output. NaN/Inf findings are errors;
threshold-only explosions are warnings. Set `raise_on_error=True` to raise as
soon as an event is detected.
