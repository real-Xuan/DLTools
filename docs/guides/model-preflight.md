# PyTorch model preflight

Add a check immediately before the training loop:

```python
import dlpreflight

report = dlpreflight.preflight(model, train_loader, loss_fn)
assert report.passed, report.to_dict()
```

Preflight runs short probes on the supplied model and loader. `preserve_state`
restores the model state dict, each module's training flag, parameter gradients,
and Python/PyTorch RNG state; NumPy and CUDA RNG state are also restored when
available. Probes are diagnostics, not a substitute for validating a full
training run.

## What the seven checks look for

| Rule | Check |
| --- | --- |
| `MODEL001` | Trains briefly on one batch to see whether loss can decrease |
| `MODEL002` | Checks finite initial loss and, when class count is known, compares it with the random-classification baseline `ln(C)` |
| `MODEL003` | Finds missing, non-finite, near-zero, or exploding gradients |
| `MODEL004` | Probes increasing batch sizes, then narrows down the maximum OOM-safe size |
| `MODEL005` | Measures DataLoader wait time relative to forward/backward compute |
| `MODEL006` | Checks AMP forward outputs, loss, and gradients for non-finite values |
| `MODEL007` | Checks BatchNorm with batch size one, constant trainable weights, and parameters unused by the sample loss |

The checks report findings with actionable evidence and severity; unsupported
AMP on a device is reported as informational rather than treated as a model
failure.

## HuggingFace and dictionary batches

By default, each loader batch must be a two-item `(inputs, targets)` tuple or
list. Use `batch_unpacker` to adapt another structure:

```python
report = dlpreflight.preflight(
    model,
    train_loader,
    loss_fn,
    batch_unpacker=lambda batch: (batch["input_ids"], batch["labels"]),
)
```

The callback must return exactly `(inputs, targets)`.

## Run a factory from the CLI

The factory returns either a three-item tuple/list or a dictionary containing
`model`, `dataloader`, and `loss_fn`. The dictionary may also provide `device`,
`max_evidence`, or `batch_unpacker`.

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

The explicit `--device` takes precedence over the factory's device. Use
`--include` / `--exclude` to select checks and `--format json` for machine
readable output.
