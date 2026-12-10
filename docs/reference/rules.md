# Built-in rules: complete reference

DLPreflight 0.5.0 ships 17 built-in diagnostics. Findings have a severity,
summary, bounded `evidence`, and a `fix_hint`; file examples are capped by the
configured evidence limit.

## Dataset audit (`DATA001`–`DATA008`)

| Code | Scope and severity | Bug it catches | Key evidence | Recommended fix |
| --- | --- | --- | --- | --- |
| `DATA001` | `audit`; `ERROR` for corrupt/unreadable files or no supported files, `INFO` when only recognized non-image data is present, otherwise `PASS` | Zero-byte, truncated, or unreadable image samples | `scanned_count`, `corrupt_count`, `sample_paths`, `validation` | Replace/remove listed files; check root and install `dlpreflight[vision]` for image decoding |
| `DATA002` | `audit`; `INFO` with fewer than two splits, `ERROR` for exact duplicates, `WARN` for near duplicates, otherwise `PASS` | Train/validation/test leakage | `splits`, `exact_leak_count`, `near_leak_count`, `sample_pairs`, `perceptual_enabled` | Keep each duplicate in one split; install `dlpreflight[vision]` for perceptual checks |
| `DATA003` | `audit`; `INFO` if image checks cannot run, `WARN` for mixed modes/tiny/extreme aspect ratios, otherwise `PASS` | Inconsistent channels or unusable image dimensions | `mode_counts`, `tiny_count`, `tiny_samples`, `extreme_aspect_count`, `extreme_aspect_samples`, `unreadable_count` | Normalize image modes and review/resize outliers |
| `DATA004` | `audit`; `INFO` without labeled classes, `WARN` for empty/singleton classes or imbalance ratio ≥10, `ERROR` at ratio ≥50, otherwise `PASS` | Severe class imbalance or empty/singleton classes | `class_counts`, `num_classes`, `imbalance_ratio`, `empty_classes`, `singleton_classes` | Add examples to sparse classes; review class-folder layout and split strategy |
| `DATA005` | `audit`; separate `WARN` findings for missing holdout, stray files, or train classes absent in evaluation; `ERROR` when evaluation has classes absent from train; otherwise `PASS` | Missing/contradictory split and class layout | `train_split`, `split`, `file_count`, `sample_files`, `class_count`, `classes` | Add a holdout split, move stray files, and reconcile train/evaluation classes |
| `DATA006` | `audit`; `INFO` with no tabular files or unavailable Parquet support, `ERROR` for non-finite values, unreadable files, or schema mismatch, `WARN` for constant/high-missingness columns, otherwise `PASS` | Numeric quality issues and inconsistent schemas in CSV/NumPy/Parquet | `files_scanned`, `non_finite_count`, `schema_mismatch`, `unreadable_count`, `constant_columns`, `high_missing_columns`, `sample_issues` | Repair values/files and align schemas; install `dlpreflight[parquet]` for Parquet |
| `DATA007` | `audit`; `INFO` when comparable train/evaluation data is unavailable, `ERROR` at drift score ≥1.5, `WARN` at ≥0.5, otherwise `PASS` | Numeric feature distribution shift between train and validation/test | `files_scanned`, `splits`, `columns_compared`, `max_drift_score`, `drifted_features` | Check split sampling, preprocessing, data sources, and distribution changes |
| `DATA008` | `audit`; `INFO` without JSONL files, `WARN` for files with no records or overlong records, `ERROR` for invalid/malformed records, empty responses, or cross-split prompt leakage, otherwise `PASS` | Broken LLM SFT JSONL data and prompt leakage | `records_scanned`, `invalid_json_count`, `malformed_record_count`, `empty_response_count`, `cross_split_leak_count`, `overlong_count`, `sample_issues` | Fix record schemas and responses, remove leaking prompts, and review long records |

`DATA001` and `DATA002` use image extensions recognized by the audit context.
Exact duplicate hashing is streamed; Pillow enables image decoding and
perceptual duplicate checks. `DATA006` supports CSV, NPY/NPZ, and optional
Parquet. `DATA008` accepts `messages`, prompt/response, or non-empty `text`
records.

## Model preflight (`MODEL001`–`MODEL007`)

| Code | Scope and severity | Bug it catches | Key evidence | Recommended fix |
| --- | --- | --- | --- | --- |
| `MODEL001` | `preflight`; `ERROR` when the one-batch probe fails, `WARN` for insufficient loss decrease, otherwise `PASS` | A model/loss setup that cannot learn a tiny batch | `steps_run`, `initial_loss`, `final_loss`, `drop_ratio` | Check model output, targets, loss, optimizer compatibility, and learning rate |
| `MODEL002` | `preflight`; `ERROR` for non-finite loss, `INFO` when class count is unknown, `WARN` when loss is far from `ln(C)`, otherwise `PASS` | Invalid initial loss or suspicious random-classification baseline | `initial_loss`, `expected_loss`, `num_classes`, `deviation_ratio` | Check output scale, target encoding, and loss configuration |
| `MODEL003` | `preflight`; `WARN` with no trainable parameters, `ERROR` for missing/non-finite gradients, `WARN` for dead/exploding gradients, otherwise `PASS` | Frozen, disconnected, or numerically unhealthy trainable parameters | `trainable_param_count`, `non_finite_params`, `missing_grad_params`, `dead_grad_params`, `exploding_grad_params` | Verify `requires_grad`, loss graph connectivity, initialization, and learning rate |
| `MODEL004` | `preflight`; `ERROR` if even the starting batch OOMs, `WARN` if the sample size exceeds the safety-adjusted recommendation, otherwise `PASS` | A batch size likely to exceed available memory | `max_passing_batch_size`, `recommended_batch_size`, `oom_batch_size`, `safety_factor`, `probes_run` | Use the recommended size or reduce model memory use |
| `MODEL005` | `preflight`; `INFO` if no batches can be timed, otherwise `ERROR`/`WARN` when IO dominates configured thresholds, else `PASS` | A slow input pipeline starving model compute | `batches_timed`, `mean_io_ms`, `mean_compute_ms`, `io_ratio` | Increase loader workers or optimize storage, preprocessing, and transfer |
| `MODEL006` | `preflight`; `INFO` when AMP is unsupported, `ERROR` for non-finite outputs/loss/gradients, otherwise `PASS` | Numerical overflow or instability in AMP | `device_type`, `amp_dtype`, `output_non_finite`, `loss_non_finite`, `non_finite_grad_count`, `non_finite_grad_params` | Try a supported dtype, inspect sensitive operations, or keep them in FP32 |
| `MODEL007` | `preflight`; `ERROR` for BatchNorm with batch size one, `WARN` for constant trainable weights or unused parameters, otherwise `PASS` | Architecture traps and potential DDP unused-parameter stalls | `batch_size`, `batchnorm_batch_size_one`, `degenerate_weights`, `unused_parameters` | Increase batch size or change normalization; use symmetry-breaking initialization and address unused branches |

All model probes run with state preservation. Inputs must be a tuple/list of
`(inputs, targets)` unless a `batch_unpacker` callback converts the batch.

## Training doctor (`DOCTOR001`–`DOCTOR002`)

| Code | Scope and severity | Bug it catches | Key evidence | Recommended fix |
| --- | --- | --- | --- | --- |
| `DOCTOR001` | `doctor`; `ERROR` if no finite sweep steps complete, `WARN` if loss does not decrease, otherwise `PASS` | Poorly chosen initial learning rate or an invalid training setup | `suggested_lr`, `min_loss_lr`, `min_loss`, `steps_run`, `stopped_early` | Review model/data/loss and sweep range; treat the suggestion as a starting point |
| `DOCTOR002` | `doctor`; `ERROR` for NaN/Inf, `WARN` for values beyond `max_abs`, otherwise `PASS` | First unstable layer/phase during forward or backward | `total_anomalies`, `counts`, `events` (`step`, `phase`, `layer`, `kind`, `max_abs`) | Inspect the first event's layer, inputs, initialization, and learning rate |

`DOCTOR001` is exposed through `find_lr`; `DOCTOR002` is a context manager
created by `watch(model)`. See [Training Doctor](../guides/training-doctor.md)
for runnable examples.
