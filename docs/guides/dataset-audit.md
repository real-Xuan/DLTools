# Dataset audit: vision, tabular, and LLM data

Run `audit` before training. It does not require PyTorch. Image decoding and
perceptual duplicate checks use Pillow when installed; CSV and NumPy checks are
available in the base install, while Parquet inspection requires `pyarrow`.

## Vision: image folders

The familiar split/class layout is supported:

```text
data/
├── train/
│   ├── cat/001.jpg
│   └── dog/002.jpg
└── val/
    ├── cat/003.jpg
    └── dog/004.jpg
```

```bash
pip install "dlpreflight[vision]"
dlpreflight audit ./data --format json
```

The image rules check:

| Rule | Looks for |
| --- | --- |
| `DATA001` | Empty, corrupt, or unreadable image files |
| `DATA002` | Exact and near-duplicate samples shared across splits |
| `DATA003` | Mixed image modes, tiny images, and extreme aspect ratios |
| `DATA004` | Empty/singleton classes and severe class imbalance |
| `DATA005` | Missing holdout splits, class mismatches, and stray files |

`DATA002` uses streaming SHA-256 for exact duplicates and perceptual hashes for
near duplicates when Pillow is available. `DATA003` requires Pillow to inspect
image dimensions and modes.

## Tabular: CSV, NumPy, and Parquet

Place tabular files under split directories (`train/`, `val/` or `valid/`, and
optionally `test/`) so quality and drift checks can compare them:

```text
tables/
├── train/features.csv
├── val/features.csv
└── test/features.npy
```

```bash
dlpreflight audit ./tables --include DATA006 --include DATA007
pip install "dlpreflight[parquet]"
dlpreflight audit ./parquet-data --include DATA006 --include DATA007
```

`DATA006` reports unreadable files, non-finite numeric values, schema
mismatches, constant columns, and high missingness. `DATA007` compares numeric
train features with validation/test distributions; it needs a train split, an
evaluation split, comparable numeric columns, and enough samples. Parquet is
inspected only when the optional `pyarrow` dependency is available.

## LLM fine-tuning: JSONL

`DATA008` recursively audits non-hidden `.jsonl` files. It accepts a
messages-style record:

```json
{"messages":[{"role":"user","content":"Summarize this report."},{"role":"assistant","content":"A short summary."}]}
```

It also accepts prompt/response pairs (`prompt` / `completion`, `instruction` /
`output`, or the supported aliases), or a non-empty `text` field. A `messages`
record needs string roles and content, and at least one non-empty assistant
response. Records longer than 32,000 characters are reported for review.

Keep files in `train/`, `val/` or `valid/`, and `test/` directories: the rule
checks normalized prompt hashes across splits and reports leakage. A JSONL file
without a recognized split directory is treated as the default split.

## Read a report and tune the scope

JSON carries structured `findings`, including code, severity, evidence, and a
fix hint. To generate a self-contained, interactive HTML report that works
offline:

```bash
dlpreflight audit ./data --html report.html
```

Run only selected checks or skip checks by code:

```bash
dlpreflight audit ./data --include DATA001 --include DATA002
dlpreflight audit ./data --exclude DATA004
```

Findings with `ERROR` severity make the command exit non-zero; inspect the
evidence before starting a costly training run.
