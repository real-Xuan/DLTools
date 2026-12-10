# 场景 1：开训前数据集体检

`audit` 在训练前离线检查数据集，不需要安装 PyTorch。图像解码和感知哈希依赖可选的 Pillow；Parquet 检查依赖可选的 `pyarrow`。

## 图像分类目录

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

图像相关规则包括：

| 规则 | 检查内容 |
| --- | --- |
| `DATA001` | 空文件、损坏或无法读取的图像 |
| `DATA002` | 不同数据划分之间的完全重复和近似重复 |
| `DATA003` | 图像模式混杂、过小图像和异常宽高比 |
| `DATA004` | 空类别、单例类别和严重类别不平衡 |
| `DATA005` | 缺少留出集、类别不匹配和散落文件 |

`DATA002` 使用流式 SHA-256 检查完全重复；安装 Pillow 后还能做感知哈希近重复检查。`DATA003` 需要 Pillow 才能读取尺寸和图像模式。

## 表格、NumPy 和 Parquet

把文件放在 `train/`、`val/`（或 `valid/`）和 `test/` 等目录中，让规则能够比较不同划分：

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

`DATA006` 检查无法读取的文件、非有限值、跨划分 schema 不一致、常量列和缺失率较高的列。`DATA007` 比较训练集与验证/测试集的数值特征分布；需要训练划分、评估划分、可比较的数值列和足够样本。只有安装 `pyarrow` 后才会检查 Parquet。

## LLM 微调 JSONL

`DATA008` 会递归检查非隐藏目录中的 `.jsonl` 文件。一行一个 JSON 对象，可使用对话格式：

```json
{"messages":[{"role":"user","content":"总结这份报告。"},{"role":"assistant","content":"报告的核心结论是……"}]}
```

也支持 `prompt`/`completion`、`instruction`/`output` 等提示词-回答字段组合，或非空的 `text` 字段。`messages` 中的 `role` 和 `content` 必须是字符串，且至少要有一条非空的 assistant 回复。超过 32,000 个字符的记录会被标记供检查。

建议按 `train/`、`val/`（或 `valid/`）和 `test/` 分目录保存；规则会比较不同划分中的规范化提示词哈希，发现跨集泄漏。没有识别到划分目录时，文件归入默认划分。

## 查看报告并缩小检查范围

JSON 报告包含结构化 `findings`，包括规则码、严重级别、证据和修复提示。也可以生成无需联网即可打开的交互式单文件 HTML：

```bash
dlpreflight audit ./data --html report.html
```

只运行指定规则，或排除不需要的规则：

```bash
dlpreflight audit ./data --include DATA001 --include DATA002
dlpreflight audit ./data --exclude DATA004
```

出现 `ERROR` 时命令返回非零退出码；建议先根据证据修复问题，再启动耗时较长的训练。
