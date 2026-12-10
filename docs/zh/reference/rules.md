# 17 条内置规则速查手册

DLPreflight 0.5.0 内置 17 项诊断。每条发现都提供严重级别、摘要、有限长度的 `evidence` 和修复提示；示例数量受配置的 evidence 上限约束。

## 数据集审计（`DATA001`–`DATA008`）

| 规则 | 级别与 scope | 抓什么暗雷 | 关键 evidence 字段 | 建议修复 |
| --- | --- | --- | --- | --- |
| `DATA001` | `audit`；文件损坏/不可读或未发现支持的数据文件时 `ERROR`；仅识别到非图像数据时 `INFO`；干净时 `PASS` | 空文件、截断或无法解码的图像 | `scanned_count`、`corrupt_count`、`sample_paths`、`validation` | 替换或移除问题文件；检查目录，图像解码可安装 `dlpreflight[vision]` |
| `DATA002` | `audit`；少于两个划分时 `INFO`；跨集完全重复 `ERROR`；近似重复 `WARN`；无问题 `PASS` | 训练集与验证/测试集之间的数据泄漏 | `splits`、`exact_leak_count`、`near_leak_count`、`sample_pairs`、`perceptual_enabled` | 同一重复样本只保留在一个划分；安装 `dlpreflight[vision]` 检查近似重复 |
| `DATA003` | `audit`；无法执行图像检查时 `INFO`；模式混杂、图像过小或宽高比极端时 `WARN`；否则 `PASS` | 通道/颜色模式不一致或不可用的尺寸 | `mode_counts`、`tiny_count`、`tiny_samples`、`extreme_aspect_count`、`extreme_aspect_samples`、`unreadable_count` | 统一图像模式，并检查或调整异常尺寸图像 |
| `DATA004` | `audit`；没有带标签类别时 `INFO`；空/单例类别或不平衡比 ≥10 时 `WARN`；不平衡比 ≥50 时 `ERROR` | 严重类别不平衡及空类别 | `class_counts`、`num_classes`、`imbalance_ratio`、`empty_classes`、`singleton_classes` | 补充稀少类别样本，并检查类别目录和划分方式 |
| `DATA005` | `audit`；缺少留出集、根目录散落文件或训练类别未出现在评估集时分别给 `WARN`；评估集含训练中不存在的类别时 `ERROR`；无问题 `PASS` | 划分缺失或类别集合矛盾 | `train_split`、`split`、`file_count`、`sample_files`、`class_count`、`classes` | 补齐验证/测试集、整理散落文件，并协调训练与评估类别 |
| `DATA006` | `audit`；没有表格文件或缺少 Parquet 支持时 `INFO`；非有限值、不可读文件或 schema 不一致时 `ERROR`；常量列/高缺失率时 `WARN`；否则 `PASS` | CSV/NumPy/Parquet 数值质量及 schema 问题 | `files_scanned`、`non_finite_count`、`schema_mismatch`、`unreadable_count`、`constant_columns`、`high_missing_columns`、`sample_issues` | 修正异常值和文件，统一 schema；检查 Parquet 请安装 `dlpreflight[parquet]` |
| `DATA007` | `audit`；缺少可比较的训练/评估数值数据时 `INFO`；漂移分数 ≥1.5 时 `ERROR`、≥0.5 时 `WARN`；否则 `PASS` | 训练集与验证/测试集的数值特征分布漂移 | `files_scanned`、`splits`、`columns_compared`、`max_drift_score`、`drifted_features` | 核对划分抽样、预处理、数据来源和线上线下分布变化 |
| `DATA008` | `audit`；没有 JSONL 文件时 `INFO`；有文件但没有记录或记录过长时 `WARN`；JSON/记录格式错误、回复为空或跨集提示词重复时 `ERROR`；无问题 `PASS` | LLM SFT JSONL 结构错误、空回复和提示词泄漏 | `records_scanned`、`invalid_json_count`、`malformed_record_count`、`empty_response_count`、`cross_split_leak_count`、`overlong_count`、`sample_issues` | 修正 schema 和回复，清理跨集重复提示词，并复核超长记录 |

`DATA001`/`DATA002` 面向审计上下文支持的图像扩展名；完全重复检查使用流式哈希，Pillow 提供图像解码和近似重复能力。`DATA006` 支持 CSV、NPY/NPZ 和可选 Parquet。`DATA008` 支持 `messages`、提示词-回复字段组合或非空 `text`。

## 模型开训前检查（`MODEL001`–`MODEL007`）

| 规则 | 级别与 scope | 抓什么暗雷 | 关键 evidence 字段 | 建议修复 |
| --- | --- | --- | --- | --- |
| `MODEL001` | `preflight`；单 batch 探测失败时 `ERROR`；Loss 下降不足时 `WARN`；下降充分时 `PASS` | 模型或 Loss 配置无法在小样本上学习 | `steps_run`、`initial_loss`、`final_loss`、`drop_ratio` | 检查模型输出、目标、Loss 和学习率 |
| `MODEL002` | `preflight`；初始 Loss 非有限时 `ERROR`；无法确定类别数时 `INFO`；Loss 偏离 `ln(C)` 基线时 `WARN`；正常时 `PASS` | 无效 Loss 或随机分类基线异常 | `initial_loss`、`expected_loss`、`num_classes`、`deviation_ratio` | 检查输出尺度、标签编码及 Loss 配置 |
| `MODEL003` | `preflight`；没有可训练参数时 `WARN`；梯度缺失或非有限时 `ERROR`；梯度过小/爆炸时 `WARN`；健康时 `PASS` | 参数冻结、计算图断开或梯度数值异常 | `trainable_param_count`、`non_finite_params`、`missing_grad_params`、`dead_grad_params`、`exploding_grad_params` | 检查 `requires_grad`、Loss 连通性、初始化和学习率 |
| `MODEL004` | `preflight`；起始 batch 即 OOM 时 `ERROR`；样本 batch 超过安全推荐值时 `WARN`；否则 `PASS` | batch size 可能超过可用显存 | `max_passing_batch_size`、`recommended_batch_size`、`oom_batch_size`、`safety_factor`、`probes_run` | 使用推荐 batch size 或降低模型显存占用 |
| `MODEL005` | `preflight`；没有 batch 可测时 `INFO`；IO 占比超过阈值时 `WARN`/`ERROR`；否则 `PASS` | 输入管线太慢，GPU 等待数据 | `batches_timed`、`mean_io_ms`、`mean_compute_ms`、`io_ratio` | 增加 DataLoader worker，优化存储、预处理和数据传输 |
| `MODEL006` | `preflight`；设备不支持 AMP 时 `INFO`；AMP 输出、Loss 或梯度非有限时 `ERROR`；正常时 `PASS` | AMP 下的数值溢出或不稳定 | `device_type`、`amp_dtype`、`output_non_finite`、`loss_non_finite`、`non_finite_grad_count`、`non_finite_grad_params` | 使用设备支持的 dtype，检查敏感算子，必要时保留 FP32 |
| `MODEL007` | `preflight`；BatchNorm 遇到 batch size 1 时 `ERROR`；常量权重或未使用参数时 `WARN`；否则 `PASS` | 结构问题和 DDP 未使用参数隐患 | `batch_size`、`batchnorm_batch_size_one`、`degenerate_weights`、`unused_parameters` | 增大 batch 或更换归一化层；改善初始化并处理未使用分支 |

所有模型探测都会恢复运行前状态。默认 batch 必须是 `(inputs, targets)`；其他形式通过 `batch_unpacker` 转换。

## 训练期诊断（`DOCTOR001`–`DOCTOR002`）

| 规则 | 级别与 scope | 抓什么暗雷 | 关键 evidence 字段 | 建议修复 |
| --- | --- | --- | --- | --- |
| `DOCTOR001` | `doctor`；没有有限 Loss 步骤时 `ERROR`；Loss 未下降时 `WARN`；找到下降区间时 `PASS` | 初始学习率不合适或训练配置异常 | `suggested_lr`、`min_loss_lr`、`min_loss`、`steps_run`、`stopped_early` | 复核模型、数据和扫描范围；把建议值作为后续调参起点 |
| `DOCTOR002` | `doctor`；NaN/Inf 时 `ERROR`；超过 `max_abs` 时 `WARN`；没有异常时 `PASS` | 前向/反向过程中最早出现异常的层 | `total_anomalies`、`counts`、`events`（`step`、`phase`、`layer`、`kind`、`max_abs`） | 从首个事件开始检查对应层、输入、初始化和学习率 |

`DOCTOR001` 通过 `find_lr` 调用；`DOCTOR002` 通过 `watch(model)` 上下文管理器调用。示例见[训练期听诊指南](../guides/training-doctor.md)。
