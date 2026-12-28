# 通用场景 PII 检测结果

本文记录 300k 六语言与 openpii 中文数据的正式实验配置、最终指标和 OpenAI 对照。

## 1. 最终结果

### 1.1 Qwen3.5-2B-Base

| 数据集 | 训练方式 | Token F1 | 精确 Span F1 | 包含 Span F1 | 评估集 |
|---|---|---:|---:|---:|---|
| 300k 六语言 | 冻结 backbone | 0.9632 | 0.9078 | 0.9348 | `val_all` 47,728 |
| **300k 六语言** | **全量微调** | **0.9869** | **0.9424** | **0.9645** | `val_all` 47,728 |
| openpii 中文 | 冻结 backbone | 0.9880 | 0.9370 | 0.9708 | `val_zh` 5,011 |
| **openpii 中文** | **全量微调** | **0.9987** | **0.9754** | **0.9877** | `val_zh` 5,011 |

全量微调在六语言和中文数据上均提高精确 Span F1。推荐模型为 [`qwen-pii-zh-full`](https://huggingface.co/YitianCYT/qwen-pii-zh-full)（通用中文）和 [`qwen-pii-300k-full`](https://huggingface.co/YitianCYT/qwen-pii-300k-full)（300k 六语言）。

### 1.2 OpenAI 同数据对照

下表为精确 / 包含匹配 Span F1。OpenAI 使用原生 8 类；Qwen 对照采用相同标签口径。

| 数据与训练方式 | Qwen3.5-2B-Base | OpenAI Privacy Filter | 差值（Qwen − OpenAI） |
|---|---:|---:|---:|
| 中文，只训分类头 | 0.9370 / 0.9708 | 0.7931 / 0.8804 | +14.39 / +9.04 |
| **中文，全量微调** | **0.9754 / 0.9877** | 0.9574 / 0.9775 | **+1.80 / +1.02** |
| 300k，只训分类头 | 0.9078 / 0.9348 | 0.9086 / 0.9302 | −0.08 / +0.46 |
| **300k，全量微调** | **0.9424 / 0.9645** | 0.9417 / 0.9592 | **+0.07 / +0.53** |

300k 两种训练方式下，两种模型的整体表现接近；中文全量对照中 Qwen 在两种 Span 口径下均领先。

## 2. 数据

| 数据集 | 训练文档 | 验证文档 | 标签体系 |
|---|---:|---:|---|
| ai4privacy/pii-masking-300k | 177,677 | 47,728 | 项目 9 类 |
| ai4privacy/pii-masking-openpii-1.5m 中文 | 19,667 | 5,011 | 项目 9 类 |

通用 9 类为 `ACCOUNT_NUMBER`、`PRIVATE_ADDRESS`、`PRIVATE_DATE`、`PRIVATE_EMAIL`、`PRIVATE_PERSON`、`PRIVATE_PHONE`、`PRIVATE_URL`、`SECRE*` 和 `OTHER`，对应 37 个 BIOES 标签。`AGE/SEX/GENDER` 不进入训练；OpenAI 对照时排除 `OTHER`。

多语言抽样使用 `scripts/make_stratified_sample.py`，避免按文件顺序截断造成语言分布偏差。

## 3. 训练与评估配置

| 配置 | 六语言冻结 | 六语言全量 | 中文冻结 | 中文全量 |
|---|---|---|---|---|
| Epoch | 5 | 1 | 1 | 1 |
| 学习率 | 5e-4 | 1e-5 | 5e-4 | 1e-5 |
| `max_length` | 512 | 320 | 512 | 256 |
| 训练方式 | 只训分类头 | 全量微调 | 只训分类头 | 全量微调 |

分类头为 `Linear(2048, 37)`，解码使用约束 Viterbi。精确匹配要求 `(start,end,label)` 完全一致；包含匹配与 OpenAI `opf eval` 一致。

## 4. 复现

```bash
# 数据准备
python scripts/prepare_openpii_zh.py

# 六语言冻结与全量训练
python -m src.pii_train --config configs/pii_classifier_qwen35.yaml
python -m src.pii_train --config configs/pii_classifier_qwen35_all_full.yaml

# 中文冻结与全量训练
python -m src.pii_train --config configs/pii_classifier_qwen35_zh.yaml
python -m src.pii_train --config configs/pii_classifier_qwen35_zh_full.yaml

# 模型评估示例
python -m src.pii_eval   --model outputs/runs/<run>/checkpoints/final   --data data/val_zh.jsonl --max-length 512   --output outputs/eval_zh.json

# OpenAI 评估示例
python scripts/eval_openai_privacy_filter.py   --model outputs/openai_pf_zh   --data data/val_zh.jsonl --max-length 512   --label-scheme openai9 --output outputs/eval_openai_zh.json

# 数据链路检查
python scripts/verify_pipeline.py --scheme openai --max-length 512
python scripts/compute_ceiling.py --scheme openai --max-length 512   --data data/val_zh.jsonl
```
