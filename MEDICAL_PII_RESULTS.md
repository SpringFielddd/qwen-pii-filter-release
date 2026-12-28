# 中文医疗场景 PII 检测结果

本文记录中文医疗场景的正式实验配置、最终指标和 OpenAI 对照。主评估使用 Meddies 9 类与 `max_length=6144`。

## 1. 最终结果

### 1.1 Qwen3.5-2B-Base

| 实验 | 训练数据 | 训练方式 | 医疗 Token F1 | 医疗精确 F1 | 医疗包含 F1 | 通用精确 F1 | 通用包含 F1 |
|---|---|---|---:|---:|---:|---:|---:|
| `medical_frozen` | 纯医疗 | 只训分类头 | 0.8872 | 0.8527 | 0.8770 | 0.4691 | 0.6646 |
| `medzh_frozen` | 医疗 + 通用 | 只训分类头 | 0.8838 | 0.8443 | 0.8703 | 0.8840 | 0.9471 |
| **`medical_full`** | 纯医疗 | **全量微调** | **0.9280** | **0.9051** | **0.9203** | 0.6447 | 0.8253 |
| **`medzh_full`** | 医疗 + 通用 | **全量微调** | **0.9302** | **0.9042** | **0.9193** | **0.9769** | **0.9885** |

纯医疗全量模型取得最高医疗精确 F1；混训全量模型仅低 0.09 点，同时具有更强的通用 PII 能力。

### 1.2 OpenAI 同数据对照

下表为医疗集的精确 / 包含匹配 Span F1。

| 训练数据与方式 | Qwen | OpenAI | 差值（Qwen − OpenAI） |
|---|---:|---:|---:|
| 纯医疗，只训分类头 | 0.8527 / 0.8770 | 0.7195 / 0.7547 | +13.32 / +12.23 |
| **纯医疗，全量微调** | **0.9051 / 0.9203** | 0.8790 / 0.8989 | **+2.60 / +2.14** |
| 医疗 + 通用，只训分类头 | 0.8443 / 0.8703 | 0.6939 / 0.7318 | +15.04 / +13.85 |
| **医疗 + 通用，全量微调** | **0.9042 / 0.9193** | 0.8753 / 0.8957 | **+2.89 / +2.36** |

混训全量模型的通用集精确 F1 为 Qwen **0.9769**、OpenAI **0.9393**。

OpenAI 对照使用原生 8 类，并排除无对应标签的 `company_name`；Qwen 主结果保留完整 Meddies 9 类。

## 2. 数据与标签

| 文件 | 文档数 | span 数 | 内容 |
|---|---:|---:|---|
| `train_medical.jsonl` | 37,629 | 784,833 | 纯医疗训练集 |
| `val_medical.jsonl` | 4,305 | 90,682 | 医疗 held-out |
| `train_general.jsonl` | 19,524 | 113,831 | 通用中文训练集 |
| `val_general.jsonl` | 4,972 | 28,759 | 通用中文验证集 |
| `train_medzh.jsonl` | 57,153 | 898,664 | 医疗 + 通用训练集 |
| `val_medzh.jsonl` | 9,277 | 119,441 | 混训验证集 |

Meddies 按 `uid` 的 MD5 分桶，10% 作为 held-out。9 类标签为 `address`、`company_name`、`date`、`email_address`、`human_name`、`id_number`、`phone_number`、`private_url` 和 `secret`，对应 37 个 BIOES 标签。

## 3. 训练配置

| 配置 | 冻结 backbone | 全量微调 |
|---|---|---|
| Epoch | 1 | 1 |
| Batch | 4 | 1 |
| 梯度累积 | 1 | 8 |
| `max_length` | 6144 | 6144 |
| Gradient checkpointing | 否 | 是 |
| 标签空间 | Meddies 9 类 | Meddies 9 类 |

OpenAI 冻结实验使用 batch 4，全量实验使用 batch 1 与梯度累积；输出始终为原生 8 类、33 个 BIOES 标签。

## 4. 模型选择与复现

- 只处理医疗文本：[`qwen-pii-medical-full`](https://huggingface.co/YitianCYT/qwen-pii-medical-full)
- 医疗与通用混合流量：[`qwen-pii-medzh-full`](https://huggingface.co/YitianCYT/qwen-pii-medzh-full)

```bash
# 数据准备
python scripts/download_meddies.py
python scripts/prepare_meddies_zh.py

# 训练
python -m src.pii_train --config configs/pii_classifier_qwen35_medical_frozen.yaml
python -m src.pii_train --config configs/pii_classifier_qwen35_medical_full.yaml
python -m src.pii_train --config configs/pii_classifier_qwen35_medzh_frozen.yaml
python -m src.pii_train --config configs/pii_classifier_qwen35_medzh.yaml

# 医疗与通用双数据集评估
bash scripts/eval_medical.sh outputs/runs/medical_full/checkpoints/final 6144
bash scripts/eval_medical.sh outputs/runs/medzh_full/checkpoints/final 6144

# 数据链路检查
python scripts/verify_pipeline.py --scheme meddies --max-length 6144
python scripts/compute_ceiling.py --scheme meddies --max-length 6144   --data data/val_medical.jsonl
```
