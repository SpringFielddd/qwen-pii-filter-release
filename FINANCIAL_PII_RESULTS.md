# 中文金融场景 PII 检测结果

本文记录中文金融场景的数据、正式实验配置、独立 test 结果和 OpenAI 对照。金融主结果使用原生 29 类与 `max_length=1024`。

## 1. 最终结果

### 1.1 Qwen3.5-2B-Base

金融指标来自 `test_financial` 593 篇独立测试集；通用指标来自 5,011 篇通用验证集。

| 实验 | 训练数据 | 训练方式 | 金融 Token F1 | 金融精确 F1 | 金融包含 F1 | 通用精确 F1 | 通用包含 F1 |
|---|---|---|---:|---:|---:|---:|---:|
| `financial_frozen` | 纯金融 | 只训分类头 | 0.8787 | 0.7591 | 0.8167 | 0.2525 | 0.4221 |
| **`financial_full`** | 纯金融 | **全量微调** | **0.9168** | **0.8362** | **0.8755** | 0.4219 | 0.5079 |
| `finzh_frozen` | 金融 + 通用 | 只训分类头 | 0.8674 | 0.7434 | 0.8032 | 0.9138 | 0.9440 |
| **`finzh_full`** | 金融 + 通用 | **全量微调** | **0.9176** | 0.8324 | 0.8720 | **0.9651** | **0.9767** |

纯金融全量模型取得最高金融精确 F1；混训全量模型仅低 0.38 点，同时显著提升通用能力。

### 1.2 OpenAI 同数据对照

Qwen 先按金融原生 117 个 BIOES 标签解码，再投影到 OpenAI 8 类；真值采用相同映射。下表为精确 / 包含匹配 Span F1。

| 训练数据与方式 | Qwen（OpenAI 8 类投影） | OpenAI 原生 8 类 | 差值（Qwen − OpenAI） |
|---|---:|---:|---:|
| 纯金融，只训分类头 | 0.7931 / 0.8532 | 0.5773 / 0.6582 | +21.58 / +19.50 |
| **纯金融，全量微调** | **0.8614 / 0.9007** | 0.5838 / 0.6592 | **+27.75 / +24.16** |
| 金融 + 通用，只训分类头 | 0.7752 / 0.8419 | 0.5072 / 0.6051 | +26.79 / +23.67 |
| **金融 + 通用，全量微调** | **0.8585 / 0.8986** | 0.5266 / 0.6315 | **+33.19 / +26.71** |

混训全量模型的通用 OpenAI 8 类精确 F1 为 Qwen **0.9757**、OpenAI **0.6971**。

金融 test 有 3,479 个原生 span，其中 `company` 为 725 个，占 20.84%。OpenAI 8 类对照中双方均排除这些 span，剩余 2,754 个；原生 29 类结果完整保留 `company`。

## 2. 数据与标签

金融源数据为 Gretel Financial PII 英文合成样本，经 Qwen2.5-14B-Instruct 翻译为中文，并由程序恢复文本与字符 offset。

最终清洗版数据已发布为 [`YitianCYT/qwen-pii-financial-zh`](https://huggingface.co/datasets/YitianCYT/qwen-pii-financial-zh)，提供 `financial`、`financial_mixed` 和 `general_validation` 三种加载配置。数据格式、标签映射、来源许可和划分说明见该仓库的 Dataset Card。

| 文件 | 文档数 | span 数 | 用途 |
|---|---:|---:|---|
| `train_financial.jsonl` | 10,488 | 61,261 | 纯金融训练集 |
| `val_financial.jsonl` | 616 | 3,603 | 金融验证集 |
| `test_financial.jsonl` | 593 | 3,479 | 独立金融测试集 |
| `train_finzh.jsonl` | 30,155 | 189,027 | 金融 + 通用训练集 |
| `val_finzh.jsonl` | 5,627 | 35,868 | 混训验证集 |
| `val_financial_general.jsonl` | 5,011 | 32,265 | 通用辅助验证集 |

金融原生 29 类形成 117 个 BIOES 标签。混训时，通用标签先映射到金融 29 类；OpenAI 对照时再映射到其原生 8 类。

## 3. 训练配置

| 配置 | Qwen 冻结 | Qwen 全量 | OpenAI 冻结 | OpenAI 全量 |
|---|---:|---:|---:|---:|
| Epoch | 1 | 1 | 1 | 1 |
| Batch | 4 | 1 | 4 | 1 |
| 梯度累积 | 1 | 8 | 1 | 8 |
| 学习率 | 1e-3 | 1e-5 | 1e-4 | 1e-5 |
| `max_length` | 1024 | 1024 | 1024 | 1024 |
| 标签空间 | 金融 29 类 | 金融 29 类 | OpenAI 8 类 | OpenAI 8 类 |

冻结 Qwen 模型评估使用 `high_precision` Viterbi 偏置，全量 Qwen 与 OpenAI 使用默认偏置。

## 4. 模型选择与复现

- 只处理金融文本：[`qwen-pii-financial-full`](https://huggingface.co/YitianCYT/qwen-pii-financial-full)
- 金融与通用混合流量：[`qwen-pii-finzh-full`](https://huggingface.co/YitianCYT/qwen-pii-finzh-full)

```bash
# 数据准备与独立 validation/test 划分
python scripts/prepare_financial_zh.py
python scripts/split_financial_validation.py
python scripts/test_financial_data.py

# Qwen 训练
bash scripts/run_financial_experiments.sh run qwen_financial_frozen 0
bash scripts/run_financial_experiments.sh run qwen_financial_full 1
bash scripts/run_financial_experiments.sh run qwen_finzh_frozen 2
bash scripts/run_financial_experiments.sh run qwen_finzh_full 3

# OpenAI 训练
bash scripts/run_financial_experiments.sh run openai_financial_frozen 4
bash scripts/run_financial_experiments.sh run openai_financial_full 5
bash scripts/run_financial_experiments.sh run openai_finzh_frozen 6
bash scripts/run_financial_experiments.sh run openai_finzh_full 7

# Qwen 评估示例
FIN_DATA=data/test_financial.jsonl bash scripts/eval_financial.sh   outputs/runs/financial_full/checkpoints/final 1024 financial default

# OpenAI 评估示例
FIN_DATA=data/test_financial.jsonl bash scripts/eval_openai_financial.sh   outputs/openai_pf_financial_full 1024
```
