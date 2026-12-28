# Qwen PII Filter

Qwen PII Filter 将 Qwen3.5-2B-Base 改造成双向 token 分类器，以字符级 PII span 训练 BIOES 标签，并通过约束 Viterbi 恢复实体边界。项目包含通用、中文医疗和中文金融实验，以及 OpenAI Privacy Filter 的同数据对照。

## 方法

- Backbone：Qwen3.5-2B-Base，18 层 Gated DeltaNet + 6 层 Gated Attention。
- 分类头：按标签体系替换为 37 或 117 个 BIOES 标签。
- 训练方式：冻结 backbone 或全量微调，支持长度分组 batching。
- 解码：带 BIOES 转移约束的 Viterbi。
- 评估：Token F1、精确匹配 Span F1、包含匹配 Span F1。

## Qwen3.5-2B 改造方式

原模型是自回归 Decoder，本项目保留其预训练 backbone，并做以下改造：

1. **混合 backbone**：保留 18 层 Gated DeltaNet 的自回归计算；将 6 层 Gated Attention 改为带 Banded 加性偏置的双向注意力。每个 token 在当前输入序列内都能利用左右两侧的上下文；以当前位置为中心，前后各 128 个 token 及自身获得 `+1` 偏置，其他位置偏置为 `0` 但仍参与注意力计算。
2. **替换输出头**：不再使用 LM head 预测下一个 token，改为 `Linear(hidden_size, num_labels)`，对每个 token 分类。通用和医疗使用 37 个标签，金融使用 117 个标签。
3. **字符 span 转 BIOES**：通过 tokenizer 的 `offset_mapping` 将字符级 PII span 对齐到 token，生成 `B/I/E/S/O` 标签；特殊 token 和 padding 使用 `-100`，不参与损失。
4. **约束解码**：推理时对 token logits 执行带 BIOES 转移约束的 Viterbi，再按 token offset 合并回字符级 PII span。

```text
输入文本
  → Qwen3.5-2B-Base 混合 backbone
     ├─ 18 × Gated DeltaNet：保持自回归
     └─ 6 × Gated Attention：全序列双向注意力 + Banded 加性偏置
  → Token 分类头 Linear(2048, 37 或 117)
  → BIOES 标签
  → 约束 Viterbi
  → 字符级 PII span
```

## 最终结果

以下均为精确匹配 Span F1；不同场景的标签体系和数据分布不同，不应直接横向比较。

| 场景 | 推荐模型 | Token F1 | 精确 Span F1 | 包含 Span F1 |
|---|---|---:|---:|---:|
| 通用中文 | `qwen35_zh_full` | 0.9987 | 0.9754 | 0.9877 |
| 300k 六语言 | `qwen35_all_full` | 0.9869 | 0.9424 | 0.9645 |
| 医疗 | `medical_full` | 0.9280 | 0.9051 | 0.9203 |
| 金融 | `financial_full` | 0.9168 | 0.8362 | 0.8755 |
| 金融 + 通用 | `finzh_full` | 0.9176 | 0.8324 | 0.8720 |

详细设置与 OpenAI 对照：

- [通用实验](PROJECT_RESULTS_SUMMARY.md)
- [医疗实验](MEDICAL_PII_RESULTS.md)
- [金融实验](FINANCIAL_PII_RESULTS.md)

## Hugging Face 数据与模型

### 数据集

中文金融最终清洗版：[`YitianCYT/qwen-pii-financial-zh`](https://huggingface.co/datasets/YitianCYT/qwen-pii-financial-zh)

| 配置 | 内容 |
|---|---|
| `financial` | 纯金融 train 10,488 / validation 616 / test 593，金融原生 29 类字符级 span |
| `financial_mixed` | 金融 + 通用 train 30,155 / validation 5,627 / test 593 |
| `general_validation` | 通用辅助验证集 5,011 篇 |

### Qwen3.5-2B-Base 模型（12 个）

| 场景与训练数据 | 全量微调 | 冻结 backbone，只训分类头 |
|---|---|---|
| 300k 六语言 | [`qwen-pii-300k-full`](https://huggingface.co/YitianCYT/qwen-pii-300k-full) | [`qwen-pii-300k-frozen`](https://huggingface.co/YitianCYT/qwen-pii-300k-frozen) |
| openpii 中文 | [`qwen-pii-zh-full`](https://huggingface.co/YitianCYT/qwen-pii-zh-full) | [`qwen-pii-zh-frozen`](https://huggingface.co/YitianCYT/qwen-pii-zh-frozen) |
| 纯医疗 | [`qwen-pii-medical-full`](https://huggingface.co/YitianCYT/qwen-pii-medical-full) | [`qwen-pii-medical-frozen`](https://huggingface.co/YitianCYT/qwen-pii-medical-frozen) |
| 医疗 + 通用 | [`qwen-pii-medzh-full`](https://huggingface.co/YitianCYT/qwen-pii-medzh-full) | [`qwen-pii-medzh-frozen`](https://huggingface.co/YitianCYT/qwen-pii-medzh-frozen) |
| 纯金融 | [`qwen-pii-financial-full`](https://huggingface.co/YitianCYT/qwen-pii-financial-full) | [`qwen-pii-financial-frozen`](https://huggingface.co/YitianCYT/qwen-pii-financial-frozen) |
| 金融 + 通用 | [`qwen-pii-finzh-full`](https://huggingface.co/YitianCYT/qwen-pii-finzh-full) | [`qwen-pii-finzh-frozen`](https://huggingface.co/YitianCYT/qwen-pii-finzh-frozen) |

### OpenAI Privacy Filter 对照模型（12 个）

| 场景与训练数据 | 全量微调 | 只训分类头 |
|---|---|---|
| 300k 六语言 | [`openai-pii-300k-full`](https://huggingface.co/YitianCYT/openai-pii-300k-full) | [`openai-pii-300k-head`](https://huggingface.co/YitianCYT/openai-pii-300k-head) |
| openpii 中文 | [`openai-pii-zh-full`](https://huggingface.co/YitianCYT/openai-pii-zh-full) | [`openai-pii-zh-head`](https://huggingface.co/YitianCYT/openai-pii-zh-head) |
| 纯医疗 | [`openai-pii-medical-full`](https://huggingface.co/YitianCYT/openai-pii-medical-full) | [`openai-pii-medical-head`](https://huggingface.co/YitianCYT/openai-pii-medical-head) |
| 医疗 + 通用 | [`openai-pii-medzh-full`](https://huggingface.co/YitianCYT/openai-pii-medzh-full) | [`openai-pii-medzh-head`](https://huggingface.co/YitianCYT/openai-pii-medzh-head) |
| 纯金融 | [`openai-pii-financial-full`](https://huggingface.co/YitianCYT/openai-pii-financial-full) | [`openai-pii-financial-frozen`](https://huggingface.co/YitianCYT/openai-pii-financial-frozen) |
| 金融 + 通用 | [`openai-pii-finzh-full`](https://huggingface.co/YitianCYT/openai-pii-finzh-full) | [`openai-pii-finzh-frozen`](https://huggingface.co/YitianCYT/openai-pii-finzh-frozen) |

OpenAI 通用与医疗的冻结版本使用 `head` 后缀，金融使用 `frozen` 后缀，均表示只训练分类头。各模型仓库的 Model Card 记录 backbone、训练方式、`max_length`、Viterbi 配置和最终指标；冻结 Qwen 模型还需按 Model Card 准备对应 backbone。

## 安装

建议使用 Python 3.10 或 3.11：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

CUDA 环境请安装与驱动匹配的 PyTorch。金融离线翻译所需的 vLLM 是可选依赖，核心训练、评估和 CPU 测试不需要 vLLM。

## 数据格式

```json
{
  "id": "example_0",
  "source_text": "客户张三的联系电话是13800138000。",
  "privacy_mask": [
    {"label": "name", "start": 2, "end": 4, "value": "张三"},
    {"label": "phone_number", "start": 10, "end": 21, "value": "13800138000"}
  ]
}
```

`start/end` 为左闭右开的 Python 字符偏移，`value` 必须与 `source_text[start:end]` 完全一致。`examples/` 仅包含人工构造的示例。原始数据、生成数据、日志和 checkpoint 不进入 Git。

## 训练与评估

```bash
# 通用中文全量微调
python -m src.pii_train --config configs/pii_classifier_qwen35_zh_full.yaml

# 医疗全量微调
python -m src.pii_train --config configs/pii_classifier_qwen35_medical_full.yaml

# 金融全量微调
python -m src.pii_train --config configs/pii_classifier_qwen35_financial_full.yaml

# 金融 test 评估
FIN_DATA=data/test_financial.jsonl bash scripts/eval_financial.sh   outputs/runs/financial_full/checkpoints/final 1024 financial default
```

配置默认使用公开 Hugging Face 模型 ID，也可以替换为本地模型路径。

## 标签体系

- 通用：项目 9 类，含 `OTHER`；OpenAI 对照使用原生 8 类并排除 `OTHER`。
- 医疗：Meddies 9 类；OpenAI 对照时排除 `company_name`。
- 金融：Gretel 原生 29 类；公平对照时先进行原生 Viterbi，再投影到 OpenAI 8 类并排除 `company`。

精确匹配要求 `(start, end, label)` 完全相同；包含匹配与 OpenAI `opf eval` 口径一致。

## 测试

```bash
python -m unittest discover -s tests -v
python scripts/test_financial_data.py
python scripts/test_gretel_finance_zh.py
python scripts/test_gretel_finance_audit.py
```

CI 运行 CPU 测试，完整训练与评估在目标 GPU 环境执行。

## 目录

```text
src/        Qwen3.5 模型、标签、数据、训练、评估与 Viterbi
scripts/    数据准备、OpenAI 微调、评估和验证工具
configs/    正式实验配置
tests/      CPU 回归测试
examples/   人工构造的无真实 PII 示例
```

## 使用说明

金融文本包含合成数据的中文翻译，医疗与通用数据也包含合成文本。部署前应在目标业务数据上独立评估。使用基础模型和数据集时，请遵循各自的许可与引用要求。
