"""PII 分类器推理脚本。

用法:
    # 单次推理
    python -m src.pii_infer --model outputs/pii_classifier/final \
        --text "My name is John Doe, email is john@example.com"

    # 交互式
    python -m src.pii_infer --model outputs/pii_classifier/final
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from src.pii_dataset import ID2LABEL, NUM_LABELS
from src.pii_model_qwen35 import Qwen35PIIModel
from src.viterbi import ConstrainedViterbiDecoder, TransitionBias, PresetBiases


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"




def viterbi_decode(
    logits: torch.Tensor,
    id2label: dict,
    bias: TransitionBias = None,
    attention_mask: torch.Tensor = None,
) -> list:
    """约束 Viterbi 解码：把 token 级 logits 转成连贯的 BIOES span。

    仿 OpenAI Privacy Filter：硬编码 BIOES 合法转移规则，只允许合法转移。

    Args:
        logits: [seq_len, num_labels]
        id2label: {id: label}
        bias: 偏置参数（默认全 0，平衡 precision/recall）
        attention_mask: [seq_len]，1=有效 token（可选）

    Returns:
        spans: [{"start": int, "end": int, "label": str, "text": str}, ...]
    """
    # 用约束 Viterbi 解码
    decoder = ConstrainedViterbiDecoder(num_labels=len(id2label), id2label=id2label)
    predicted_ids = decoder.decode(logits, bias=bias, attention_mask=attention_mask)
    predicted_labels = [id2label.get(i, "O") for i in predicted_ids]

    # 合并成 span
    spans = []
    current_span = None

    for i, label in enumerate(predicted_labels):
        if label == "O" or label == "-100":
            # 背景或忽略
            if current_span:
                spans.append(current_span)
                current_span = None
            continue

        # 解析 BIOES 前缀
        if "-" in label:
            prefix, entity = label.split("-", 1)
        else:
            prefix, entity = "O", label

        if prefix == "B":
            # 新 span 开始
            if current_span:
                spans.append(current_span)
            current_span = {"start": i, "end": i, "label": entity}
        elif prefix == "I":
            # 继续当前 span
            if current_span and current_span["label"] == entity:
                current_span["end"] = i
            else:
                # 不一致，结束当前 span，开始新 span
                if current_span:
                    spans.append(current_span)
                current_span = {"start": i, "end": i, "label": entity}
        elif prefix == "E":
            # 结束当前 span
            if current_span and current_span["label"] == entity:
                current_span["end"] = i
                spans.append(current_span)
                current_span = None
            else:
                # 不一致，作为单 token span
                spans.append({"start": i, "end": i, "label": entity})
        elif prefix == "S":
            # 单 token span
            if current_span:
                spans.append(current_span)
                current_span = None
            spans.append({"start": i, "end": i, "label": entity})

    # 处理末尾未闭合的 span
    if current_span:
        spans.append(current_span)

    return spans


def predict(model, tokenizer, text: str, device: str, max_length: int = 512,
            label_scheme: str = "openai") -> list:
    """对单条文本做 PII 检测。

    Args:
        model: PII 模型
        tokenizer: Qwen tokenizer
        text: 输入文本
        device: 设备
        max_length: 最大 token 长度
        label_scheme: 标签方案（"openai" / "meddies" / "financial"），必须与训练时一致

    Returns:
        spans: [{"start": int, "end": int, "label": str, "text": str}, ...]
    """
    # 标签体系由 label_scheme 决定。必须与训练时一致：openai 与 meddies 都是
    # 37 个 BIOES 标签且 B/I/E/S 连续排列，用错不会报错，但会把 id 21-24 的
    # id_number 输出成 PRIVATE_PHONE 这类语义错位的结果。
    from src.pii_dataset import build_label_map, get_label_scheme
    entity_labels, _ = get_label_scheme(label_scheme)
    _, id2label = build_label_map(entity_labels)

    # Tokenize
    encoding = tokenizer(
        text,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    offset_mapping = encoding["offset_mapping"][0].tolist()

    # 前向
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[0]  # [seq_len, num_labels]

    # Viterbi 解码（约束版，仿 OpenAI）
    token_spans = viterbi_decode(
        logits, id2label,
        bias=PresetBiases.default(),
        attention_mask=attention_mask[0] if attention_mask is not None else None,
    )

    # 转成字符级 span
    char_spans = []
    for span in token_spans:
        start_token = span["start"]
        end_token = span["end"]
        if start_token < len(offset_mapping) and end_token < len(offset_mapping):
            char_start = offset_mapping[start_token][0]
            char_end = offset_mapping[end_token][1]
            char_spans.append({
                "start": char_start,
                "end": char_end,
                "label": span["label"],
                "text": text[char_start:char_end],
            })

    return char_spans


def main():
    parser = argparse.ArgumentParser(description="PII 分类器推理")
    parser.add_argument("--model", type=str, required=True, help="模型路径")
    parser.add_argument("--text", type=str, default=None, help="单次推理的文本")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--label-scheme", type=str, default=None,
                        choices=["openai", "meddies", "financial"],
                        help="标签方案。默认从 checkpoint 的 pii_config.json 自动读取；"
                             "旧 checkpoint 无该字段时回退 openai。必须与训练时一致。")
    args = parser.parse_args()

    device = get_device()
    print(f"[device] {device}")

    # 加载模型和 tokenizer
    print(f"[load] 模型: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 加载 Qwen3.5 PII checkpoint。
    import json
    import os
    pii_config_path = os.path.join(args.model, "pii_config.json")
    backbone_path = args.model
    pii_config = {}
    if os.path.exists(pii_config_path):
        with open(pii_config_path, "r") as f:
            pii_config = json.load(f)
        backbone_path = pii_config.get("backbone_path", args.model)

    # 标签方案：命令行优先，否则取 checkpoint 记录；旧 checkpoint 无记录回退 openai。
    # 两套方案都是 37 个 BIOES 标签且 B/I/E/S 连续排列，用错不会报错，
    # 只会把 id_number 输出成 PRIVATE_PHONE 这类语义错位的结果，故强制交叉校验。
    from src.pii_dataset import get_label_scheme
    ckpt_scheme = pii_config.get("label_scheme")
    label_scheme = args.label_scheme or ckpt_scheme or "openai"
    if args.label_scheme and ckpt_scheme and args.label_scheme != ckpt_scheme:
        raise ValueError(
            f"--label-scheme={args.label_scheme} 与 checkpoint 记录的 "
            f"label_scheme={ckpt_scheme} 冲突，推理结果的标签语义会全部错位。"
        )
    if not ckpt_scheme:
        print(f"[warn] checkpoint 未记录 label_scheme（旧版本产出），按 {label_scheme} 推理。"
              f"若输出的标签名看起来不对，请显式指定 --label-scheme。")
    entity_labels, _ = get_label_scheme(label_scheme)
    num_labels = pii_config.get("num_labels") or (1 + len(entity_labels) * 4)
    ckpt_entity = pii_config.get("entity_labels")
    if ckpt_entity and list(ckpt_entity) != list(entity_labels):
        raise ValueError(
            f"标签顺序与 checkpoint 不一致：\n  ckpt={ckpt_entity}\n  当前={entity_labels}"
        )
    print(f"[infer] label_scheme={label_scheme}，{len(entity_labels)} 类 -> {num_labels} 个标签")

    print("[model] 使用 Qwen3.5 架构（Gated DeltaNet + Gated Attention）")
    model = Qwen35PIIModel.from_saved(args.model, num_labels=num_labels)

    model.to(device)
    model.eval()

    if args.text:
        # 单次推理
        spans = predict(model, tokenizer, args.text, device, args.max_length,
                        label_scheme=label_scheme)
        print("\n" + "=" * 60)
        print(f"输入: {args.text}")
        print("-" * 60)
        if spans:
            for span in spans:
                print(f"  [{span['label']}] {span['text']} ({span['start']}-{span['end']})")
        else:
            print("  未检测到 PII")
        print("=" * 60)
    else:
        # 交互式
        print("进入交互模式，输入 exit 或 Ctrl+C 退出")
        while True:
            try:
                text = input("\n>>> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n退出")
                break
            if not text or text.lower() in ("exit", "quit"):
                break
            spans = predict(model, tokenizer, text, device, args.max_length,
                            label_scheme=label_scheme)
            if spans:
                for span in spans:
                    print(f"  [{span['label']}] {span['text']}")
            else:
                print("  未检测到 PII")


if __name__ == "__main__":
    main()