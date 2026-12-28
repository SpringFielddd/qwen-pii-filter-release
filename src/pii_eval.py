"""PII 分类器评估脚本（改进版）。

计算 precision / recall / F1，支持：
1. Token 级评估：每个 token 的分类是否正确
2. Span 级评估：完整的 PII span 是否被正确识别（更严格）
3. 按类别统计：每个实体类别单独的 precision / recall / F1
4. 数据来源：支持 ai4privacy 的 validation split（避免和训练数据重叠）

用法:
    # 用本地 JSONL 文件评估
    python -m src.pii_eval --model outputs/pii_classifier/best \
        --data data/eval.jsonl \
        --output outputs/eval_report.json

    # 直接从 ai4privacy validation split 评估
    python -m src.pii_eval --model outputs/pii_classifier/best \
        --use-hf-validation --num-samples 200 \
        --output outputs/eval_report.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer

from src.pii_dataset import (
    ID2LABEL, LABEL2ID, NUM_LABELS, ENTITY_LABELS,
    char_span_to_token_labels,
)
# 解码函数已收敛到 src/pii_labels（与编码函数 char_span_to_token_labels 同源），
# 这里 re-export 以保持 pii_train / eval_openai_privacy_filter /
# finetune_openai_privacy_filter 既有的 `from src.pii_eval import
# _labels_to_char_spans` 引用路径不变。
# 切勿在此重新实现：曾因各处独立实现（少了首尾空白剥离）导致天花板被低估
# 13 个点（id_number 82.66% vs 实际 96.37%）。
from src.pii_labels import _labels_to_char_spans  # noqa: F401
# 指标函数已收敛到 src/pii_metrics（纯函数、无 torch 依赖），这里 re-export 以保持
# `from src.pii_eval import span_level_metrics` 引用路径不变。
# 抽出的动机：让评测与 scripts/compute_ceiling.py 的理论上限共用同一套比对代码，
# 避免两者口径漂移（详见 src/pii_metrics.py 模块注释）。
from src.pii_metrics import (  # noqa: F401
    _compute_prf,
    per_category_metrics,
    span_level_metrics,
    span_level_metrics_containment,
    token_level_metrics,
)
from src.pii_model_qwen35 import Qwen35PIIModel
from src.pii_infer import predict


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# 指标函数（_compute_prf / token_level_metrics / span_level_metrics /
# span_level_metrics_containment / per_category_metrics）的实现见 src/pii_metrics.py，
# 已由文件顶部 re-export。


def load_hf_validation_data(num_samples: int = 200, languages: list = None,
                            data_dir: str = None) -> list:
    """从 ai4privacy validation split 加载评估数据。

    Args:
        num_samples: 加载样本数
        languages: 语言过滤
        data_dir: 本地 JSONL 数据目录（如果指定，优先从本地加载）
    """
    from pathlib import Path

    # 如果指定了本地数据目录，优先从本地加载
    if data_dir:
        data_dir = Path(data_dir)
        jsonl_path = data_dir / "val_en.jsonl"
        if jsonl_path.exists():
            print(f"[data] 从本地加载 {jsonl_path}...")
            records = []
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    records.append(json.loads(line))
                    if len(records) >= num_samples:
                        break
            print(f"[data] 加载 {len(records)} 条 validation 样本")
            return records
        else:
            print(f"[warn] 本地文件 {jsonl_path} 不存在，回退到 HuggingFace 加载")

    # 从 HuggingFace 加载
    from datasets import load_dataset

    print(f"[data] 从 ai4privacy validation split 加载 {num_samples} 条样本...")
    ds = load_dataset("ai4privacy/pii-masking-300k", split="validation", streaming=True)

    records = []
    for row in ds:
        if languages and row.get("language") not in languages:
            continue
        records.append({
            "source_text": row["source_text"],
            "privacy_mask": row["privacy_mask"],
        })
        if len(records) >= num_samples:
            break

    print(f"[data] 加载 {len(records)} 条 validation 样本")
    return records


def load_jsonl_data(path: str) -> list:
    """从本地 JSONL 文件加载评估数据。"""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def evaluate_model(model, tokenizer, eval_data: list, device: str,
                   max_length: int = 512, label_scheme: str = "openai",
                   merge_address: bool = False,
                   merge_adjacent: bool = False,
                   project_to_eight: bool = False,
                   bias_preset: str = "default") -> dict:
    """评估模型，返回完整报告。

    Args:
        label_scheme: "openai"（9 大类）或 "meddies"（医疗 9 类）。必须与训练时一致，
            否则标签 id 与解码结果全部错位。
        merge_address: 真值是否需合并地址碎片。数据准备阶段已合并则保持 False；
            直接评测未合并的 openpii 原始数据时需置 True，否则地址粒度与模型口径不一致。
        merge_adjacent: 真值是否需合并紧邻同类 span。**默认 False 以保持历史数字
            可复现**（README 记录的 0.9754 等均为 False 口径）。开启可消除非法 BIOES
            序列造成的必然 FP/FN，实测使 val_zh 精确匹配上限 0.9690 -> 0.9700。
    """
    model.eval()

    from src.pii_dataset import (build_label_map, get_label_scheme,
                                 merge_address_fragments, merge_adjacent_spans)
    from src.pii_labels import (EIGHT_CLASS_LABELS, project_token_labels_to_eight,
                                to_eight_class_mask)
    if project_to_eight and label_scheme != "financial":
        raise ValueError("--project-to-eight 目前仅支持 financial 标签方案")

    entity_labels, entity_mapping = get_label_scheme(label_scheme)
    label2id, id2label = build_label_map(entity_labels)
    num_labels = len(label2id)
    # 模型始终按原标签体系解码；指标可选择投影到 OpenAI 8 类。
    metric_label2id, metric_id2label = (
        build_label_map(EIGHT_CLASS_LABELS) if project_to_eight else (label2id, id2label)
    )
    metric_entity_mapping = None if project_to_eight else entity_mapping
    addr_label = ("address" if label_scheme == "meddies" else
                  "street_address" if label_scheme == "financial" else "PRIVATE_ADDRESS")
    metric_addr_label = "private_address" if project_to_eight else addr_label
    print(f"[eval] label_scheme={label_scheme}，{len(entity_labels)} 类 / {num_labels} 个 BIOES 标签"
          f"{'，输出投影=OpenAI 8类' if project_to_eight else ''}"
          f"{'，真值地址碎片合并=on' if merge_address else ''}")

    # token 级标签按样本分组保存（而非扁平 extend），这样才能按语言切片重算指标
    all_true_labels = []
    all_pred_labels = []
    all_true_spans = []
    all_pred_spans = []
    all_languages = []

    # 解码器与偏置只创建一次（原实现在循环内每条样本都重建）
    from src.viterbi import ConstrainedViterbiDecoder, PresetBiases, TransitionBias
    decoder = ConstrainedViterbiDecoder(num_labels=num_labels, id2label=id2label)
    if bias_preset == "default":
        decode_bias = PresetBiases.default()
    elif bias_preset == "high_recall":
        decode_bias = TransitionBias(span_entry=1.0, span_continuation=1.0)
    elif bias_preset == "high_precision":
        decode_bias = TransitionBias(span_entry=-1.0, span_closure=1.0)
    else:
        raise ValueError(f"未知 bias_preset: {bias_preset}")

    for idx, record in enumerate(eval_data):
        text = record["source_text"]
        true_mask = record["privacy_mask"]
        if project_to_eight:
            true_mask = to_eight_class_mask(true_mask, scheme="financial")

        # 真实标签（token 级）；模型预测标签仍按原生金融体系解码。
        _, true_labels, _ = char_span_to_token_labels(
            text, true_mask, tokenizer, max_length=max_length,
            label2id=metric_label2id, entity_mapping=metric_entity_mapping,
        )

        # 一次 tokenize + 一次前向 + 一次 Viterbi 解码。
        # 原实现还额外调用 predict()（内部又跑一遍前向 + Viterbi），
        # 相当于每条样本算两次，这是评估耗时翻倍的原因。
        encoding = tokenizer(
            text, return_offsets_mapping=True,
            truncation=True, max_length=max_length, return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(device)
        attn = encoding["attention_mask"].to(device)
        offset_mapping = encoding["offset_mapping"][0].tolist()

        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attn).logits[0]

        pred_labels = decoder.decode(
            logits,
            bias=decode_bias,
            attention_mask=attn[0] if attn is not None else None,
        )

        # 字符级 span 直接从 pred_labels 合并，不再重复推理。
        # 公平对照时，先完成金融 117 标签 Viterbi，再投影为 OpenAI 8 类。
        if project_to_eight:
            pred_labels = project_token_labels_to_eight(pred_labels, id2label, scheme="financial")
        pred_spans = _labels_to_char_spans(pred_labels, metric_id2label, offset_mapping, text)

        all_true_labels.append(true_labels)
        all_pred_labels.append(pred_labels)
        # val_all.jsonl 带 language 字段；val_en / val_zh 没有，统一记为 unknown
        all_languages.append(record.get("language") or "unknown")

        # 真实 span（映射到目标标签体系）
        true_spans = []
        for m in true_mask:
            label = m["label"]
            if metric_entity_mapping is not None:
                # 未知标签 identity 透传，兼容已是目标体系命名的数据。
                label = metric_entity_mapping.get(label, label)
                if label is None or f"B-{label}" not in metric_label2id:
                    continue  # 跳过不在标签空间内的实体
            true_spans.append({"start": m["start"], "end": m["end"], "label": label})
        if merge_address:
            true_spans = merge_address_fragments(true_spans, text,
                                                 address_label=metric_addr_label)
        # 与训练侧 PIIDataset._prepare_mask 同口径。默认关闭以保持历史数字可复现：
        # 开启会改变真值 span，使 val_zh 精确匹配上限 0.9690 -> 0.9700。
        if merge_adjacent:
            true_spans, _ = merge_adjacent_spans(true_spans, text)
        # 按样本分组保存，避免跨样本去重导致 span 指标虚高
        all_true_spans.append(true_spans)
        all_pred_spans.append(pred_spans)

        if (idx + 1) % 20 == 0:
            print(f"  已评估 {idx + 1}/{len(eval_data)} 条...")

    # 汇总指标
    # token 级指标要扁平列表；按样本分组只是为了支持后面的按语言切片
    flat_true_labels = [t for sub in all_true_labels for t in sub]
    flat_pred_labels = [p for sub in all_pred_labels for p in sub]

    report = {
        "num_samples": len(eval_data),
        "num_true_spans": sum(len(x) for x in all_true_spans),
        "num_pred_spans": sum(len(x) for x in all_pred_spans),
        "token_level": token_level_metrics(flat_true_labels, flat_pred_labels),
        "span_level": span_level_metrics(all_true_spans, all_pred_spans),
        # 官方口径（包含匹配），用于与 OpenAI 报告的数字直接对照
        "span_level_containment": span_level_metrics_containment(
            all_true_spans, all_pred_spans
        ),
        "per_category": per_category_metrics(all_true_spans, all_pred_spans),
    }

    # 按语言分组统计（val_all.jsonl 带 language 字段时会输出 6 种语言）
    languages = sorted(set(all_languages))
    if languages != ["unknown"]:
        per_language = {}
        for lang in languages:
            idxs = [i for i, lg in enumerate(all_languages) if lg == lang]
            lt = [t for i in idxs for t in all_true_labels[i]]
            lp = [p for i in idxs for p in all_pred_labels[i]]
            ts = [all_true_spans[i] for i in idxs]
            ps = [all_pred_spans[i] for i in idxs]
            per_language[lang] = {
                "num_samples": len(idxs),
                "num_true_spans": sum(len(x) for x in ts),
                "num_pred_spans": sum(len(x) for x in ps),
                "token_level": token_level_metrics(lt, lp),
                "span_level": span_level_metrics(ts, ps),
                "span_level_containment": span_level_metrics_containment(ts, ps),
                "per_category": per_category_metrics(ts, ps),
            }
        report["per_language"] = per_language

    return report


def print_report(report: dict):
    """打印评估报告。"""
    tl = report["token_level"]
    sl = report["span_level"]

    print("\n" + "=" * 70)
    print("评估结果")
    print("=" * 70)
    print(f"样本数: {report['num_samples']}")
    print(f"真实 span 数: {report['num_true_spans']}")
    print(f"预测 span 数: {report['num_pred_spans']}")
    print()
    print("─" * 70)
    print("Token 级指标 (micro-average):")
    print(f"  Precision: {tl['precision']:.4f}")
    print(f"  Recall:    {tl['recall']:.4f}")
    print(f"  F1:        {tl['f1']:.4f}")
    print(f"  TP: {tl['tp']}, FP: {tl['fp']}, FN: {tl['fn']}")
    print()
    print("─" * 70)
    print("Span 级指标 (本项目口径：边界+标签完全匹配):")
    print(f"  Precision: {sl['precision']:.4f}")
    print(f"  Recall:    {sl['recall']:.4f}")
    print(f"  F1:        {sl['f1']:.4f}")
    print(f"  TP: {sl['tp']}, FP: {sl['fp']}, FN: {sl['fn']}")
    print()
    sc = report.get("span_level_containment")
    if sc:
        print("─" * 70)
        print("Span 级指标 (OpenAI 官方口径：包含匹配，P/R 各用独立 TP 集合):")
        print(f"  Precision: {sc['precision']:.4f}  (预测被真值包含即算 TP)")
        print(f"  Recall:    {sc['recall']:.4f}  (真值被预测包含即算 TP)")
        print(f"  F1:        {sc['f1']:.4f}")
        print(f"  TP_p: {sc['tp_precision']}, FP: {sc['fp']}, "
              f"TP_r: {sc['tp_recall']}, FN: {sc['fn']}")
        print(f"  → 比精确匹配高 {sc['f1'] - sl['f1']:+.4f}")
        print()
    print("─" * 70)
    print("按类别 Span 级指标:")
    print(f"  {'类别':<20s} {'P':>8s} {'R':>8s} {'F1':>8s} {'Support':>8s}")
    print("  " + "-" * 56)

    # 按 support 降序排列
    sorted_cats = sorted(
        report["per_category"].items(),
        key=lambda x: x[1]["support"],
        reverse=True,
    )
    for label, m in sorted_cats:
        print(
            f"  {label:<20s} {m['precision']:>8.4f} {m['recall']:>8.4f} "
            f"{m['f1']:>8.4f} {m['support']:>8d}"
        )

    # 按语言分组（只有多语言验证集才会输出）
    per_lang = report.get("per_language")
    if per_lang and len(per_lang) > 1:
        print()
        print("─" * 70)
        print("按语言指标:")
        print(f"  {'语言':<12s} {'样本':>7s} {'真实span':>9s} "
              f"{'TokenF1':>9s} {'SpanF1精确':>11s} {'SpanF1包含':>11s}")
        print("  " + "-" * 64)
        for lang, m in sorted(per_lang.items(),
                              key=lambda x: -x[1]["num_samples"]):
            print(f"  {lang:<12s} {m['num_samples']:>7d} {m['num_true_spans']:>9d} "
                  f"{m['token_level']['f1']:>9.4f} "
                  f"{m['span_level']['f1']:>11.4f} "
                  f"{m['span_level_containment']['f1']:>11.4f}")
        print("  " + "-" * 64)
        print(f"  {'全部':<12s} {report['num_samples']:>7d} "
              f"{report['num_true_spans']:>9d} {tl['f1']:>9.4f} "
              f"{sl['f1']:>11.4f} {(sc['f1'] if sc else 0):>11.4f}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="PII 分类器评估（改进版）")
    parser.add_argument("--model", type=str, required=True, help="模型路径")
    parser.add_argument("--data", type=str, default=None, help="本地评估数据（JSONL）")
    parser.add_argument("--use-hf-validation", action="store_true",
                        help="使用 ai4privacy validation split")
    parser.add_argument("--num-samples", type=int, default=200,
                        help="HF validation 评估样本数（默认 200）")
    parser.add_argument("--languages", nargs="+", default=["English"],
                        help="评估语言（默认 English）")
    parser.add_argument("--output", type=str, default=None, help="评估报告输出路径")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--data-dir", type=str, default=None,
                        help="本地 JSONL 数据目录（优先从本地加载）")
    parser.add_argument("--label-scheme", type=str, default=None,
                        choices=["openai", "meddies", "financial"],
                        help="标签方案。默认从 checkpoint 的 pii_config.json 自动读取；"
                             "旧 checkpoint 无此字段时回退 openai。"
                             "必须与训练时一致，否则 37 个标签 id 语义全错位。")
    parser.add_argument("--project-to-eight", action="store_true",
                        help="金融 29 类解码后投影到 OpenAI 8 类，用于公平对照。")
    parser.add_argument("--bias-preset", choices=["default", "high_recall", "high_precision"],
                        default="default", help="Viterbi 偏置预设")
    parser.add_argument("--merge-adjacent", action="store_true",
                        help="评测前合并真值中紧邻的同类 span（修 BIOES 非法转移）。"
                             "默认关闭以保持历史数字可复现；由 prepare_meddies_zh.py "
                             "生成的数据已在落盘前完成合并，无需开启。")
    parser.add_argument("--merge-address", action="store_true",
                        help="评测前把真值的地址碎片合并成整体 address span。"
                             "仅在直接评测未合并的 openpii 原始数据（如 val_zh.jsonl）"
                             "且模型用 meddies 方案训练时需要。")
    args = parser.parse_args()

    # 数据加载方式二选一
    if args.use_hf_validation:
        eval_data = load_hf_validation_data(
            num_samples=args.num_samples,
            languages=args.languages,
            data_dir=args.data_dir,
        )
    elif args.data:
        print(f"[data] 加载本地数据: {args.data}")
        eval_data = load_jsonl_data(args.data)
        print(f"[data] 加载 {len(eval_data)} 条样本")
    else:
        raise ValueError("请指定 --data 或 --use-hf-validation")

    device = get_device()
    print(f"[device] {device}")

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

    # 标签方案：命令行优先，否则取 checkpoint 记录；旧 checkpoint 无记录则回退 openai。
    # openai 与 meddies 都是 37 个 BIOES 标签，数量一致但 id 语义完全不同，
    # 用错不会报错、只会得到一份看似正常实则全错的报告，故这里强制交叉校验。
    from src.pii_dataset import get_label_scheme
    ckpt_scheme = pii_config.get("label_scheme")
    label_scheme = args.label_scheme or ckpt_scheme or "openai"
    if args.label_scheme and ckpt_scheme and args.label_scheme != ckpt_scheme:
        raise ValueError(
            f"--label-scheme={args.label_scheme} 与 checkpoint 记录的 "
            f"label_scheme={ckpt_scheme} 冲突。标签 id 语义不同，"
            f"混用会得到完全错误的指标。请确认要评测的是哪个模型。"
        )
    if not ckpt_scheme:
        print(f"[warn] checkpoint 未记录 label_scheme（旧版本产出），"
              f"按 {label_scheme} 评估。若结果异常请显式指定 --label-scheme。")
    else:
        print(f"[eval] checkpoint label_scheme={ckpt_scheme}")

    entity_labels, _ = get_label_scheme(label_scheme)
    num_labels = pii_config.get("num_labels") or (1 + len(entity_labels) * 4)
    ckpt_entity = pii_config.get("entity_labels")
    if ckpt_entity and list(ckpt_entity) != list(entity_labels):
        raise ValueError(
            f"标签顺序与 checkpoint 不一致：\n  ckpt={ckpt_entity}\n  当前={entity_labels}\n"
            f"顺序不同会导致分类头权重行错位。"
        )
    print(f"[eval] 使用 {label_scheme} 方案，{len(entity_labels)} 类 -> {num_labels} 个 BIOES 标签")

    print("[model] 使用 Qwen3.5 架构（Gated DeltaNet + Gated Attention）")
    model = Qwen35PIIModel.from_saved(args.model, num_labels=num_labels)

    model.to(device)
    model.eval()

    print("[eval] 开始评估...")
    report = evaluate_model(model, tokenizer, eval_data, device, args.max_length,
                            label_scheme=label_scheme,
                            merge_address=args.merge_address,
                            merge_adjacent=args.merge_adjacent,
                            project_to_eight=args.project_to_eight,
                            bias_preset=args.bias_preset)
    # 记录口径，便于事后溯源（尤其 max_length 会截断长医疗文档，影响 recall）
    report["eval_meta"] = {
        "model": args.model,
        "label_scheme": label_scheme,
        "entity_labels": list(entity_labels),
        "merge_address": bool(args.merge_address),
        "merge_adjacent": bool(args.merge_adjacent),
        "max_length": args.max_length,
        "data": args.data,
        "num_labels": num_labels,
        "project_to_eight": bool(args.project_to_eight),
        "bias_preset": args.bias_preset,
    }
    print_report(report)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\n评估报告已保存到: {output_path}")


if __name__ == "__main__":
    main()