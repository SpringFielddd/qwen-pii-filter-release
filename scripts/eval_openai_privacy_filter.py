"""在中文数据上评估 OpenAI Privacy Filter，与本项目模型做同口径对比。

注意两点：
1. OpenAI 模型是 **8 类**（account_number / private_address / private_date /
   private_email / private_person / private_phone / private_url / secret），
   没有 OTHER 类；本项目是 9 类。对比时把本项目标签映射到 8 类并排除 OTHER。
2. span 级指标按样本逐个累加（与本项目修复后的 pii_eval 口径一致）。

用法：
    python scripts/eval_openai_privacy_filter.py \
        --data data/val_zh.jsonl \
        --output outputs/eval_openai_pf_zh.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

# 让脚本可直接执行（python scripts/xxx.py），无需先设 PYTHONPATH=.
# 此前缺失这行，直接跑会 ModuleNotFoundError: No module named 'src'。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

# MAPPING_27_TO_9 已不再直接使用：27->9->8 的两级映射收敛进 src/pii_labels.to_eight_class_mask
from src.pii_dataset import char_span_to_token_labels
from src.pii_eval import (
    _labels_to_char_spans,
    span_level_metrics,
    span_level_metrics_containment,
    per_category_metrics,
    token_level_metrics,
)
from src.viterbi import ConstrainedViterbiDecoder, TransitionBias
# 8 类映射与方案识别已统一到 src/pii_labels（单一实现，两个脚本共用）。
# 切勿在此重新定义：曾因 finetune 脚本另写一份、且把 "SECRE*" 误写成 "SECRET"
# （U+0054 字母 T 而非 U+002A 星号），导致 secret 类 span 被静默丢弃。
from src.pii_labels import (  # noqa: F401
    MEDDIES_TO_EIGHT,
    NINE_TO_EIGHT,
    detect_scheme,
    to_eight_class_mask,
)

MODEL_ID = "openai/privacy-filter"

def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser(description="OpenAI Privacy Filter 中文评估")
    ap.add_argument("--data", required=True, help="本地 JSONL 评估数据")
    ap.add_argument("--output", required=True, help="评估报告输出路径")
    ap.add_argument("--model", type=str, default=MODEL_ID,
                    help="模型路径或 HF id（默认官方零样本权重）")
    ap.add_argument("--max-samples", type=int, default=0, help="0 表示用全部")
    ap.add_argument("--max-length", type=int, default=512,
                    help="医疗数据均值 1162 token / P99 4471，512 会截断约 60%%，"
                         "评测医疗集时建议 6144（与训练配置一致）")
    ap.add_argument("--label-scheme", type=str, default="auto",
                    choices=["auto", "ai4privacy27", "openai9", "meddies", "financial"],
                    help="输入数据 privacy_mask 的标签方案。auto 会从标签名自动识别："
                         "val_zh.jsonl 是 ai4privacy27，val_medical/val_general 是 meddies")
    args = ap.parse_args()

    device = get_device()
    print(f"[device] {device}")

    records = []
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if args.max_samples and len(records) > args.max_samples:
        records = records[:args.max_samples]
    print(f"[data] {len(records)} 条")

    # 识别输入标签方案：喂错映射会让真值静默变空，指标看起来正常实则全错
    scheme = args.label_scheme
    if scheme == "auto":
        scheme = detect_scheme([r.get("privacy_mask") for r in records[:500]])
        print(f"[scheme] 自动识别为 {scheme}")
    else:
        print(f"[scheme] 使用指定方案 {scheme}")
    n_before = sum(len(r.get("privacy_mask") or []) for r in records)
    n_after = sum(len(to_eight_class_mask(r.get("privacy_mask"), scheme))
                  for r in records)
    print(f"[scheme] 真值 span 映射到 OpenAI 8 类: {n_before:,} -> {n_after:,} "
          f"(丢弃 {n_before - n_after:,})")
    if n_after == 0:
        raise SystemExit("映射后真值为空，说明 --label-scheme 与数据不匹配，请检查")

    print(f"[load] tokenizer / model: {args.model} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(args.model).to(device).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}
    num_labels = len(id2label)
    print(f"[model] {model.__class__.__name__} | {num_labels} labels | "
          f"layers={model.config.num_hidden_layers} experts={model.config.num_local_experts}")

    decoder = ConstrainedViterbiDecoder(num_labels=num_labels, id2label=id2label)
    # viterbi_calibration.json 的 default operating point 全部 bias 为 0
    bias = TransitionBias()

    all_true_spans, all_pred_spans = [], []
    # token 级标签按样本分组保存，这样才能按语言切片重算指标
    all_true_labels, all_pred_labels = [], []
    all_languages = []
    t0 = time.time()

    for i, rec in enumerate(records):
        text = rec["source_text"]
        mask8 = to_eight_class_mask(rec.get("privacy_mask"), scheme)

        all_true_spans.append([
            {"start": m["start"], "end": m["end"], "label": m["label"]} for m in mask8
        ])

        # token 级真值（用 OpenAI 的 33 标签体系）
        _, true_labels, _ = char_span_to_token_labels(
            text, mask8, tokenizer, max_length=args.max_length,
            label2id=label2id, entity_mapping=None,
        )

        encoding = tokenizer(
            text, return_offsets_mapping=True, truncation=True,
            max_length=args.max_length, return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(device)
        attn = encoding["attention_mask"].to(device)
        offset_mapping = encoding["offset_mapping"][0].tolist()

        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attn).logits[0]

        pred_labels = decoder.decode(logits, bias=bias, attention_mask=attn[0])
        all_pred_spans.append(
            _labels_to_char_spans(pred_labels, id2label, offset_mapping, text)
        )
        all_true_labels.append(true_labels)
        all_pred_labels.append(pred_labels)
        # val_all.jsonl 带 language 字段；val_en / val_zh 没有，记为 unknown
        all_languages.append(rec.get("language") or "unknown")

        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(records)}  {time.time() - t0:.0f}s", flush=True)

    # token 级指标要扁平列表；按样本分组只是为了支持按语言切片
    flat_true = [t for sub in all_true_labels for t in sub]
    flat_pred = [p for sub in all_pred_labels for p in sub]

    report = {
        "model": args.model,
        "num_samples": len(records),
        "num_true_spans": sum(len(x) for x in all_true_spans),
        "num_pred_spans": sum(len(x) for x in all_pred_spans),
        "token_level": token_level_metrics(flat_true, flat_pred),
        "span_level": span_level_metrics(all_true_spans, all_pred_spans),
        # 官方口径（包含匹配），OpenAI 报告的数字用的是这个
        "span_level_containment": span_level_metrics_containment(
            all_true_spans, all_pred_spans
        ),
        "per_category": per_category_metrics(all_true_spans, all_pred_spans),
        "elapsed_seconds": time.time() - t0,
    }

    # 按语言分组统计（val_all.jsonl 带 language 字段时输出 6 种语言）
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

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    tl, sl = report["token_level"], report["span_level"]
    print("\n" + "=" * 70)
    print(f"样本数: {report['num_samples']}  耗时: {report['elapsed_seconds']:.0f}s")
    print(f"真实 span: {report['num_true_spans']}  预测 span: {report['num_pred_spans']}")
    print("-" * 70)
    sc = report["span_level_containment"]
    print(f"Token 级:                  P={tl['precision']:.4f} R={tl['recall']:.4f} F1={tl['f1']:.4f}")
    print(f"Span 级（精确匹配）:       P={sl['precision']:.4f} R={sl['recall']:.4f} F1={sl['f1']:.4f}")
    print(f"Span 级（官方包含匹配）:   P={sc['precision']:.4f} R={sc['recall']:.4f} F1={sc['f1']:.4f}"
          f"   ({sc['f1'] - sl['f1']:+.4f})")
    print("-" * 70)
    print(f"{'类别':22}{'P':>9}{'R':>9}{'F1':>9}{'Support':>10}")
    for cat, m in sorted(report["per_category"].items(), key=lambda x: -x[1]["support"]):
        print(f"{cat:22}{m['precision']:>9.4f}{m['recall']:>9.4f}{m['f1']:>9.4f}{m['support']:>10}")

    per_lang = report.get("per_language")
    if per_lang and len(per_lang) > 1:
        print("-" * 70)
        print("按语言:")
        print(f"  {'语言':<12}{'样本':>7}{'真实span':>10}"
              f"{'TokenF1':>10}{'SpanF1精确':>12}{'SpanF1包含':>12}")
        for lang, m in sorted(per_lang.items(), key=lambda x: -x[1]["num_samples"]):
            print(f"  {lang:<12}{m['num_samples']:>7}{m['num_true_spans']:>10}"
                  f"{m['token_level']['f1']:>10.4f}"
                  f"{m['span_level']['f1']:>12.4f}"
                  f"{m['span_level_containment']['f1']:>12.4f}")
        print(f"  {'全部':<12}{report['num_samples']:>7}{report['num_true_spans']:>10}"
              f"{tl['f1']:>10.4f}{sl['f1']:>12.4f}{sc['f1']:>12.4f}")
    print("=" * 70)
    print(f"报告已保存: {args.output}")


if __name__ == "__main__":
    main()