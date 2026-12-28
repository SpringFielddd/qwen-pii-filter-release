"""计算数据集在指定口径下的理论上限（完美 token 预测时的 Span P/R/F1）。

「上限」定义：假设模型对每个 token 都输出真值标签（pred_labels := true_labels），
经 BIOES 解码回 char span 后与真值比对得到的指标。它刻画的是
**tokenizer 边界对齐 + max_length 截断**造成的固有损失，与模型能力无关。
任何实测 F1 都不可能超过它，因此「实测 - 上限」才是模型真正的提升空间。

与 scripts/verify_pipeline.py 的关键区别（也是本脚本存在的原因）：

  1. 直接复用 src/pii_metrics 的 span_level_metrics / _containment /
     per_category_metrics —— 与 src/pii_eval.py 评测报告**同一套比对代码**，
     输出完整 P/R/F1，而不只是 recall 侧的 round-trip 一致率。
  2. 真值构建与 pii_eval.evaluate_model 逐行一致：**不排除**落在 max_length
     截断之外的真值 span（这些 span 模型无从预测，必然计为 FN，是上限的一部分）。
     verify_pipeline.py 排除了它们，因此报出的上限系统性偏高、与实测不可相减。
     本脚本同时输出两种口径的差值，量化这个偏差。

不依赖 torch，只需 transformers 的 tokenizer，可在本地开发机跑。

用法:
  python scripts/compute_ceiling.py --max-length 6144
  python scripts/compute_ceiling.py --max-length 6144 --data data/val_medical.jsonl \
      --output outputs/eval_medzh/ceiling_medical.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pii_labels import (  # noqa: E402
    build_label_map,
    char_span_to_token_labels,
    get_label_scheme,
    labels_to_char_spans,
    merge_address_fragments,
    merge_adjacent_spans,
)
from src.pii_metrics import (  # noqa: E402
    per_category_metrics,
    span_level_metrics,
    span_level_metrics_containment,
)

DEFAULT_MODEL = "Qwen/Qwen3.5-2B-Base"

DEFAULT_DATA = [
    ("医疗 val_medical", "data/val_medical.jsonl"),
    ("通用 val_general", "data/val_general.jsonl"),
]


def load_jsonl(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def compute(records, tokenizer, max_length, scheme, merge_address, merge_adjacent,
            name=""):
    """返回该数据集在指定口径下的上限指标 dict。"""
    entity_labels, mapping = get_label_scheme(scheme)
    label2id, id2label = build_label_map(entity_labels)

    all_true, all_pred = [], []
    # 「排除截断真值」口径的平行累加器，用于量化与 verify_pipeline 的差异
    all_true_nocut, all_pred_nocut = [], []
    n = len(records)
    gt_total = gt_lost_trunc = trunc_docs = 0
    dropped_label = 0

    for rec in records:
        # 严格下标取值，与全项目一致（pii_eval / pii_dataset / verify_pipeline 均用
        # record["source_text"]）。切勿写成 rec.get("text") or ""——曾用错字段名并被
        # 默认值静默吞掉，导致正文为空、完美模型预测 0 个 span，而上限被报成 0.0000。
        text = rec["source_text"]
        mask = rec["privacy_mask"]

        # 完美预测：token 级真值标签 -> 解码回 char span
        _, labels, _ = char_span_to_token_labels(
            text, mask, tokenizer, max_length=max_length,
            label2id=label2id, entity_mapping=mapping,
        )
        enc = tokenizer(text, return_offsets_mapping=True, truncation=True,
                        max_length=max_length, add_special_tokens=True)
        om = enc["offset_mapping"]
        # 必须用 src/pii_labels.labels_to_char_spans（含首尾空白剥离）。
        # 曾在此另写简化版，少了空白剥离，把 id_number 天花板低估 13 个点。
        pred = labels_to_char_spans(labels, id2label, om, text)

        full_len = len(tokenizer(text, add_special_tokens=True)["input_ids"])
        if full_len > max_length:
            trunc_docs += 1
        covered_end = max((e for _, e in om if e), default=0)

        # 真值：与 pii_eval.evaluate_model 逐行一致（identity 透传 + 不排除截断）
        true_spans = []
        for m in mask:
            lab = mapping.get(m["label"], m["label"]) if mapping else m["label"]
            if lab is None or f"B-{lab}" not in label2id:
                dropped_label += 1
                continue
            true_spans.append({"start": m["start"], "end": m["end"], "label": lab})
        if merge_address:
            # address_label 用函数默认值 "address"（meddies / openai 两套方案的
            # 地址标签同名），与 pii_eval.evaluate_model 的行为一致。
            true_spans = merge_address_fragments(true_spans, text)
        if merge_adjacent:
            true_spans, _ = merge_adjacent_spans(true_spans, text)

        all_true.append(true_spans)
        all_pred.append(pred)

        # 平行口径：剔除落在截断之外的真值 span
        kept = [s for s in true_spans if s["start"] < covered_end]
        gt_total += len(true_spans)
        gt_lost_trunc += len(true_spans) - len(kept)
        all_true_nocut.append(kept)
        all_pred_nocut.append([p for p in pred if p["start"] < covered_end])

    exact = span_level_metrics(all_true, all_pred)
    cont = span_level_metrics_containment(all_true, all_pred)
    percat = per_category_metrics(all_true, all_pred)
    exact_nocut = span_level_metrics(all_true_nocut, all_pred_nocut)
    cont_nocut = span_level_metrics_containment(all_true_nocut, all_pred_nocut)

    # 合理性自检。完美模型（pred_labels := true_labels）的精确匹配 recall 实测应在
    # 0.95 以上（损失只来自 tokenizer 边界漂移与截断）。阈值取得宽松，但足以在
    # 正文字段读错、编码链路失效时立即报错，而不是静默输出一张全 0.0000 的表。
    n_pred = sum(len(x) for x in all_pred)
    if gt_total > 0 and n_pred == 0:
        raise RuntimeError(
            f"[{name}] 真值 span {gt_total:,} 个，完美模型却解码出 0 个 span。"
            f"这不可能发生，通常是正文字段名读错或 char_span_to_token_labels 失效。")
    if gt_total > 0 and exact["recall"] < 0.5:
        raise RuntimeError(
            f"[{name}] 完美模型的精确匹配 recall 仅 {exact['recall']:.4f}（应 >0.95）。"
            f"编解码链路口径可能已与 pii_eval 不一致，请先排查再使用该上限。")

    return {
        "name": name,
        "num_samples": n,
        "num_true_spans": gt_total,
        "num_pred_spans": sum(len(x) for x in all_pred),
        "max_length": max_length,
        "label_scheme": scheme,
        "merge_address": merge_address,
        "merge_adjacent": merge_adjacent,
        "truncated_docs": trunc_docs,
        "truncated_docs_pct": trunc_docs / max(n, 1) * 100,
        "gt_lost_to_truncation": gt_lost_trunc,
        "gt_lost_to_truncation_pct": gt_lost_trunc / max(gt_total, 1) * 100,
        "dropped_spans_unknown_label": dropped_label,
        "span_exact": exact,
        "span_containment": cont,
        "per_category": percat,
        # 排除截断真值的口径（verify_pipeline.py 的算法），仅用于量化偏差
        "_exclude_truncated": {
            "span_exact": exact_nocut,
            "span_containment": cont_nocut,
        },
    }


def print_report(r):
    ex, ct = r["span_exact"], r["span_containment"]
    exn, ctn = r["_exclude_truncated"]["span_exact"], r["_exclude_truncated"]["span_containment"]
    print(f"\n{'=' * 78}")
    print(f"[{r['name']}] {r['num_samples']:,} 篇   max_length={r['max_length']}   "
          f"scheme={r['label_scheme']}")
    print(f"{'=' * 78}")
    print(f"  真值 span {r['num_true_spans']:,}   完美模型预测 span {r['num_pred_spans']:,}")
    print(f"  被截断文档 {r['truncated_docs']:,} ({r['truncated_docs_pct']:.3f}%)   "
          f"因截断丢失真值 span {r['gt_lost_to_truncation']:,} "
          f"({r['gt_lost_to_truncation_pct']:.3f}%)")
    if r["dropped_spans_unknown_label"]:
        print(f"  [warn] 丢弃 {r['dropped_spans_unknown_label']:,} 个不在 "
              f"{r['label_scheme']} 标签空间内的 span")
    print()
    print(f"  {'口径':<18}{'P':>9}{'R':>9}{'F1':>9}")
    print("  " + "-" * 46)
    print(f"  {'Span 精确匹配':<18}{ex['precision']:>9.4f}{ex['recall']:>9.4f}{ex['f1']:>9.4f}")
    print(f"  {'Span 包含匹配':<18}{ct['precision']:>9.4f}{ct['recall']:>9.4f}{ct['f1']:>9.4f}")
    print()
    print("  对照：若像 verify_pipeline.py 那样排除截断外的真值 span（偏高，与实测不可比）")
    print(f"  {'  精确匹配':<18}{exn['precision']:>9.4f}{exn['recall']:>9.4f}{exn['f1']:>9.4f}"
          f"   (差 {exn['f1'] - ex['f1']:+.4f})")
    print(f"  {'  包含匹配':<18}{ctn['precision']:>9.4f}{ctn['recall']:>9.4f}{ctn['f1']:>9.4f}"
          f"   (差 {ctn['f1'] - ct['f1']:+.4f})")
    print()
    print(f"  分类别上限（Span 精确匹配）")
    print(f"  {'类别':<16}{'Support':>9}{'P':>9}{'R':>9}{'F1':>9}")
    print("  " + "-" * 52)
    pc = r["per_category"]
    for k in sorted(pc, key=lambda x: -pc[x]["support"]):
        v = pc[k]
        print(f"  {k:<16}{v['support']:>9,}{v['precision']:>9.4f}"
              f"{v['recall']:>9.4f}{v['f1']:>9.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default=DEFAULT_MODEL)
    ap.add_argument("--max-length", type=int, default=6144)
    ap.add_argument("--scheme", default="meddies",
                    help="标签方案（meddies / openai / ai4privacy27）")
    ap.add_argument("--merge-address", action="store_true",
                    help="与评测口径保持一致；数据若已在 prepare 阶段合并过则不要开")
    ap.add_argument("--merge-adjacent", action="store_true")
    ap.add_argument("--data", nargs="*", default=None,
                    help="要计算的数据文件（默认 val_medical + val_general）")
    ap.add_argument("--output", default=None, help="结果 JSON 输出路径")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    print(f"[tokenizer] {args.tokenizer}")
    tk = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    if args.data:
        targets = [(Path(p).stem, p) for p in args.data]
    else:
        targets = DEFAULT_DATA

    reports = []
    for name, path in targets:
        p = Path(path)
        if not p.exists():
            print(f"\n[{name}] 跳过，{path} 不存在")
            continue
        r = compute(load_jsonl(p), tk, args.max_length, args.scheme,
                    args.merge_address, args.merge_adjacent, name=name)
        print_report(r)
        reports.append(r)

    if args.output and reports:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = reports[0] if len(reports) == 1 else reports
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"\n[output] 已写入 {out}")


if __name__ == "__main__":
    main()
