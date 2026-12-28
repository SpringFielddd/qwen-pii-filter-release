"""离线校验「数据 -> BIOES 编码 -> 解码回 char span」整条链路。

不依赖 torch（只用 src/pii_labels + transformers 的 tokenizer），因此可在
本地开发机上跑，无需 GPU 环境。

校验项：
  1. 标签合法性：编码出的 label id 全部落在方案标签空间内
  2. BIOES 转移合法性：不存在 B 后接异类、S 被延长、E 后接 I 等非法序列
     （非法序列会被约束 Viterbi 屏蔽，等价于训练时喂了模型学不到的标签）
  3. round-trip：token 级标签反推回 char span，与原始真值 span 的匹配率
     —— 量化 tokenizer 边界对齐造成的固有损失
  4. 截断影响：max_length 导致的真值 span 丢失量（会直接压低评测 recall）

用法:
  python scripts/verify_pipeline.py [--max-length 6144] [--samples 400]
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pii_labels import (  # noqa: E402
    build_label_map,
    char_span_to_token_labels,
    get_label_scheme,
    labels_to_char_spans,
)

DEFAULT_MODEL = "Qwen/Qwen3.5-2B-Base"

# BIOES 合法转移：prefix 层面的约束（同类才算合法延续）
LEGAL_NEXT = {
    "O": {"O", "B", "S"},
    "B": {"I", "E"},
    "I": {"I", "E"},
    "E": {"O", "B", "S"},
    "S": {"O", "B", "S"},
}


def check_bioes(labels, id2label):
    """返回非法转移列表 [(位置, 前标签, 当前标签)]。"""
    bad = []
    prev = "O"
    prev_ent = None
    for i, lid in enumerate(labels):
        if lid == -100:
            continue
        name = id2label[lid]
        if name == "O":
            cur, ent = "O", None
        else:
            cur, ent = name.split("-", 1)
        if cur not in LEGAL_NEXT.get(prev, set()):
            bad.append((i, prev, name))
        elif cur in ("I", "E") and ent != prev_ent:
            bad.append((i, prev, f"{name}(跨类延续，前类={prev_ent})"))
        prev, prev_ent = cur, ent
    return bad


def load(path, n, seed=42):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if n and len(rows) > n:
        random.Random(seed).shuffle(rows)
        rows = rows[:n]
    return rows


def verify(name, rows, tokenizer, max_length, scheme):
    entity_labels, mapping = get_label_scheme(scheme)
    label2id, id2label = build_label_map(entity_labels)

    n = len(rows)
    bad_id = 0
    bioes_violations = 0
    violation_examples = []
    trunc_docs = 0
    gt_total = gt_lost_trunc = 0
    rt_exact = rt_label_ok_bound_diff = rt_missed = 0
    per_cat_gt = Counter()
    per_cat_hit = Counter()
    tok_len = []

    for rec in rows:
        text = rec["source_text"]
        mask = rec["privacy_mask"]

        input_ids, labels, _ = char_span_to_token_labels(
            text, mask, tokenizer, max_length=max_length,
            label2id=label2id, entity_mapping=mapping,
        )
        tok_len.append(len(input_ids))

        # 1) 标签 id 合法性
        for lid in labels:
            if lid != -100 and lid not in id2label:
                bad_id += 1

        # 2) BIOES 转移合法性
        bad = check_bioes(labels, id2label)
        if bad:
            bioes_violations += len(bad)
            if len(violation_examples) < 3:
                violation_examples.append((rec.get("uid"), bad[:3]))

        # 3) 截断影响 + round-trip
        enc = tokenizer(text, return_offsets_mapping=True, truncation=True,
                        max_length=max_length, add_special_tokens=True)
        om = enc["offset_mapping"]
        covered_end = max((e for _, e in om if e), default=0)
        if len(tokenizer(text, add_special_tokens=True)["input_ids"]) > max_length:
            trunc_docs += 1

        gt = set()
        for m in mask:
            lab = mapping.get(m["label"], m["label"]) if mapping else m["label"]
            if lab is None or f"B-{lab}" not in label2id:
                continue
            gt_total += 1
            per_cat_gt[lab] += 1
            if m["start"] >= covered_end:      # 落在截断之外，模型无从预测
                gt_lost_trunc += 1
                continue
            gt.add((m["start"], m["end"], lab))

        # 注意：必须用 src/pii_labels.labels_to_char_spans（含首尾空白剥离），
        # 不要在此另写简化版——曾因少做空白剥离把 id_number 天花板低估 13 个点
        pred = labels_to_char_spans(labels, id2label, om, text)
        pred_set = {(p["start"], p["end"], p["label"]) for p in pred}
        pred_lbl = {(p["start"], p["end"]): p["label"] for p in pred}

        for g in gt:
            if g in pred_set:
                rt_exact += 1
                per_cat_hit[g[2]] += 1
            elif (g[0], g[1]) in pred_lbl:
                rt_label_ok_bound_diff += 1     # 边界对但类别错
            else:
                # 边界不重合：token 粒度导致的边界漂移
                overlap = [p for p in pred
                           if p["end"] > g[0] and p["start"] < g[1]]
                if overlap:
                    rt_label_ok_bound_diff += 1
                    if overlap[0]["label"] == g[2]:
                        per_cat_hit[g[2]] += 0.5   # 类别对、边界漂移，半计
                else:
                    rt_missed += 1

    tok_len.sort()
    print(f"\n{'='*72}\n[{name}] {n:,} 篇   max_length={max_length}   scheme={scheme}\n{'='*72}")
    print(f"  token 长度: 均值 {sum(tok_len)/max(n,1):.0f}  中位 {tok_len[n//2]}  最大 {tok_len[-1]}")
    print(f"  被截断文档: {trunc_docs} ({trunc_docs/max(n,1)*100:.2f}%)")
    print(f"\n  [1] 非法 label id      : {bad_id}            {'OK' if bad_id==0 else 'FAIL'}")
    print(f"  [2] BIOES 非法转移     : {bioes_violations}            {'OK' if bioes_violations==0 else 'FAIL'}")
    for uid, ex in violation_examples:
        print(f"        uid={uid} {ex}")
    print(f"  [4] 真值 span 总数     : {gt_total:,}")
    print(f"      因截断丢失         : {gt_lost_trunc:,} ({gt_lost_trunc/max(gt_total,1)*100:.3f}%)"
          f"   <- 会直接压低 recall")
    # round-trip 一致率 == 完美模型（pred_labels := true_labels）的 Span 精确匹配 F1，
    # 即该数据集在当前口径下的理论上限。术语对应见 README §8「评估口径与上限」，
    # 详细机制见 MEDICAL_PII_RESULTS.md §2。
    print("\n  [3] round-trip（token 级标签 -> char span）= 精确匹配口径的理论上限")
    print(f"      边界+类别完全一致  : {rt_exact:,} ({rt_exact/max(gt_total,1)*100:.2f}%)")
    print(f"      有重叠但边界/类别偏: {rt_label_ok_bound_diff:,} ({rt_label_ok_bound_diff/max(gt_total,1)*100:.2f}%)")
    print(f"      完全丢失           : {rt_missed:,} ({rt_missed/max(gt_total,1)*100:.2f}%)")
    print("\n  分类别 round-trip 完全一致率:")
    for k in sorted(per_cat_gt, key=lambda x: -per_cat_gt[x]):
        g = per_cat_gt[k]
        print(f"      {k:<16}{per_cat_hit[k]:>9,.0f}/{g:<9,} = {per_cat_hit[k]/max(g,1)*100:6.2f}%")
    return bad_id == 0 and bioes_violations == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=DEFAULT_MODEL)
    ap.add_argument("--max-length", type=int, default=6144)
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--scheme", default="meddies")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    print(f"[tokenizer] {args.tokenizer}")
    tk = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    ok = True
    for name, path in [("医疗 train_medical", "data/train_medical.jsonl"),
                       ("医疗 val_medical", "data/val_medical.jsonl"),
                       ("通用 train_general", "data/train_general.jsonl"),
                       ("通用 val_general", "data/val_general.jsonl")]:
        p = Path(path)
        if not p.exists():
            print(f"\n[{name}] 跳过，{path} 不存在")
            continue
        ok &= verify(name, load(path, args.samples), tk, args.max_length, args.scheme)

    print(f"\n{'='*72}")
    print("总体结论:", "全部校验通过" if ok else "存在校验失败项，见上方 FAIL")
    print("="*72)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
