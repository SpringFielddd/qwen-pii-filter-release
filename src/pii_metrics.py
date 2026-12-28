"""PII 评测指标（纯函数，无 torch 依赖）。

从 src/pii_eval.py 抽出，动机与 src/pii_labels.py 相同——**单一实现**：

  1. 评测（src/pii_eval.py）与理论上限计算（scripts/compute_ceiling.py）共用
     同一套比对代码，两者的口径不可能漂移。此前上限由 scripts/verify_pipeline.py
     独立实现，其真值构建排除了「落在 max_length 截断之外的 span」，而
     pii_eval 并不排除（截断 span 必然计为 FN），导致报出的上限偏高、
     与实测 F1 不可直接相减。
  2. 只装 transformers 的环境（本地开发机无 torch）也能算指标与上限。

src/pii_eval.py 会 re-export 这里的全部名字，既有的
`from src.pii_eval import span_level_metrics` 等引用路径保持不变。

切勿在本文件之外重新实现这些指标：曾因各处独立实现（少了首尾空白剥离）
导致天花板被低估 13 个点（id_number 82.66% vs 实际 96.37%）。
"""
from collections import defaultdict

# build_label_map() 中 "O" 恒为 0（见 src/pii_labels.build_label_map），
# 与标签方案（openai / meddies / ai4privacy27）无关，故可作为模块级常量。
O_LABEL_ID = 0


def _compute_prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def token_level_metrics(true_labels: list, pred_labels: list) -> dict:
    """Token 级 precision / recall / F1（micro-average，忽略 O 类）。"""
    tp = fp = fn = 0
    for t, p in zip(true_labels, pred_labels):
        if t == -100:
            continue
        if t == p and t != O_LABEL_ID:
            tp += 1
        else:
            if p != O_LABEL_ID:
                fp += 1
            if t != O_LABEL_ID:
                fn += 1
    return _compute_prf(tp, fp, fn)


def span_level_metrics(true_spans_per_sample: list, pred_spans_per_sample: list) -> dict:
    """Span 级 precision / recall / F1（要求边界和标签完全匹配）。

    按样本逐个计算再累加。不同样本里坐标相同的 span 属于不同实体，
    不能把所有样本的 span 塞进同一个 set 去重——那会把重复出现的
    (start, end, label) 合并成一个，使指标虚高。
    单个样本内部仍用 set 去重，避免同一实体被重复标注时重复计数。

    Args:
        true_spans_per_sample: 每个样本的真实 span 列表，即 [[span, ...], ...]
        pred_spans_per_sample: 每个样本的预测 span 列表，与上面逐条对应
    """
    tp = fp = fn = 0
    for true_spans, pred_spans in zip(true_spans_per_sample, pred_spans_per_sample):
        true_set = {(s["start"], s["end"], s["label"]) for s in true_spans}
        pred_set = {(s["start"], s["end"], s["label"]) for s in pred_spans}
        tp += len(true_set & pred_set)
        fp += len(pred_set - true_set)
        fn += len(true_set - pred_set)
    return _compute_prf(tp, fp, fn)


def span_level_metrics_containment(
    true_spans_per_sample: list, pred_spans_per_sample: list
) -> dict:
    """Span 级指标（OpenAI 官方口径：包含匹配）。

    与 `span_level_metrics` 的精确匹配不同，官方 `opf/_eval/metrics.py` 用包含匹配，
    且 precision 和 recall 各用一套独立的 TP 集合：

        precision 的 TP：预测 span 被某个同标签真值 span 完全包含
        recall    的 TP：真值 span 被某个同标签预测 span 完全包含

    例如真值 (10, 20)、预测 (12, 18)：
        precision 算 TP（12-18 落在 10-20 内）
        recall    算 FN（12-18 没有覆盖住 10-20）

    这个口径比精确匹配宽松得多，实测中文数据上 F1 能高出约 20 个点，
    对边界不准的模型影响尤其大。两种口径同时输出，便于与官方报告对照。

    注意：正因为 P / R 各用一套 TP，完美模型的包含匹配 F1 也可能 < 1.0
    （边界漂移的 span 会同时贡献 P 的 TP 和 R 的 FN）。

    Args:
        true_spans_per_sample: 每个样本的真实 span 列表
        pred_spans_per_sample: 每个样本的预测 span 列表，与上面逐条对应
    """
    tp_p = fp = tp_r = fn = 0
    for true_spans, pred_spans in zip(true_spans_per_sample, pred_spans_per_sample):
        gold = [(s["label"], s["start"], s["end"]) for s in true_spans]
        pred = [(s["label"], s["start"], s["end"]) for s in pred_spans]

        # precision：pred_in_gold，收集被真值包含的预测索引
        matched_pred = set()
        for p_idx, (p_lbl, p_s, p_e) in enumerate(pred):
            for g_lbl, g_s, g_e in gold:
                if p_lbl == g_lbl and g_s <= p_s and g_e >= p_e:
                    matched_pred.add(p_idx)
                    break

        # recall：gold_in_pred，收集被预测包含的真值索引
        matched_gold = set()
        for g_idx, (g_lbl, g_s, g_e) in enumerate(gold):
            for p_lbl, p_s, p_e in pred:
                if p_lbl == g_lbl and p_s <= g_s and p_e >= g_e:
                    matched_gold.add(g_idx)
                    break

        tp_p += len(matched_pred)
        fp += len(pred) - len(matched_pred)
        tp_r += len(matched_gold)
        fn += len(gold) - len(matched_gold)

    precision = tp_p / (tp_p + fp) if (tp_p + fp) > 0 else 0.0
    recall = tp_r / (tp_r + fn) if (tp_r + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "tp_precision": tp_p, "fp": fp, "tp_recall": tp_r, "fn": fn,
    }


def per_category_metrics(true_spans_per_sample: list, pred_spans_per_sample: list) -> dict:
    """按实体类别统计 span 级 precision / recall / F1（逐样本累加，不跨样本去重）。"""
    categories = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for true_spans, pred_spans in zip(true_spans_per_sample, pred_spans_per_sample):
        true_set = {(s["start"], s["end"], s["label"]) for s in true_spans}
        pred_set = {(s["start"], s["end"], s["label"]) for s in pred_spans}

        for _, _, label in true_set & pred_set:
            categories[label]["tp"] += 1
        for _, _, label in pred_set - true_set:
            categories[label]["fp"] += 1
        for _, _, label in true_set - pred_set:
            categories[label]["fn"] += 1

    result = {}
    for label, counts in categories.items():
        result[label] = _compute_prf(counts["tp"], counts["fp"], counts["fn"])
        result[label]["support"] = counts["tp"] + counts["fn"]  # 真实 span 数

    return result
