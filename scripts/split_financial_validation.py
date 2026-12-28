#!/usr/bin/env python3
"""为金融正式实验划分独立 validation/test，并检查正文隔离。"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path):
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_jsonl(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stable_key(row):
    return hashlib.md5(str(row["id"]).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--audited-test", default="data/gretel_finance_zh_audited/test.jsonl")
    args = parser.parse_args()
    root = Path(args.data_dir)

    full_val_path = root / "val_financial_full.jsonl"
    full_mixed_val_path = root / "val_finzh_full.jsonl"
    if full_val_path.exists():
        full_val = read_jsonl(full_val_path)
    else:
        full_val = read_jsonl(root / "val_financial.jsonl")
        write_jsonl(full_val, full_val_path)
    if full_mixed_val_path.exists():
        full_mixed_val = read_jsonl(full_mixed_val_path)
    else:
        full_mixed_val = read_jsonl(root / "val_finzh.jsonl")
        write_jsonl(full_mixed_val, full_mixed_val_path)
    general_val = read_jsonl(root / "val_financial_general.jsonl")
    train = read_jsonl(root / "train_financial.jsonl")
    audited_types = {x["id"]: x.get("document_type", "unknown") for x in read_jsonl(args.audited_test)}

    groups = defaultdict(list)
    for row in full_val:
        groups[audited_types.get(row["id"], "unknown")].append(row)
    val, test = [], []
    for doc_type, rows in groups.items():
        rows = sorted(rows, key=stable_key)
        for index, row in enumerate(rows):
            (val if index % 2 == 0 else test).append(row)
    val.sort(key=stable_key)
    test.sort(key=stable_key)

    # ID 不重叠不足以保证独立：Gretel 可能用不同 ID 生成完全相同的正文。
    # 与 train 重复的评估样本，以及跨 validation/test 的重复正文，全部单独隔离。
    train_texts = {x["source_text"] for x in train}
    shared_eval_texts = {x["source_text"] for x in val}.intersection(
        x["source_text"] for x in test
    )
    excluded = []

    def exclude_overlaps(rows, original_split):
        kept = []
        for row in rows:
            reasons = []
            if row["source_text"] in train_texts:
                reasons.append("train_text_overlap")
            if row["source_text"] in shared_eval_texts:
                reasons.append("validation_test_text_overlap")
            if reasons:
                item = dict(row)
                item["exclusion"] = {
                    "original_split": original_split,
                    "reasons": reasons,
                }
                excluded.append(item)
            else:
                kept.append(row)
        return kept

    val = exclude_overlaps(val, "validation")
    test = exclude_overlaps(test, "test")
    write_jsonl(val, root / "val_financial.jsonl")
    write_jsonl(test, root / "test_financial.jsonl")
    write_jsonl(general_val + val, root / "val_finzh.jsonl")
    write_jsonl(excluded, root / "excluded_financial_eval_overlap.jsonl")

    val_ids = {x["id"] for x in val}
    test_ids = {x["id"] for x in test}
    train_ids = {x["id"] for x in train}
    excluded_ids = {x["id"] for x in excluded}
    full_val_ids = {x["id"] for x in full_val}
    assert len(full_val_ids) == len(full_val), "原始金融评估集存在重复 ID"
    assert not val_ids.intersection(test_ids)
    assert not train_ids.intersection(val_ids)
    assert not train_ids.intersection(test_ids)
    assert not excluded_ids.intersection(val_ids | test_ids)
    assert val_ids | test_ids | excluded_ids == full_val_ids, "划分后样本不完整"
    val_texts = {x["source_text"] for x in val}
    test_texts = {x["source_text"] for x in test}
    assert not train_texts.intersection(val_texts | test_texts), "train/eval 正文泄漏"
    assert not val_texts.intersection(test_texts), "validation/test 正文泄漏"
    summary = {
        "source_validation": len(full_val),
        "validation": len(val), "test": len(test), "mixed_validation": len(general_val) + len(val),
        "excluded_eval_overlap": len(excluded),
        "excluded_reasons": dict(Counter(
            reason for x in excluded for reason in x["exclusion"]["reasons"]
        )),
        "validation_types": dict(Counter(audited_types.get(x["id"], "unknown") for x in val)),
        "test_types": dict(Counter(audited_types.get(x["id"], "unknown") for x in test)),
    }
    (root / "financial_data_split.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
