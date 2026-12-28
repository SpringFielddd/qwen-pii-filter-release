#!/usr/bin/env python3
"""准备金融原生 29 类 PII 训练/评估数据，不修改输入文件。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pii_labels import FINANCIAL_LABELS, MAPPING_FINANCIAL  # noqa: E402

VALID = set(FINANCIAL_LABELS)


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def convert_record(record, source_name, dropped):
    text = record.get("source_text", record.get("text"))
    if not isinstance(text, str):
        raise ValueError(f"{record.get('id')} 缺少 source_text/text")
    spans = []
    for span in record.get("privacy_mask") or []:
        start, end = int(span["start"]), int(span["end"])
        if not 0 <= start < end <= len(text):
            raise ValueError(f"{record.get('id')} span 越界: {start}:{end}")
        value = span.get("value", text[start:end])
        if value != text[start:end]:
            raise ValueError(f"{record.get('id')} span 值与文本不一致: {span}")
        raw_label = span["label"]
        label = MAPPING_FINANCIAL.get(raw_label)
        if label is None or label not in VALID:
            dropped[raw_label] += 1
            continue
        spans.append({"label": label, "start": start, "end": end, "value": value})
    spans.sort(key=lambda x: (x["start"], x["end"]))
    previous_end = -1
    for span in spans:
        if span["start"] < previous_end:
            raise ValueError(f"{record.get('id')} 存在重叠 span")
        previous_end = span["end"]
    return {
        "id": record.get("id") or f"{source_name}_{id(record)}",
        "source": source_name,
        "language": record.get("language") or "zh",
        "source_text": text,
        "privacy_mask": spans,
    }


def convert_rows(rows, source_name, id_prefix=None):
    converted = []
    dropped = Counter()
    prefix = id_prefix or source_name
    for index, record in enumerate(rows):
        if not record.get("id"):
            record = dict(record)
            record["id"] = f"{prefix}_{index}"
        converted.append(convert_record(record, source_name, dropped))
    return converted, dropped


def length_report(rows):
    lengths = sorted(len(x["source_text"]) for x in rows)
    if not lengths:
        return {}
    def q(p):
        return lengths[int((len(lengths) - 1) * p)]
    return {"count": len(lengths), "p50": q(.5), "p90": q(.9), "p95": q(.95),
            "p99": q(.99), "max": lengths[-1]}


def token_report(rows, tokenizer_path):
    if not tokenizer_path:
        return
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    lengths = sorted(len(tokenizer(x["source_text"], add_special_tokens=True)["input_ids"]) for x in rows)
    print("[token-length]", length_report([{"source_text": "x" * n} for n in lengths]))
    for limit in [1024, 2048, 4096, 6144]:
        covered = sum(n <= limit for n in lengths) / len(lengths)
        print(f"  max_length={limit}: 覆盖 {covered:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--financial-dir", default="data/gretel_finance_zh_audited")
    parser.add_argument("--general-dir", default="data")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--tokenizer", default=None, help="可选：报告 Qwen token 长度分布")
    args = parser.parse_args()
    financial_dir = Path(args.financial_dir)
    general_dir = Path(args.general_dir)
    output = Path(args.output_dir)

    financial_train, drop_train = convert_rows(read_jsonl(financial_dir / "train.jsonl"), "financial")
    financial_val, drop_val = convert_rows(read_jsonl(financial_dir / "test.jsonl"), "financial")
    write_jsonl(financial_train, output / "train_financial.jsonl")
    write_jsonl(financial_val, output / "val_financial.jsonl")

    general_train, drop_general_train = convert_rows(
        read_jsonl(general_dir / "train_zh.jsonl"), "general", id_prefix="general_train")
    general_val, drop_general_val = convert_rows(
        read_jsonl(general_dir / "val_zh.jsonl"), "general", id_prefix="general_val")
    write_jsonl(general_train + financial_train, output / "train_finzh.jsonl")
    write_jsonl(general_val + financial_val, output / "val_finzh.jsonl")
    write_jsonl(general_val, output / "val_financial_general.jsonl")

    train_ids = {x["id"] for x in general_train + financial_train}
    val_ids = {x["id"] for x in general_val + financial_val}
    assert not train_ids.intersection(val_ids), "train/val 存在 ID 泄漏"
    for name, rows in [("train_financial", financial_train), ("val_financial", financial_val),
                       ("train_finzh", general_train + financial_train),
                       ("val_finzh", general_val + financial_val)]:
        ids = [x["id"] for x in rows]
        assert len(ids) == len(set(ids)), f"{name} 存在重复 ID"
        print(f"[data] {name}: {len(rows)} 篇 / {sum(len(x['privacy_mask']) for x in rows)} span")
        print("  char-length", length_report(rows))
    print("[labels] 金融 train", dict(Counter(s["label"] for x in financial_train for s in x["privacy_mask"])))
    for name, dropped in [("financial_train", drop_train), ("financial_val", drop_val),
                          ("general_train", drop_general_train), ("general_val", drop_general_val)]:
        if dropped:
            print(f"[dropped] {name}: {dict(dropped)}")
    token_report(general_train + financial_train, args.tokenizer)


if __name__ == "__main__":
    main()
