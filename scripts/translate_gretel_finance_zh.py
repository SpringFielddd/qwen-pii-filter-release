#!/usr/bin/env python3
"""Qwen 在成对标记内翻译原始 PII，程序负责校验并重算中文 span。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.gretel_finance_zh import (  # noqa: E402
    SpanError,
    contains_chinese,
    normalize_model_output,
    protect_pii_spans,
    restore_translated_pii,
    validate_non_pii_numbers,
)

DATASET = "gretelai/synthetic_pii_finance_multilingual"
DEFAULT_MODEL = "Qwen/Qwen2.5-14B-Instruct"
PIPELINE_VERSION = "paired_markers"
SYSTEM_PROMPT = """你是专业金融文档翻译引擎。把用户给出的英文完整翻译为简体中文。
标记规则：
1. [[P0]]原文[[/P0]] 是成对 PII 边界。翻译边界内的原始值，同时逐字保留边界标记和编号；不得增删、重复或嵌套标记。可按中文语法整体移动一对标记。
2. PII 内容必须按原义翻译或音译，不得改成其他日期、姓名、公司、地址或数值，不得增加原值没有的城市、机构类型等信息。
3. 用户会给出每个 P 编号的 label。email、账号、证件号、IBAN、IP、电话、密钥等标识符保持原值，不翻译。
4. [[K0]]、[[K1]] 是必须原样保留的结构化内容占位符，不得翻译、改序号、增删、重复或改变顺序。
5. 保留段落、换行、表格、金额和编号。完整翻译所有自然语言，不省略、不总结、不补写。
6. 金融术语采用通用译法；Wall Street 译为华尔街，环保信用卡语境中的 green credit card 译为绿色信用卡。XML 标签和金融报文代码不得翻译。
7. 同一文档中同一实体重复出现时译文保持一致。只输出译文。"""


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--output", default="data/gretel_finance_zh")
    p.add_argument("--splits", nargs="+", default=["train", "test"])
    p.add_argument("--source-indices", nargs="+", default=None, help="只处理指定 source_index，用于定向回归")
    p.add_argument("--start", type=int, default=0, help="每个 split 英文子集的起始位置")
    p.add_argument("--limit", type=int, default=100, help="每个 split 最多处理多少篇")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="仅验证可逆转换，不加载模型、不写输出")
    return p.parse_args()


def load_english_rows(split: str, start: int, limit: int, source_indices=None):
    from datasets import load_dataset

    ds = load_dataset(DATASET, split=split)
    wanted = {str(x) for x in source_indices} if source_indices else None
    rows = []
    for row_number, row in enumerate(ds):
        if str(row.get("language", "")).lower() != "english":
            continue
        source_index = row.get("level_0", row.get("index", row_number))
        if wanted is not None and str(source_index) not in wanted:
            continue
        rows.append((source_index, row))
    return rows if wanted is not None else rows[start:start + limit]


def output_record(split, source_index, row, text, spans, model):
    return {
        "id": f"gretel_finance_zh_{split}_{source_index}",
        "source": "gretel_financial_zh_translation",
        "language": "zh",
        "text": text,
        "privacy_mask": spans,
        "language_confidence": None,
        "span_attributes": {},
        "score": None,
        "license": "Apache-2.0",
        "source_dataset": DATASET,
        "source_split": split,
        "source_index": source_index,
        "document_type": row.get("document_type"),
        "translation_model": model,
        "pipeline_version": PIPELINE_VERSION,
    }


def completed_keys(output_dir: Path, splits):
    keys = set()
    for split in splits:
        path = output_dir / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    keys.add((split, str(item["source_index"])))
    return keys


def previous_translation_errors(output_dir: Path):
    errors = {}
    for name in ["failed.jsonl", "untranslated.jsonl"]:
        path = output_dir / name
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    errors[(item["split"], str(item["source_index"]))] = item["error"]
    return errors


def append_jsonl(path: Path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def make_prompt(tokenizer, protected, previous_error=None):
    labels = "\n".join(f"P{item['index']} label={item['label']}" for item in protected.mapping)
    notes = []
    if labels:
        notes.append("PII 标签清单：\n" + labels)
    if protected.keep_mapping:
        notes.append(f"共有 {len(protected.keep_mapping)} 个 KEEP 标记，顺序必须完全不变。")
    if previous_error:
        notes.append(f"上一次译文未通过程序校验：{previous_error}。本次必须修正该错误。")
    notes.append("待翻译英文原文：\n" + protected.text)
    content = "\n\n".join(notes)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def write_summary(output_dir, args, stats):
    counts = {}
    for split in args.splits:
        path = output_dir / f"{split}.jsonl"
        counts[split] = sum(1 for line in path.open(encoding="utf-8") if line.strip()) if path.exists() else 0
    summary = {
        "dataset": DATASET, "model": args.model, "pipeline_version": PIPELINE_VERSION,
        "limit_per_split": args.limit, "batch_size": args.batch_size,
        "output_records": counts, "total_output_records": sum(counts.values()), **stats,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    args = parse_args()
    if args.limit <= 0 or args.batch_size <= 0:
        raise SystemExit("--limit 和 --batch-size 必须为正数")
    output_dir = Path(args.output)
    if output_dir.exists() and any(output_dir.glob("*.jsonl")) and not args.resume and not args.dry_run:
        raise SystemExit(f"输出目录已有结果：{output_dir}；请使用 --resume 或更换 --output")

    stats = {"input": 0, "zero_pii": 0, "duplicate_spans": 0, "value_mismatches": 0,
             "preprocess_failed": 0, "translated": 0, "translation_failed": 0, "untranslated": 0}
    tasks = []
    for split in args.splits:
        rows = load_english_rows(split, args.start, args.limit, args.source_indices)
        print(f"[{split}] 英文样本: {len(rows)}", flush=True)
        for source_index, row in rows:
            stats["input"] += 1
            try:
                protected = protect_pii_spans(row["generated_text"], row.get("pii_spans"), row.get("document_type", ""))
                # 原样返回时必须精确重建英文文本和 span，作为模型调用前的可逆性校验。
                restored, spans = restore_translated_pii(protected.text, protected.mapping, protected.keep_mapping,
                                                   validate_temporal=False)
                if restored != row["generated_text"]:
                    raise SpanError("原样往返后文本不一致")
                validate_non_pii_numbers(row["generated_text"], protected.mapping, restored, spans)
                stats["zero_pii"] += int(not protected.mapping)
                stats["duplicate_spans"] += protected.duplicate_spans
                stats["value_mismatches"] += protected.value_mismatches
            except (SpanError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                stats["preprocess_failed"] += 1
                if not args.dry_run:
                    append_jsonl(output_dir / "failed.jsonl", {
                        "split": split, "source_index": source_index, "stage": "preprocess", "error": str(exc),
                    })
                continue
            tasks.append((split, source_index, row, protected))

    if args.dry_run:
        print(json.dumps({"dry_run": True, "ready": len(tasks), **stats}, ensure_ascii=False, indent=2))
        if tasks:
            print("示例：\n" + tasks[0][3].text[:2000])
        return

    done = completed_keys(output_dir, args.splits) if args.resume else set()
    previous_errors = previous_translation_errors(output_dir) if args.resume else {}
    tasks = [item for item in tasks if (item[0], str(item[1])) not in done]
    print(f"待翻译 {len(tasks)} 篇", flush=True)
    if not tasks:
        write_summary(output_dir, args, stats)
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    print(f"加载模型 {args.model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.batch_size)
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_new_tokens)
    started = time.time()
    for offset in range(0, len(tasks), args.batch_size):
        batch = tasks[offset:offset + args.batch_size]
        prompts = [make_prompt(tokenizer, item[3], previous_errors.get((item[0], str(item[1])))) for item in batch]
        generations = llm.generate(prompts, sampling)
        for (split, source_index, row, protected), generation in zip(batch, generations):
            raw_translated = generation.outputs[0].text.strip()
            translated = normalize_model_output(raw_translated)
            try:
                if generation.outputs[0].finish_reason == "length":
                    raise SpanError("译文达到 max_new_tokens 上限，可能被截断")
                text, spans = restore_translated_pii(translated, protected.mapping, protected.keep_mapping)
                validate_non_pii_numbers(row["generated_text"], protected.mapping, text, spans)
                if not contains_chinese(text):
                    stats["untranslated"] += 1
                    append_jsonl(output_dir / "untranslated.jsonl", {
                        "split": split, "source_index": source_index, "stage": "untranslated",
                        "error": "译文没有足够中文内容", "translated_text": translated,
                    })
                    continue
                result = output_record(split, source_index, row, text, spans, args.model)
                append_jsonl(output_dir / f"{split}.jsonl", result)
                append_jsonl(output_dir / "trace" / f"{split}.jsonl", {
                    "id": result["id"], "split": split, "source_index": source_index,
                    "source_text": row["generated_text"], "protected_text": protected.text,
                    "raw_translation": raw_translated, "normalized_translation": translated,
                    "mapping": protected.mapping,
                    "keep_mapping": protected.keep_mapping,
                })
                stats["translated"] += 1
            except SpanError as exc:
                stats["translation_failed"] += 1
                append_jsonl(output_dir / "failed.jsonl", {
                    "split": split, "source_index": source_index, "stage": "translation", "error": str(exc),
                    "protected_text": protected.text, "translated_text": translated,
                })
        elapsed = time.time() - started
        print(f"进度 {offset + len(batch)}/{len(tasks)}，成功 {stats['translated']}，"
              f"校验失败 {stats['translation_failed']}，未翻译 {stats['untranslated']}，"
              f"耗时 {elapsed / 60:.1f} min", flush=True)
    write_summary(output_dir, args, stats)


if __name__ == "__main__":
    main()
