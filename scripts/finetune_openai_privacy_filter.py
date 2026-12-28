"""在中文/英文 PII 数据上微调 OpenAI Privacy Filter。

与本项目模型的差异：
- OpenAI 模型是 8 类（33 标签），没有 OTHER；本项目的 9 类需要映射到 8 类
- OpenAI 模型支持全量微调（1.4B 参数，8 层 MoE）

用法：
    python scripts/finetune_openai_privacy_filter.py \
        --data data/train_zh.jsonl \
        --val-data data/val_zh.jsonl \
        --output outputs/openai_pf_zh \
        --epochs 3 --lr 1e-4 --batch-size 4
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

# 让脚本可直接执行（python scripts/xxx.py），无需先设 PYTHONPATH=.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    get_cosine_schedule_with_warmup,
)

from src.pii_dataset import LengthGroupedBatchSampler, char_span_to_token_labels
from src.pii_eval import _labels_to_char_spans, span_level_metrics
# 8 类映射与方案识别统一到 src/pii_labels，与 eval_openai_privacy_filter.py 共用。
# 原本这里另有一份 NINE_TO_EIGHT，且把 "SECRE*" 写成 "SECRET"（末字符 U+0054 字母 T，
# 而权威写法是 U+002A 星号），与 ENTITY_LABELS 永不匹配 -> secret 类 span 被**静默
# 丢弃**（不报错，只是该类从未参与训练与评测）。现改为 import，杜绝第二份实现。
from src.pii_labels import detect_scheme, to_eight_class_mask
from src.viterbi import ConstrainedViterbiDecoder, TransitionBias

MODEL_ID = "openai/privacy-filter"

class PII8Dataset(Dataset):
    """token 级数据集，标签使用 OpenAI 的 33 类体系。"""

    def __init__(self, records, tokenizer, label2id, max_length=512,
                 scheme="ai4privacy27"):
        self.samples = []
        self.skipped = 0
        # 映射前后的 span 计数：8 类体系会丢弃无法映射的类别
        # （ai4privacy27 的 OTHER / meddies 的 company_name），必须显式报出来，
        # 否则「静默丢弃」会让训练集悄悄少一类而无人察觉。
        self.spans_in = 0
        self.spans_out = 0
        for rec in records:
            raw = rec["privacy_mask"]
            self.spans_in += len(raw or [])
            mask8 = to_eight_class_mask(raw, scheme)
            self.spans_out += len(mask8)
            # 空 mask 不跳过：保留为全背景样本（labels 全为 O），与本项目训练口径一致，
            # 让模型学会识别「没有 PII」的文本。300k 训练集中这类样本占 10.5%。
            try:
                input_ids, labels, attn = char_span_to_token_labels(
                    rec["source_text"], mask8, tokenizer,
                    max_length=max_length, label2id=label2id, entity_mapping=None,
                )
            except Exception:
                self.skipped += 1
                continue
            self.samples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    @property
    def lengths(self):
        """每个样本的 token 长度，供 LengthGroupedBatchSampler 使用。"""
        return [len(x["input_ids"]) for x in self.samples]


class PadCollator:
    def __init__(self, pad_token_id):
        self.pad = pad_token_id

    def __call__(self, batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn = [], [], []
        for b in batch:
            n = maxlen - len(b["input_ids"])
            input_ids.append(torch.cat([b["input_ids"], torch.full((n,), self.pad, dtype=torch.long)]))
            labels.append(torch.cat([b["labels"], torch.full((n,), -100, dtype=torch.long)]))
            attn.append(torch.cat([b["attention_mask"], torch.zeros(n, dtype=torch.long)]))
        return {
            "input_ids": torch.stack(input_ids),
            "labels": torch.stack(labels),
            "attention_mask": torch.stack(attn),
        }


@torch.no_grad()
def evaluate_span_f1(model, tokenizer, records, device, id2label,
                     max_length=512, num_samples=500, scheme="ai4privacy27"):
    """抽样计算 span 级 F1（逐样本累加）。"""
    decoder = ConstrainedViterbiDecoder(num_labels=len(id2label), id2label=id2label)
    bias = TransitionBias()
    model.eval()

    subset = records
    if num_samples and len(records) > num_samples:
        subset = random.sample(records, num_samples)

    all_true, all_pred = [], []
    for rec in subset:
        text = rec["source_text"]
        all_true.append([
            {"start": m["start"], "end": m["end"], "label": m["label"]}
            for m in to_eight_class_mask(rec["privacy_mask"], scheme)
        ])
        enc = tokenizer(text, return_offsets_mapping=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
        off = enc["offset_mapping"][0].tolist()
        logits = model(input_ids=enc["input_ids"].to(device),
                       attention_mask=enc["attention_mask"].to(device)).logits[0]
        pl = decoder.decode(logits, bias=bias,
                            attention_mask=enc["attention_mask"][0].to(device))
        all_pred.append(_labels_to_char_spans(pl, id2label, off, text))

    model.train()
    return span_level_metrics(all_true, all_pred)


def main():
    ap = argparse.ArgumentParser(description="微调 OpenAI Privacy Filter")
    ap.add_argument("--data", required=True, help="训练数据 JSONL")
    ap.add_argument("--val-data", required=True, help="验证数据 JSONL")
    ap.add_argument("--output", required=True, help="模型保存目录")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--eval-samples", type=int, default=500)
    ap.add_argument("--max-train-samples", type=int, default=0, help="0 表示全部")
    ap.add_argument("--freeze-backbone", action="store_true", help="只训练分类头")
    ap.add_argument("--label-scheme", type=str, default="auto",
                    choices=["auto", "ai4privacy27", "openai9", "meddies", "financial"],
                    help="输入数据的标签体系；auto 表示按标签名自动识别。"
                         "训练与评测必须同口径，否则指标无意义。")
    ap.add_argument("--no-length-grouped", action="store_true",
                    help="关闭长度分组 batching（默认开启，可省约 50%% padding 计算量）")
    ap.add_argument("--length-grouped-mega-mult", type=int, default=50,
                    help="mega-batch = mega_mult * batch_size，越大分组越优但内存越高")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[device] {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_ID)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}

    if args.freeze_backbone:
        # OpenAI privacy-filter 的分类头是 score.weight / score.bias，
        # 共 21,153 参数（占总量 0.0015%）
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("score.")

    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[model] 可训练 {trainable:,} / {total:,} ({trainable / total * 100:.2f}%)")

    train_recs = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    if args.max_train_samples and len(train_recs) > args.max_train_samples:
        train_recs = train_recs[:args.max_train_samples]
    val_recs = [json.loads(l) for l in open(args.val_data, encoding="utf-8") if l.strip()]
    print(f"[data] train={len(train_recs)} val={len(val_recs)}")

    scheme = args.label_scheme
    if scheme == "auto":
        scheme = detect_scheme([r["privacy_mask"] for r in train_recs[:500]])
        print(f"[data] 自动识别标签方案: {scheme}")
    else:
        print(f"[data] 标签方案: {scheme}")

    train_ds = PII8Dataset(train_recs, tokenizer, label2id, args.max_length,
                           scheme=scheme)
    print(f"[data] 训练集有效 {len(train_ds)}（跳过 {train_ds.skipped}）")
    dropped = train_ds.spans_in - train_ds.spans_out
    print(f"[data] span 映射: {train_ds.spans_in:,} -> {train_ds.spans_out:,}"
          f"（丢弃 {dropped:,} = {dropped / max(train_ds.spans_in, 1) * 100:.2f}%，"
          f"为 8 类体系无对应的类别）")
    if train_ds.spans_out == 0:
        raise ValueError(
            f"映射到 8 类后 span 数为 0，标签方案可能识别错误（当前 scheme={scheme}）。"
            f"请显式指定 --label-scheme。")
    if len(train_ds) == 0:
        raise ValueError("训练集为空")

    collator = PadCollator(tokenizer.pad_token_id)
    length_grouped = not args.no_length_grouped
    if length_grouped:
        # 医疗文档长度方差极大（中位 633 / P90 3507 / 最大 6967 token）。
        # 纯随机 shuffle 下一个 batch 只要含一篇长文档，整批都要 pad 到那个长度。
        # 本项目训练侧实测：长度分组在 batch=4 时可省 51.2% 计算量
        # （随机 92.1M -> 分组 45.0M，padding 浪费 52.5% -> 2.8%）。
        sampler = LengthGroupedBatchSampler(
            train_ds.lengths, args.batch_size,
            mega_mult=args.length_grouped_mega_mult, shuffle=True, seed=args.seed)
        loader = DataLoader(train_ds, batch_sampler=sampler,
                            collate_fn=collator, num_workers=2, pin_memory=True)
        ls = sorted(train_ds.lengths)
        print(f"[data] 长度分组 batching 已启用 (mega_mult={args.length_grouped_mega_mult})"
              f"  token 长度 中位 {ls[len(ls)//2]} / P90 {ls[int(len(ls)*0.9)]} / 最大 {ls[-1]}")
    else:
        sampler = None
        loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                            collate_fn=collator, num_workers=2, pin_memory=True)
        print("[data] 长度分组 batching 已关闭（--no-length-grouped）")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total_steps = max(1, ((len(loader) + args.grad_accum - 1) // args.grad_accum) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * 0.1), total_steps)
    print(f"[train] steps={total_steps} batch={args.batch_size} accum={args.grad_accum} lr={args.lr}")

    best_f1 = 0.0
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)   # 保证每个 epoch 的分组随机性不同且可复现
        model.train()
        t0 = time.time()
        running, n = 0.0, 0
        for step, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            group_start = (step // args.grad_accum) * args.grad_accum
            accum_size = min(args.grad_accum, len(loader) - group_start)
            out = model(**batch)
            loss = out.loss / accum_size
            loss.backward()

            if (step + 1) % args.grad_accum == 0 or step + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            running += out.loss.item()
            n += 1
            if (step + 1) % 50 == 0:
                print(f"  epoch {epoch+1} step {step+1}/{len(loader)} "
                      f"loss={running/n:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                      f"{time.time()-t0:.0f}s", flush=True)

        print(f"[epoch {epoch+1}] loss={running/max(n,1):.4f} 耗时 {time.time()-t0:.0f}s")

        m = evaluate_span_f1(model, tokenizer, val_recs, device, id2label,
                             args.max_length, args.eval_samples, scheme=scheme)
        print(f"[eval] epoch {epoch+1} span_f1={m['f1']:.4f} "
              f"(P={m['precision']:.4f} R={m['recall']:.4f})", flush=True)

        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            Path(args.output).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(args.output)
            tokenizer.save_pretrained(args.output)
            print(f"[save] best -> {args.output} (span_f1={best_f1:.4f})")

    print(f"[done] best span_f1={best_f1:.4f}")


if __name__ == "__main__":
    main()