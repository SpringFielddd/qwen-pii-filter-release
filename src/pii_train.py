"""Qwen3.5 PII token 分类器训练。

用法: python -m src.pii_train --config configs/pii_classifier_qwen35_zh_full.yaml
支持冻结分类头和全量微调，数据为本地 JSONL。
"""

import argparse
import json
import random
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from src.pii_dataset import (
    PIIDataset, PIIPadCollator, LengthGroupedBatchSampler,
    LABEL2ID, ID2LABEL, NUM_LABELS,
)
from src.pii_model_qwen35 import Qwen35PIIModel
from src.monitor import get_monitor


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _report_language_distribution(records: list, split: str,
                                  max_samples: int = None,
                                  source_name: str = "") -> None:
    """打印实际语言分布，并在 max_samples 造成单语言截断时报警。

    为什么需要这个检查：
        ai4privacy 的 `train_all.jsonl` / `val_all.jsonl` 都是【按语言分块排列】的，
        不是随机打乱：

            train_all.jsonl  前 29,908 条全是 English
            val_all.jsonl    前  7,946 条全是 English

        而 max_samples 是按文件顺序截断（见本函数的 break 逻辑），所以任何小于
        29,908 的 max_samples 都会得到【纯英文】子集，而不是多语言子集。

    单语言数据集（如 train_zh.jsonl）本来就该只有一种语言，不会触发警告；
    只有「文件本应多语言 + 用了 max_samples + 结果只剩一种语言」这个组合才报警。
    """
    from collections import Counter

    if not records:
        return

    counts = Counter(r.get("language") or "unknown" for r in records)
    total = len(records)
    dist = ", ".join(f"{lang} {n:,}({n / total * 100:.1f}%)"
                     for lang, n in counts.most_common())
    print(f"[data] split={split} 语言分布: {dist}")

    real_langs = [lang for lang in counts if lang != "unknown"]
    top_lang, top_n = counts.most_common(1)[0]
    is_multilingual_source = bool(source_name) and "_all" in source_name

    # 情况 1：多语言源文件被截断成纯单语言 —— 最严重，明确报警
    if max_samples and is_multilingual_source and len(real_langs) <= 1:
        print()
        print("!" * 74)
        print(f"!!  警告：max_samples={max_samples} 把多语言数据集截断成了纯 {top_lang}！")
        print("!" * 74)
        print(f"  {source_name} 按【语言分块】排列，不是随机打乱：")
        print("      train_all.jsonl  前 29,908 条全是 English")
        print("      val_all.jsonl    前  7,946 条全是 English")
        print(f"  按文件顺序截断 → 实际得到 {top_n:,} 条纯 {top_lang} 样本。")
        print()
        print("  后果：这样训练/调参出的结果只对该语言有效，不代表多语言能力；")
        print("        据此选出的超参（学习率、epochs）迁移到全量 6 语言时可能不是最优。")
        print()
        print("  正确做法：用 scripts/make_stratified_sample.py 做分层随机抽样，")
        print("            再用 data_prefix 指向生成的文件：")
        print()
        print(f"              python scripts/make_stratified_sample.py \\")
        print(f"                --input data/{source_name} \\")
        print(f"                --output data/{split}_tune.jsonl --total {max_samples}")
        print()
        print("            然后配置里设 data_prefix: tune（→ train_tune / val_tune），")
        print("            并去掉 max_samples。")
        print("!" * 74)
        print()
        return

    # 情况 2：仍是多语言但分布严重倾斜（最大占比 > 90%）
    if max_samples and len(real_langs) > 1 and top_n / total > 0.9:
        print(f"[warn] split={split}: max_samples={max_samples} 导致语言分布严重倾斜"
              f"（{top_lang} 占 {top_n / total * 100:.1f}%）。"
              f"源文件按语言分块排列，建议改用 scripts/make_stratified_sample.py 分层抽样。")


def load_ai4privacy_split(
    tokenizer,
    split: str,
    max_samples: int = None,
    max_length: int = 512,
    languages: list = None,
    data_dir: str = None,
    data_prefix: str = "all",
    label_scheme: str = "openai",
    merge_address: bool = False,
    merge_adjacent: bool = False,
):
    """加载 ai4privacy 指定 split 的数据。

    Args:
        tokenizer: Qwen tokenizer
        split: "train" 或 "validation"
        max_samples: 最多加载多少条（None 表示全部）
        max_length: 最大 token 长度
        languages: 语言过滤（默认 ["English"]）
        data_dir: 本地 JSONL 数据目录（如果指定，优先从本地加载）
        data_prefix: 数据文件前缀（"all" 或 "en"，默认 "all"）
        label_scheme: 标签方案，"openai" 或 "meddies"
        merge_address: 是否在加载时合并地址碎片（数据准备阶段已合并则保持 False）
        merge_adjacent: 是否合并紧邻同类 span（默认 False 保持历史数字可复现）
    """
    import json
    from pathlib import Path

    # languages 为 None 或空列表表示用全部语言
    filter_language = bool(languages)

    # 如果指定了本地数据目录，优先从本地加载
    if data_dir:
        data_dir = Path(data_dir)
        if split == "train":
            jsonl_path = data_dir / f"train_{data_prefix}.jsonl"
        else:
            jsonl_path = data_dir / f"val_{data_prefix}.jsonl"

        if jsonl_path.exists():
            print(f"[data] 从本地加载 {jsonl_path}（语言过滤={languages if filter_language else '全部'}）...")
            records = []
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    # 语言过滤（如果指定了 languages）
                    if filter_language and row.get("language") not in languages:
                        continue
                    records.append(row)
                    if max_samples and len(records) >= max_samples:
                        break
            print(f"[data] split={split} 加载 {len(records)} 条样本")
            # 打印实际语言分布；若 max_samples 把多语言文件截断成单语言则报警
            _report_language_distribution(
                records, split, max_samples=max_samples,
                source_name=jsonl_path.name,
            )
            dataset = PIIDataset(records, tokenizer, max_length=max_length,
                                 label_scheme=label_scheme, merge_address=merge_address,
                                 merge_adjacent=merge_adjacent)
            print(f"[data] split={split} 有效样本 {len(dataset)} 条")
            return dataset
        else:
            print(f"[warn] 本地文件 {jsonl_path} 不存在，回退到 HuggingFace 加载")

    # 从 HuggingFace 加载
    from datasets import load_dataset

    print(f"[data] 加载 ai4privacy/pii-masking-300k split={split}，语言={languages if filter_language else '全部'}...")
    ds = load_dataset("ai4privacy/pii-masking-300k", split=split, streaming=True)

    records = []
    for row in ds:
        # 语言过滤（如果指定了 languages）
        if filter_language and row.get("language") not in languages:
            continue

        rec = {
            "source_text": row["source_text"],
            "privacy_mask": row["privacy_mask"],
        }
        # 保留 language 字段（若数据集提供），供 _report_language_distribution 统计。
        # PIIDataset 只读 source_text / privacy_mask，多带字段不影响训练。
        if row.get("language") is not None:
            rec["language"] = row["language"]
        records.append(rec)

        if max_samples and len(records) >= max_samples:
            break

    print(f"[data] split={split} 加载 {len(records)} 条样本")
    # HF streaming 路径没有本地文件名，用数据集名做标识（同样含 "_all" 判定不适用，
    # 因此这里传空串，只做分布打印、不做分块截断报警）
    _report_language_distribution(records, split, max_samples=max_samples)
    dataset = PIIDataset(records, tokenizer, max_length=max_length,
                         label_scheme=label_scheme, merge_address=merge_address,
                         merge_adjacent=merge_adjacent)
    print(f"[data] split={split} 有效样本 {len(dataset)} 条")
    return dataset


def load_ai4privacy_data(
    tokenizer,
    max_samples: int = None,
    max_length: int = 512,
    languages: list = None,
    val_samples: int = None,
    data_dir: str = None,
    data_prefix: str = "all",
    label_scheme: str = "openai",
    merge_address: bool = False,
    merge_adjacent: bool = False,
):
    """加载 ai4privacy 数据（分别加载 train 和 validation split）。

    Returns:
        (train_dataset, val_dataset)
    """
    train_dataset = load_ai4privacy_split(
        tokenizer, split="train",
        max_samples=max_samples, max_length=max_length, languages=languages,
        data_dir=data_dir, data_prefix=data_prefix,
        label_scheme=label_scheme, merge_address=merge_address,
        merge_adjacent=merge_adjacent,
    )
    val_dataset = load_ai4privacy_split(
        tokenizer, split="validation",
        max_samples=val_samples, max_length=max_length, languages=languages,
        data_dir=data_dir, data_prefix=data_prefix,
        label_scheme=label_scheme, merge_address=merge_address,
        merge_adjacent=merge_adjacent,
    )
    return train_dataset, val_dataset


def _report_padding_efficiency(lengths, batch_size, mega_mult, tag="train",
                               n_trials=3, seed=42):
    """对比随机 batching 与长度分组 batching 的 padding 开销。

    padding token 数 = sum over batches of (batch_max_len * batch_size - sum(len))。
    随机划分有方差，故多次模拟取均值；分组划分按 mega-batch 策略确定性计算。
    """
    import random as _random

    n = len(lengths)
    if n == 0 or batch_size <= 0:
        return
    real = sum(lengths)

    def pad_of(batches):
        p = 0
        for b in batches:
            m = max(lengths[i] for i in b)
            p += m * len(b) - sum(lengths[i] for i in b)
        return p

    # 随机 batching：多轮模拟取均值
    rnd_pad = 0
    for t in range(n_trials):
        rng = _random.Random(seed + t)
        idx = list(range(n))
        rng.shuffle(idx)
        rnd_pad += pad_of([idx[i:i + batch_size] for i in range(0, n, batch_size)])
    rnd_pad /= n_trials

    # 长度分组 batching：与 LengthGroupedBatchSampler(shuffle=True) 同策略
    rng = _random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    mega = max(1, mega_mult) * batch_size
    grouped = []
    for s in range(0, n, mega):
        chunk = sorted(idx[s:s + mega], key=lambda i: lengths[i])
        grouped += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    grp_pad = pad_of(grouped)

    rnd_tot, grp_tot = real + rnd_pad, real + grp_pad
    print(f"[padding] {tag}: 真实 token {real/1e6:.1f}M")
    print(f"[padding]   随机 batching      -> 计算量 {rnd_tot/1e6:.1f}M "
          f"(padding {rnd_pad/1e6:.1f}M, 浪费 {rnd_pad/rnd_tot*100:.1f}%)")
    print(f"[padding]   长度分组 batching  -> 计算量 {grp_tot/1e6:.1f}M "
          f"(padding {grp_pad/1e6:.1f}M, 浪费 {grp_pad/grp_tot*100:.1f}%)")
    if rnd_tot > 0:
        print(f"[padding]   节省计算量 {(1-grp_tot/rnd_tot)*100:.1f}%")


def build_dataloaders(cfg, tokenizer):
    """构建训练/验证 DataLoader。

    直接用 ai4privacy 的 train/validation split，不再自己划分。
    """
    # 加载数据（分别加载 train 和 validation split）
    data_dir = cfg.get("data_dir", None)
    data_prefix = cfg.get("data_prefix", "all")
    train_set, val_set = load_ai4privacy_data(
        tokenizer=tokenizer,
        max_samples=cfg.get("max_samples"),
        max_length=cfg.get("max_length", 512),
        languages=cfg.get("languages"),  # None 表示用全部语言
        val_samples=cfg.get("val_samples"),
        data_dir=data_dir,
        data_prefix=data_prefix,
        label_scheme=cfg.get("label_scheme", "openai"),
        merge_address=cfg.get("merge_address", False),
        merge_adjacent=cfg.get("merge_adjacent", False),
    )

    if len(train_set) == 0:
        raise ValueError("训练集没有有效样本")

    # 构建 collator
    collator = PIIPadCollator(pad_token_id=tokenizer.pad_token_id)

    batch_size = cfg.get("batch_size", 4)
    num_workers = cfg.get("num_workers", 2)
    use_lgb = cfg.get("length_grouped_batching", False)

    if use_lgb:
        # 长度分组采样：混训医疗(中位633/P90 3507)+通用(中位75)时长度双峰，
        # 随机 shuffle 会让整批 pad 到批内最长，浪费可达数倍。
        mega_mult = cfg.get("length_grouped_mega_mult", 50)
        train_sampler = LengthGroupedBatchSampler(
            train_set.lengths, batch_size,
            mega_mult=mega_mult, shuffle=True, seed=cfg.get("seed", 42),
        )
        _report_padding_efficiency(train_set.lengths, batch_size,
                                   mega_mult, "train")
        train_loader = DataLoader(
            train_set, batch_sampler=train_sampler, collate_fn=collator,
            num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        )
    else:
        train_sampler = None
        train_loader = DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collator,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    val_loader = None
    if val_set is not None and len(val_set) > 0:
        if use_lgb:
            # 验证集不需要随机性，全局按长度排序分组，padding 最省
            val_sampler = LengthGroupedBatchSampler(
                val_set.lengths, batch_size, mega_mult=1, shuffle=False,
            )
            val_loader = DataLoader(
                val_set, batch_sampler=val_sampler, collate_fn=collator,
                num_workers=num_workers, pin_memory=torch.cuda.is_available(),
            )
        else:
            val_loader = DataLoader(
                val_set,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collator,
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
            )

    return train_loader, val_loader

    return train_loader, val_loader


@torch.no_grad()
def evaluate(model, val_loader, device) -> float:
    """计算验证集平均 loss。"""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in val_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        n_tokens = (batch["labels"] != -100).sum().item()
        if outputs.loss is not None:
            total_loss += outputs.loss.item() * n_tokens
        total_tokens += n_tokens
    model.train()
    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def evaluate_span_f1(model, tokenizer, records, device, max_length: int = 512,
                     num_samples: int = 1000, entity_mapping: dict = None,
                     label_scheme: str = "openai",
                     merge_address: bool = False,
                     merge_adjacent: bool = False) -> dict:
    """在验证集（可抽样）上计算 span 级指标。

    训练过程中每个 epoch 全量计算 span F1 代价较高，默认只抽样一部分样本。
    计算逻辑与 src/pii_eval.py 保持一致（逐样本累加，不跨样本去重）。

    Args:
        records: 原始记录 [{"source_text": ..., "privacy_mask": [...]}, ...]
        num_samples: 抽样条数；<=0 或 None 表示使用全部验证集
        label_scheme: 标签方案（"openai" / "meddies"），决定标签空间与真值映射
        merge_address: 真值是否需合并地址碎片（数据准备阶段已合并则保持 False）

    Returns:
        span 级 precision / recall / f1 / tp / fp / fn
    """
    from src.pii_dataset import (build_label_map, get_label_scheme,
                                 merge_address_fragments, merge_adjacent_spans)
    from src.pii_eval import _labels_to_char_spans, span_level_metrics
    from src.viterbi import ConstrainedViterbiDecoder, PresetBiases

    entity_labels, scheme_mapping = get_label_scheme(label_scheme)
    label2id, id2label = build_label_map(entity_labels)
    num_labels = len(label2id)
    decoder = ConstrainedViterbiDecoder(num_labels=num_labels, id2label=id2label)
    bias = PresetBiases.default()
    mapping = entity_mapping if entity_mapping is not None else scheme_mapping
    addr_label = ("address" if label_scheme == "meddies" else
                  "street_address" if label_scheme == "financial" else "PRIVATE_ADDRESS")

    subset = records
    if num_samples and num_samples > 0 and len(records) > num_samples:
        subset = random.sample(records, num_samples)

    model.eval()
    all_true_spans, all_pred_spans = [], []

    for rec in subset:
        text = rec["source_text"]

        true_spans = []
        for m in rec.get("privacy_mask") or []:
            # 未知标签 identity 透传，兼容已是目标体系命名的数据（如 Meddies mixed）
            lab = mapping.get(m["label"], m["label"])
            if lab and f"B-{lab}" in label2id:
                true_spans.append({"start": m["start"], "end": m["end"], "label": lab})
        if merge_address:
            true_spans = merge_address_fragments(true_spans, text,
                                                 address_label=addr_label)
        # 与训练侧 PIIDataset._prepare_mask 同口径。默认关闭以保持历史数字可复现；
        # 开启可消除非法 BIOES 序列（否则这些 span 必然同时计为 FP 与 FN），
        # 实测使 val_zh 精确匹配上限 0.9690 -> 0.9700。
        if merge_adjacent:
            true_spans, _ = merge_adjacent_spans(true_spans, text)
        all_true_spans.append(true_spans)

        encoding = tokenizer(
            text, return_offsets_mapping=True,
            truncation=True, max_length=max_length, return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(device)
        attn = encoding["attention_mask"].to(device)
        offset_mapping = encoding["offset_mapping"][0].tolist()

        logits = model(input_ids=input_ids, attention_mask=attn).logits[0]
        pred_labels = decoder.decode(
            logits, bias=bias,
            attention_mask=attn[0] if attn is not None else None,
        )
        all_pred_spans.append(
            _labels_to_char_spans(pred_labels, id2label, offset_mapping, text)
        )

    model.train()
    return span_level_metrics(all_true_spans, all_pred_spans)


def train(cfg: dict):
    set_seed(cfg.get("seed", 42))
    device = get_device()
    print(f"[device] {device}")

    # 0. 初始化监控器
    # 支持环境变量覆盖（调参脚本会设置），否则用 run_name 配置或时间戳
    import os, time as _time
    run_name = os.environ.get("RUN_NAME") or cfg.get("run_name")
    if not run_name:
        run_name = f"run_{_time.strftime('%Y%m%d_%H%M%S')}"
    output_root = os.environ.get("OUTPUT_DIR", "outputs/runs")

    monitor = get_monitor(
        run_name=run_name,
        output_dir=output_root,
        config=cfg,
    )
    print(f"[monitor] 实验: {run_name}, 目录: {monitor.run_dir}")

    # 1. 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_name"],
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. 构建模型（标签体系由 label_scheme 决定）
    from src.pii_dataset import get_label_scheme
    label_scheme = cfg.get("label_scheme", "openai")
    merge_address = cfg.get("merge_address", False)
    merge_adjacent = cfg.get("merge_adjacent", False)
    entity_labels, _ = get_label_scheme(label_scheme)
    num_labels = 1 + len(entity_labels) * 4  # O + N类 × 4 BIOES
    print(f"[model] label_scheme={label_scheme}，{len(entity_labels)} 类 -> {num_labels} 个 BIOES 标签")

    # Banded Attention 窗口大小
    banded_window_size = cfg.get("banded_window_size", 128)

    # 梯度检查点：4D banded mask 使 attention 退回 naive 实现，注意力矩阵为
    # [B,heads,S,S]。S=6144 时约 1.2GB/层 × 28 层，L20 46GB 全量微调必 OOM。
    # 长序列训练必须开启（代价约 +30% 时间）。
    grad_ckpt = cfg.get("gradient_checkpointing", False)
    if grad_ckpt:
        print(f"[model] gradient_checkpointing=on（max_length={cfg.get('max_length',512)}）")

    # 加载精度。默认 fp32 保持旧实验可复现；长序列全量微调建议 bf16（省约 13.5 GiB）
    load_dtype = cfg.get("load_dtype", "fp32")
    print(f"[model] load_dtype={load_dtype}")

    print(f"[model] 加载 {cfg['model_name']} 并改造成双向分类器（{label_scheme} {len(entity_labels)}类，{num_labels}个标签，Banded window={banded_window_size}）...")

    print("[model] 使用 Qwen3.5 架构（Gated DeltaNet + Gated Attention）")
    model = Qwen35PIIModel.from_pretrained(
        cfg["model_name"],
        num_labels=num_labels,
        banded_window_size=banded_window_size,
        gradient_checkpointing=grad_ckpt,
        load_dtype=cfg.get("load_dtype", "fp32"),
    )

    # 把标签体系挂到模型实例上，save_pretrained 时会写入 pii_config.json。
    # 评测端据此校验，避免 openai/meddies 两套 37 标签方案混用导致结果静默全错。
    model.label_scheme = label_scheme
    model.entity_labels = list(entity_labels)

    # 3. 冻结或全量训练 backbone。
    freeze_backbone = cfg.get("freeze_backbone", True)
    if freeze_backbone:
        for param in model.backbone.parameters():
            param.requires_grad = False
        print("[model] 冻结 backbone，只训练分类头")
    else:
        print("[model] 全量微调：解冻所有参数")

    model.to(device)
    model.train()

    # 打印可训练参数
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[model] 可训练参数: {trainable_params:,} / {total_params:,} ({trainable_params/total_params*100:.2f}%)")

    # 4. 构建数据
    train_loader, val_loader = build_dataloaders(cfg, tokenizer)

    # 5. 优化器
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params,
        lr=float(cfg.get("learning_rate", 1e-3)),
        weight_decay=cfg.get("weight_decay", 0.01),
    )

    epochs = cfg.get("num_epochs", 3)
    grad_accum = cfg.get("gradient_accumulation_steps", 1)
    total_steps = max(1, ((len(train_loader) + grad_accum - 1) // grad_accum) * epochs)
    warmup_steps = int(total_steps * cfg.get("warmup_ratio", 0.1))

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # 6. 训练循环
    output_dir = Path(cfg.get("output_dir", "outputs/pii_classifier"))
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[train] epochs={epochs} steps={total_steps} warmup={warmup_steps}")
    print(f"[train] batch={cfg.get('batch_size')} accum={grad_accum}")

    global_step = 0
    best_val = float("inf")
    best_span_f1 = 0.0
    # 冻结 backbone 时只存分类头；全量微调/部分微调必须保存 backbone，否则更新会丢失
    save_backbone = any(p.requires_grad for p in model.backbone.parameters())
    log_every = cfg.get("log_every", 10)
    save_every = cfg.get("save_every", 500)
    max_grad_norm = cfg.get("max_grad_norm", 1.0)

    model.train()
    for epoch in range(epochs):
        running_loss, running_tokens = 0.0, 0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}

            # 前向。每个累积组（包括尾批）都按实际 micro-batch 数归一化。
            group_start = (step // grad_accum) * grad_accum
            accum_size = min(grad_accum, len(train_loader) - group_start)
            outputs = model(**batch)
            loss = outputs.loss / accum_size

            # 反向
            loss.backward()

            # 统计
            n_tokens = (batch["labels"] != -100).sum().item()
            running_loss += outputs.loss.item() * n_tokens
            running_tokens += n_tokens

            # 梯度累积
            if (step + 1) % grad_accum == 0 or step + 1 == len(train_loader):
                grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % log_every == 0:
                    avg_loss = running_loss / max(running_tokens, 1)
                    lr = scheduler.get_last_lr()[0]
                    print(
                        f"[step {global_step}/{total_steps}] "
                        f"epoch={epoch+1} loss={avg_loss:.4f} lr={lr:.2e}"
                    )
                    # 记录到监控器
                    monitor.log(
                        step=global_step,
                        loss=avg_loss,
                        lr=lr,
                        grad_norm=float(grad_norm),
                        epoch=epoch + 1,
                    )
                    running_loss, running_tokens = 0.0, 0

                if save_every and global_step % save_every == 0:
                    monitor.save_checkpoint(model, tokenizer, name=f"checkpoint-{global_step}",
                                            save_backbone=save_backbone)
                    print(f"[save] checkpoint-{global_step}")

        # epoch 结束，评估
        if val_loader is not None:
            val_loss = evaluate(model, val_loader, device)
            print(f"[eval] epoch={epoch+1} val_loss={val_loss:.4f}")

            # span F1（可选，默认抽样一部分验证集以控制开销）
            span_f1 = None
            if cfg.get("eval_span_f1", False):
                val_records = getattr(getattr(val_loader, "dataset", None), "records", None)
                if val_records:
                    span_metrics = evaluate_span_f1(
                        model, tokenizer, val_records, device,
                        max_length=cfg.get("max_length", 512),
                        num_samples=cfg.get("span_f1_samples", 1000),
                        label_scheme=label_scheme,
                        merge_address=merge_address,
                        merge_adjacent=merge_adjacent,
                    )
                    span_f1 = span_metrics["f1"]
                    print(
                        f"[eval] epoch={epoch+1} span_f1={span_f1:.4f} "
                        f"(P={span_metrics['precision']:.4f}, R={span_metrics['recall']:.4f})"
                    )
                else:
                    print("[eval] 警告: 验证集缺少原始 records，跳过 span F1")

            # 记录到监控器（span_f1 为 None 时 monitor 会跳过）
            monitor.log_eval(
                step=global_step,
                val_loss=val_loss,
                span_f1=span_f1,
                epoch=epoch + 1,
            )

            # 选择最佳 checkpoint：默认按 val_loss，可配置为 span_f1
            select_by = cfg.get("select_best_by", "val_loss")
            is_best = False
            if select_by == "span_f1" and span_f1 is not None:
                if span_f1 > best_span_f1:
                    best_span_f1 = span_f1
                    is_best = True
            elif val_loss < best_val:
                best_val = val_loss
                is_best = True

            if is_best:
                monitor.save_checkpoint(model, tokenizer, name="best",
                                        save_backbone=save_backbone)
                print(
                    f"[save] 最佳模型 (val_loss={val_loss:.4f}, "
                    f"span_f1={span_f1 if span_f1 is None else round(span_f1, 4)})"
                )

    # 保存最终模型
    monitor.save_checkpoint(model, tokenizer, name="final",
                            save_backbone=save_backbone)
    print(f"[done] 模型已保存到 {monitor.run_dir / 'checkpoints' / 'final'}")

    # 结束监控，保存摘要
    summary = monitor.finish()
    print(f"[monitor] 实验摘要: {summary}")


def main():
    parser = argparse.ArgumentParser(description="PII 分类器训练")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()