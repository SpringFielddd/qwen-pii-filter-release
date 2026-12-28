"""PII 数据集处理。

把 ai4privacy/pii-masking-300k 的字符级 span 转成 Qwen token 级 BIOES 标签。

数据格式：
    source_text: 原始文本
    privacy_mask: [{"value": "...", "start": int, "end": int, "label": "USERNAME"}, ...]

输出：
    input_ids: [seq_len]
    labels: [seq_len]，BIOES 标签 ID（-100 表示忽略）
    attention_mask: [seq_len]
"""

import random
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset


# 标签体系、映射表、地址合并逻辑统一放在 src/pii_labels.py（纯 Python，不依赖 torch），
# 这里 re-export 以保持既有 import 路径（src.pii_dataset.ENTITY_LABELS 等）不变。
from src.pii_labels import (  # noqa: F401
    ENTITY_LABELS,
    ENTITY_LABELS_27,
    ID2LABEL,
    LABEL2ID,
    LABEL_SCHEMES,
    MAPPING_27_TO_9,
    MAPPING_27_TO_MEDDIES,
    MEDDIES_LABELS,
    NUM_LABELS,
    build_label_map,
    char_span_to_token_labels,
    get_label_scheme,
    map_27_to_9,
    merge_address_fragments,
    merge_adjacent_spans,
)


class PIIDataset(Dataset):
    """PII 数据集。

    把字符级 PII span 转成 Qwen token 级 BIOES 标签。支持三套标签体系：
      - "openai"：OpenAI Privacy Filter 9 大类（ai4privacy/pii-masking-300k、openpii-1.5m）
      - "meddies"：Meddies 9 类临床去标识化标签（Meddies/meddies-pii-mixed）
      - "financial"：Gretel Financial 29 类原生金融标签
    """

    def __init__(
        self,
        records: List[Dict],
        tokenizer,
        max_length: int = 512,
        label_scheme: str = "openai",
        merge_address: bool = False,
        merge_adjacent: bool = False,
    ):
        """
        Args:
            records: 数据记录列表
            tokenizer: Qwen tokenizer
            max_length: 最大 token 长度
            label_scheme: 标签方案，"openai"（旧，9 大类）或 "meddies"（医疗，9 类）
            merge_address: 是否把地址字段碎片合并成整体 address span。
                混入 openpii 数据训练 meddies 方案时必须开启，否则地址口径不一致。
            merge_adjacent: 是否合并紧邻同类 span（修 BIOES 非法转移）。
                **默认 False 以保持历史数字可复现** —— 开启会改变真值 span，
                实测使 val_zh 精确匹配上限从 0.9690 变为 0.9700（+0.10 点）。
                由 scripts/prepare_meddies_zh.py 生成的数据已在落盘前完成合并，
                此处保持 False 即可（重复合并是幂等的）；
                只有直接喂未处理的原始数据（如 val_zh.jsonl）时才需要 True。
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        # 保留原始记录，供训练期间的 span F1 评估使用
        self.records = records

        self.label_scheme = label_scheme
        self.entity_labels, self.entity_mapping = get_label_scheme(label_scheme)
        self.merge_address = merge_address
        self.merge_adjacent = merge_adjacent
        self.address_label = ("address" if label_scheme == "meddies" else
                              "street_address" if label_scheme == "financial" else "PRIVATE_ADDRESS")

        # 构建标签映射
        self.label2id, self.id2label = build_label_map(self.entity_labels)
        self.num_labels = len(self.label2id)

        print(f"[dataset] label_scheme={label_scheme} "
              f"({LABEL_SCHEMES[label_scheme]['desc']})，共 {self.num_labels} 个 BIOES 标签"
              f"{'，地址碎片合并=on' if merge_address else ''}"
              f"{'，紧邻同类合并=on' if merge_adjacent else ''}")

        n_dropped = 0
        for record in records:
            try:
                text = record["source_text"]
                mask, dropped = self._prepare_mask(record["privacy_mask"], text)
                n_dropped += dropped
                input_ids, labels, attention_mask = char_span_to_token_labels(
                    text=text,
                    privacy_mask=mask,
                    tokenizer=tokenizer,
                    max_length=max_length,
                    label2id=self.label2id,
                    entity_mapping=None,   # 已在 _prepare_mask 中映射
                )
                self.samples.append({
                    "input_ids": input_ids,
                    "labels": labels,
                    "attention_mask": attention_mask,
                })
            except Exception as e:
                # 跳过有问题的样本
                print(f"[warn] 跳过样本: {e}")
                continue
        if n_dropped:
            print(f"[dataset] 丢弃 {n_dropped} 个不在 {label_scheme} 标签体系内的 span")

    def _prepare_mask(self, privacy_mask: List[Dict], text: str) -> Tuple[List[Dict], int]:
        """把原始标签映射到目标体系，必要时合并地址碎片。

        Returns:
            (处理后的 privacy_mask, 被丢弃的 span 数)
        """
        mapped = []
        dropped = 0
        for m in privacy_mask:
            # 未知标签走 identity 透传，兼容已是目标体系命名的数据（如 Meddies mixed）
            lab = self.entity_mapping.get(m["label"], m["label"])
            if lab is None or f"B-{lab}" not in self.label2id:
                dropped += 1
                continue
            mapped.append({"label": lab, "start": m["start"], "end": m["end"],
                           "value": m.get("value")})
        if self.merge_address:
            mapped = merge_address_fragments(mapped, text,
                                             address_label=self.address_label)
        # 合并紧邻同类 span，消除 BIOES 非法转移（详见 merge_adjacent_spans 文档）。
        # 默认关闭以保持历史数字可复现：开启会改变真值 span，实测使 val_zh
        # 精确匹配上限 0.9690 -> 0.9700。prepare_meddies_zh.py 生成的数据
        # 已在落盘前完成合并，此处无需重复（且重复调用是幂等的）。
        if self.merge_adjacent:
            mapped, _ = merge_adjacent_spans(mapped, text)
        return mapped, dropped

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        return {
            "input_ids": torch.tensor(sample["input_ids"], dtype=torch.long),
            "labels": torch.tensor(sample["labels"], dtype=torch.long),
            "attention_mask": torch.tensor(sample["attention_mask"], dtype=torch.long),
        }

    @property
    def lengths(self) -> List[int]:
        """每个样本的 token 长度，供 LengthGroupedBatchSampler 使用。"""
        return [len(s["input_ids"]) for s in self.samples]


class PIIPadCollator:
    """把 batch 内不同长度的序列 padding 到相同长度。"""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(item["input_ids"].size(0) for item in batch)

        input_ids, labels, attention_mask = [], [], []
        for item in batch:
            pad_len = max_len - item["input_ids"].size(0)
            input_ids.append(
                torch.cat([
                    item["input_ids"],
                    torch.full((pad_len,), self.pad_token_id, dtype=torch.long),
                ])
            )
            labels.append(
                torch.cat([
                    item["labels"],
                    torch.full((pad_len,), -100, dtype=torch.long),
                ])
            )
            attention_mask.append(
                torch.cat([
                    item["attention_mask"],
                    torch.zeros(pad_len, dtype=torch.long),
                ])
            )

        return {
            "input_ids": torch.stack(input_ids),
            "labels": torch.stack(labels),
            "attention_mask": torch.stack(attention_mask),
        }


class LengthGroupedBatchSampler:
    """按长度分组的 batch sampler，用于降低 padding 浪费。

    混训「中文医疗 + 通用」时长度分布是双峰的（实测 Qwen tokenizer：医疗中位
    633 / P90 3507 / 最大 6967；通用中位 75 / 最大 619）。纯随机 shuffle 下，
    一个 batch 只要含一篇长医疗文档，整批都要 pad 到那个长度，浪费可达数倍。

    采用 mega-batch 策略（同 HF LengthGroupedSampler）：
      1. 全量索引随机打乱
      2. 切成 mega_mult*batch_size 大小的块
      3. 块内按长度排序，再切成 batch
      4. 打乱 batch 顺序
    这样既保留了跨 epoch 的随机性，又让同 batch 内长度接近。

    评测场景设 shuffle=False，则全局按长度排序分组，padding 最省。

    用法：
        loader = DataLoader(ds, batch_sampler=LengthGroupedBatchSampler(ds.lengths, 2))
    注意用了 batch_sampler 就不能再传 batch_size / shuffle / sampler / drop_last。
    """

    def __init__(self, lengths: List[int], batch_size: int, mega_mult: int = 50,
                 shuffle: bool = True, seed: int = 42):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.mega_mult = max(1, mega_mult)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        n = len(self.lengths)
        return (n + self.batch_size - 1) // self.batch_size

    def set_epoch(self, epoch: int) -> None:
        """显式设置 epoch，使多进程/可复现场景下 shuffle 可控。"""
        self.epoch = epoch

    def __iter__(self):
        n = len(self.lengths)
        rng = random.Random(self.seed + self.epoch)
        idx = list(range(n))

        if self.shuffle:
            rng.shuffle(idx)
        else:
            idx.sort(key=lambda i: self.lengths[i])

        mega = self.mega_mult * self.batch_size
        batches = []
        for s in range(0, n, mega):
            chunk = idx[s:s + mega]
            if self.shuffle:
                chunk.sort(key=lambda i: self.lengths[i])
            for b in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b:b + self.batch_size])

        if self.shuffle:
            rng.shuffle(batches)

        self.epoch += 1     # 下个 epoch 自动换一种分组
        return iter(batches)