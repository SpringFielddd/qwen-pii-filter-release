"""约束 Viterbi 解码器（仿 OpenAI Privacy Filter）。

训练时不用 CRF，推理时加约束 Viterbi 解码 + 6 个可调偏置参数。

核心思想：
1. 硬编码 BIOES 合法转移规则（不让模型自己学）
2. Viterbi 解码时只允许合法转移
3. 6 个偏置参数控制 precision/recall 平衡

用法:
    from src.viterbi import ConstrainedViterbiDecoder, TransitionBias

    decoder = ConstrainedViterbiDecoder(num_labels=109)
    bias = TransitionBias()  # 默认偏置

    # 调整偏置（提高 recall）
    bias.span_entry = 2.0
    bias.span_continuation = 1.0

    # 解码
    spans = decoder.decode(logits, bias=bias)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from src.pii_dataset import ID2LABEL, LABEL2ID, NUM_LABELS, ENTITY_LABELS

# 屏蔽非法项用的大负数。不用 -inf 是为了避免整行全被屏蔽时产生 NaN，
# 与官方 opf/_core/decoding.py 的 _NEG_INF 取值一致。
_NEG_INF = -1e9


@dataclass
class TransitionBias:
    """6 个可调偏置参数（控制 precision/recall 平衡）。

    调大某个参数 → 更倾向对应的转移 → 影响 precision/recall

    提高 recall（更宽的 span）：
        - 调大 span_entry（更容易开始新 span）
        - 调大 span_continuation（更容易延长 span）

    提高 precision（更准的边界）：
        - 调小 span_entry（更难开始新 span）
        - 调大 span_closure（更容易结束 span）
    """

    # 控制 O 的持续性（保持背景的概率）
    background_persistence: float = 0.0

    # 控制 B 的进入（开始新 span 的概率）
    span_entry: float = 0.0

    # 控制 I 的继续（延长 span 的概率）
    span_continuation: float = 0.0

    # 控制 E 的结束（结束 span 的概率）
    span_closure: float = 0.0

    # 控制 E→B 的切换（连续 span 的概率）
    boundary_handoff: float = 0.0

    # 控制 S 的使用（单 token span 的概率）
    single_token: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "background_persistence": self.background_persistence,
            "span_entry": self.span_entry,
            "span_continuation": self.span_continuation,
            "span_closure": self.span_closure,
            "boundary_handoff": self.boundary_handoff,
            "single_token": self.single_token,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "TransitionBias":
        return cls(**d)


class ConstrainedViterbiDecoder:
    """约束 Viterbi 解码器。

    与标准 CRF 的区别：
    - 转移矩阵是手工设计的，不是模型学的
    - 只在推理时用，不参与训练
    - 6 个偏置参数可以手动调，不用重新训练
    """

    def __init__(self, num_labels: int = NUM_LABELS, id2label: dict = None):
        """初始化解码器。

        Args:
            num_labels: 标签数（默认 109）
            id2label: 标签映射（默认用全局 ID2LABEL）
        """
        self.num_labels = num_labels
        self.id2label = id2label if id2label is not None else ID2LABEL
        self._build_transition_rules()
        self._build_start_end_scores()
        # 转移分数矩阵缓存：同一次评估里 bias 不变，37×37 只需算一次
        self._trans_cache_key = None
        self._trans_cache = None

    def _parse_label(self, label_id: int) -> Tuple[str, Optional[str]]:
        """解析标签 ID，返回 (prefix, entity)。

        示例：
            id2label[0] = "O"          → ("O", None)
            id2label[1] = "B-TIME"     → ("B", "TIME")
            id2label[5] = "S-EMAIL"    → ("S", "EMAIL")
        """
        label = self.id2label.get(label_id, "O")
        if label == "O":
            return "O", None
        if "-" in label:
            prefix, entity = label.split("-", 1)
            return prefix, entity
        return "O", None

    def _is_allowed_transition(
        self, from_label_id: int, to_label_id: int
    ) -> bool:
        """判断转移是否合法（BIOES 规则）。

        合法转移：
            O   → O, B-*, S-*
            B-* → I-*, E-*
            I-* → I-*, E-*
            E-* → O, B-*, S-*
            S-* → O, B-*, S-*

        非法转移：
            O   → I-*, E-*（I/E 必须在 B 之后）
            B-* → B-*, S-*（B 之后必须接 I 或 E）
            I-* → B-*, S-*（I 之后必须接 I 或 E）
            ...
        """
        from_prefix, from_entity = self._parse_label(from_label_id)
        to_prefix, to_entity = self._parse_label(to_label_id)

        # O 的转移
        if from_prefix == "O":
            return to_prefix in ("O", "B", "S")

        # B 的转移
        if from_prefix == "B":
            # 必须接同一实体的 I 或 E
            if to_prefix in ("I", "E"):
                return to_entity == from_entity
            return False

        # I 的转移
        if from_prefix == "I":
            # 必须接同一实体的 I 或 E
            if to_prefix in ("I", "E"):
                return to_entity == from_entity
            return False

        # E 的转移
        if from_prefix == "E":
            return to_prefix in ("O", "B", "S")

        # S 的转移
        if from_prefix == "S":
            return to_prefix in ("O", "B", "S")

        return False

    def _build_transition_rules(self):
        """构建转移规则矩阵。

        allowed[i, j] = True 表示从标签 i 到标签 j 是合法转移
        """
        self.allowed = torch.zeros(
            self.num_labels, self.num_labels, dtype=torch.bool
        )

        for i in range(self.num_labels):
            for j in range(self.num_labels):
                self.allowed[i, j] = self._is_allowed_transition(i, j)

    def _build_start_end_scores(self):
        """构建序列首尾的约束分数（对齐官方 opf/_core/decoding.py）。

        转移矩阵只能约束相邻两个标签，管不到序列的第一个和最后一个位置，
        需要额外的 start / end 向量补上这两端：

            序列开头只允许 O / B-* / S-*（I 和 E 前面必须有 B）
            序列结尾只允许 O / E-* / S-*（B 和 I 后面必须有 E 才闭合）

        缺了这两项，解码会产生以 I-person 开头或以 B-person 结尾的结构非法
        序列（实测 1,000 条中文里约 0.8% 会触发）。
        """
        self.start_scores = torch.full(
            (self.num_labels,), _NEG_INF, dtype=torch.float32
        )
        self.end_scores = torch.full(
            (self.num_labels,), _NEG_INF, dtype=torch.float32
        )
        # 背景标签 id（padding 位置回填用），BIOES 体系里通常是 0
        self._background_id = 0
        for i in range(self.num_labels):
            prefix, _ = self._parse_label(i)
            if prefix == "O":
                self._background_id = i
            if prefix in ("O", "B", "S"):
                self.start_scores[i] = 0.0
            if prefix in ("O", "E", "S"):
                self.end_scores[i] = 0.0

    def _get_bias_score(
        self, from_label_id: int, to_label_id: int, bias: TransitionBias
    ) -> float:
        """根据偏置参数计算转移分数加成。

        Args:
            from_label_id: 起始标签 ID
            to_label_id: 目标标签 ID
            bias: 偏置参数

        Returns:
            分数加成（加到 logit 上）
        """
        from_prefix, _ = self._parse_label(from_label_id)
        to_prefix, _ = self._parse_label(to_label_id)

        score = 0.0

        # O → O：background_persistence
        if from_prefix == "O" and to_prefix == "O":
            score += bias.background_persistence

        # O → B：span_entry；O → S：span_entry + single_token
        elif from_prefix == "O" and to_prefix == "B":
            score += bias.span_entry
        elif from_prefix == "O" and to_prefix == "S":
            score += bias.span_entry + bias.single_token

        # B → I 或 I → I：span_continuation
        elif (from_prefix == "B" and to_prefix == "I") or \
             (from_prefix == "I" and to_prefix == "I"):
            score += bias.span_continuation

        # I → E 或 B → E：span_closure
        elif (from_prefix == "I" and to_prefix == "E") or \
             (from_prefix == "B" and to_prefix == "E"):
            score += bias.span_closure

        # E → B 或 S → B：boundary_handoff
        elif (from_prefix == "E" and to_prefix == "B") or \
             (from_prefix == "S" and to_prefix == "B"):
            score += bias.boundary_handoff

        return score

    def decode(
        self,
        logits: torch.Tensor,
        bias: Optional[TransitionBias] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> List[int]:
        """Viterbi 解码，输出最优标签序列。

        Args:
            logits: [seq_len, num_labels] 的 token 分类 logits
            bias: 偏置参数（默认全 0）
            attention_mask: [seq_len]，1=有效 token，0=padding（可选）

        Returns:
            最优标签序列 [seq_len]
        """
        if bias is None:
            bias = TransitionBias()

        seq_len, num_labels = logits.shape

        # 统一放到 CPU：dp 在 CPU 上构建，若 logits 留在 GPU，
        # 逐元素赋值会触发 seq_len×num_labels 次 GPU->CPU 同步（约 1.9 万次），
        # 这是原先单条样本耗时 ~0.4s 的主要原因
        logits = logits.detach().to("cpu", torch.float32)

        # 如果提供了 attention_mask，把 padding 位置的 logit 设为 -inf
        if attention_mask is not None:
            mask = attention_mask.detach().to("cpu").bool()
            logits = logits.clone()
            logits[~mask] = -float("inf")

        # 预计算转移分数矩阵 [num_labels, num_labels]，非法转移为 -inf。
        # 转移分数只与 (from_label, to_label) 有关、与 token 位置无关，
        # 因此同一 bias 下只需计算一次，而不是每个 token 都重算。
        cache_key = (
            bias.background_persistence, bias.span_entry,
            bias.span_continuation, bias.span_closure,
            bias.boundary_handoff, bias.single_token,
        )
        if self._trans_cache_key != cache_key:
            trans = torch.full((num_labels, num_labels), -float("inf"))
            for k in range(num_labels):
                for j in range(num_labels):
                    if self.allowed[k, j]:
                        trans[k, j] = self._get_bias_score(k, j, bias)
            self._trans_cache = trans
            self._trans_cache_key = cache_key
        trans = self._trans_cache

        # 动态规划
        # dp[i, j] = 到第 i 个 token 为止，最后一个标签是 j 的最大分数
        dp = torch.full((seq_len, num_labels), -float("inf"))
        # backpointer[i, j] = 到第 i 个 token 为止，最后一个标签是 j 时，前一个标签是什么
        backpointer = torch.zeros((seq_len, num_labels), dtype=torch.long)

        # 初始化第一个 token：叠加 start 约束，禁止以 I-* / E-* 开头
        dp[0] = logits[0] + self.start_scores.to(logits.device, logits.dtype)

        # 递推：内层 num_labels 的 k 循环用向量化替代。
        # torch.max 在并列最大值时返回第一个索引，与原实现「严格大于才更新」等价。
        for i in range(1, seq_len):
            # scores[k, j] = dp[i-1, k] + trans[k, j]
            scores = dp[i - 1].unsqueeze(1) + trans   # [num_labels, num_labels]
            best_score, best_prev = scores.max(dim=0)  # [num_labels]

            dp[i] = best_score + logits[i]
            backpointer[i] = best_prev

        # 末位叠加 end 约束，禁止以 B-* / I-* 结尾。
        # 有 padding 时末位 dp 可能全是 -inf，此时回退到最后一个有效位置。
        last_idx = seq_len - 1
        if attention_mask is not None:
            valid_idx = torch.nonzero(
                attention_mask.detach().to("cpu").bool().flatten()
            ).flatten()
            if len(valid_idx) > 0:
                last_idx = int(valid_idx[-1].item())

        final_scores = dp[last_idx] + self.end_scores.to(dp.device, dp.dtype)
        if not torch.isfinite(final_scores).any():
            # 兜底（对齐官方实现）：整行被屏蔽时退化为纯 argmax，避免 NaN
            return logits.argmax(dim=1).tolist()

        # 回溯找最优路径
        best_path = []
        best_last = final_scores.argmax().item()
        best_path.append(best_last)

        for i in range(last_idx, 0, -1):
            best_last = backpointer[i, best_last].item()
            best_path.append(best_last)

        best_path.reverse()

        # padding 位置补背景标签，保持返回长度与输入一致
        if last_idx < seq_len - 1:
            best_path.extend([self._background_id] * (seq_len - 1 - last_idx))

        return best_path

    def decode_batch(
        self,
        logits: torch.Tensor,
        bias: Optional[TransitionBias] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> List[List[int]]:
        """批量 Viterbi 解码。

        Args:
            logits: [batch, seq_len, num_labels]
            bias: 偏置参数
            attention_mask: [batch, seq_len]

        Returns:
            批量标签序列 [[seq_len], ...]
        """
        batch_size, seq_len, num_labels = logits.shape

        results = []
        for i in range(batch_size):
            mask = attention_mask[i] if attention_mask is not None else None
            path = self.decode(logits[i], bias=bias, attention_mask=mask)
            results.append(path)

        return results


# 预设的偏置参数组合
class PresetBiases:
    """预设的偏置参数组合。

    用法:
        bias = PresetBiases.high_recall()
        decoder = ConstrainedViterbiDecoder()
        spans = decoder.decode(logits, bias=bias)
    """

    @staticmethod
    def default() -> TransitionBias:
        """默认偏置（平衡 precision 和 recall）。"""
        return TransitionBias()

    @staticmethod
    def high_recall() -> TransitionBias:
        """高 recall（更宽的 span，可能误检）。"""
        return TransitionBias(
            span_entry=2.0,
            span_continuation=1.0,
            span_closure=-0.5,
            background_persistence=-1.0,
        )

    @staticmethod
    def high_precision() -> TransitionBias:
        """高 precision（更准的边界，可能漏检）。"""
        return TransitionBias(
            span_entry=-1.0,
            span_continuation=-0.5,
            span_closure=2.0,
            background_persistence=1.0,
        )

    @staticmethod
    def aggressive() -> TransitionBias:
        """激进模式（最大化 recall，宁可错杀）。"""
        return TransitionBias(
            span_entry=3.0,
            span_continuation=2.0,
            single_token=1.0,
            background_persistence=-2.0,
        )

    @staticmethod
    def conservative() -> TransitionBias:
        """保守模式（最大化 precision，宁可漏检）。"""
        return TransitionBias(
            span_entry=-2.0,
            span_continuation=-1.0,
            span_closure=3.0,
            background_persistence=2.0,
        )