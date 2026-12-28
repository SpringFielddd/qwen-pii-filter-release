"""Qwen3.5-2B 双向 token 分类器改造。

把 Qwen3.5-2B 的自回归 Decoder 改造成双向 token 分类器，用于 PII 检测。

Qwen3.5-2B 架构特点：
- 24 层 Transformer
- 混合架构：6 × (3 × Gated DeltaNet + 1 × Gated Attention)
- Gated DeltaNet（linear_attention）：自回归，难以改成双向
- Gated Attention（full_attention）：可以改成带 Banded 加性偏置的双向注意力

改造方案：
1. 保持 Gated DeltaNet 层自回归（索引：0-2, 4-6, 8-10, 12-14, 16-18, 20-22）
2. 把 Gated Attention 层改成带 Banded 加性偏置的双向注意力（索引：3, 7, 11, 15, 19, 23）
3. 添加分类头（hidden_size → num_labels）

用法:
    from src.pii_model_qwen35 import Qwen35PIIModel

    model = Qwen35PIIModel.from_pretrained(
        "/path/to/Qwen3.5-2B-Base",
        num_labels=37,
    )
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig
from transformers.modeling_outputs import TokenClassifierOutput


# Gated Attention 层的索引（每 4 层的第 4 层）
GATED_ATTENTION_LAYERS = [3, 7, 11, 15, 19, 23]


class Qwen35PIIModel(nn.Module):
    """Qwen3.5-2B 双向 token 分类器。

    结构：
        输入文本 → Token Embedding → 24 层 Transformer
        （Gated DeltaNet 保持自回归，Gated Attention 改成带 Banded 加性偏置的双向注意力）
        → 分类头
    """

    def __init__(self, config, num_labels: int, banded_window_size: int = 128,
                 gradient_checkpointing: bool = False,
                 load_dtype: str = "fp32"):
        super().__init__()
        self.config = config
        self.num_labels = num_labels
        self.banded_window_size = banded_window_size
        self.load_dtype = load_dtype

        # 加载预训练模型（只取 backbone，不取 lm_head）
        # Qwen3.5 是 Qwen3_5ForConditionalGeneration，需要用 trust_remote_code=True
        # 加载精度。fp32 是历史默认（保持旧实验可复现），但长序列全量微调下
        # fp32 的固定开销约 29 GiB（参数 7.0 + 梯度 7.0 + AdamW m/v 15.1），
        # L20 46GB 只剩约 15 GiB 给激活值，实测 max_length>=4096 必 OOM。
        # bf16 可省约 13.5 GiB（AdamW state 随参数 dtype 也变 bf16）。
        _dt = {"fp32": torch.float32, "float32": torch.float32,
               "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
               "fp16": torch.float16, "float16": torch.float16}.get(load_dtype)
        if _dt is None:
            raise ValueError(f"未知 load_dtype: {load_dtype!r}，可选 fp32/bf16/fp16")
        full_model = AutoModelForCausalLM.from_pretrained(
            config._name_or_path,
            config=config,
            dtype=_dt,
            trust_remote_code=True,
        )

        # Qwen3.5 是 vision-language 模型，取 text 部分
        # full_model.model 是语言模型部分
        if hasattr(full_model, 'model'):
            self.backbone = full_model.model
        else:
            # 如果没有 .model，直接用 full_model
            self.backbone = full_model

        # 识别 Gated Attention 层
        self._identify_gated_attention_layers()

        # 获取 hidden_size（Qwen3.5 的配置是嵌套的）
        hidden_size = getattr(config, 'hidden_size', None)
        if hidden_size is None and hasattr(config, 'text_config'):
            text_config = config.text_config
            if hasattr(text_config, 'hidden_size'):
                hidden_size = text_config.hidden_size
            elif isinstance(text_config, dict) and 'hidden_size' in text_config:
                hidden_size = text_config['hidden_size']
        if hidden_size is None:
            hidden_size = 2048  # Qwen3.5-2B 的默认值

        # 新分类头
        self.classifier = nn.Linear(hidden_size, num_labels)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

        # 梯度检查点（长序列必需，见 _enable_gradient_checkpointing 文档）
        self._gradient_checkpointing = False
        if gradient_checkpointing:
            self._enable_gradient_checkpointing()

    def _enable_gradient_checkpointing(self):
        """开启梯度检查点：不缓存各层激活，反向传播时重算，用算力换显存。

        为什么本项目特别需要它：
        `_build_banded_mask` 返回 4D 稠密掩码 [B, 1, S, S]。传入 4D mask 会使
        attention 无法走 FlashAttention（FA2 不支持任意 4D mask），退回 naive 实现，
        每层产生 [B, heads, S, S] 的注意力矩阵：

            S=6144, heads=16 → 1×16×6144×6144×2B ≈ 1.2 GB / 层
            28 层全部保留供反向 → 约 33 GB，叠加约 30 GB 优化器状态 → OOM

        实测：L20 46GB，全量微调 1.88B，batch 1 @ max_length 6144，
        前两步（短文档）通过，第三步遇长文档即 OOM（44.34/44.39 GiB 用尽）。
        而 S=256 时同样计算仅约 2 MB/层，故历史实验从未暴露此问题。

        开启后每层激活在反向时重算，显存峰值降到单层量级，代价约 +30% 训练时间。
        """
        # gradient_checkpointing 与 KV cache 互斥，必须关闭 use_cache，
        # 否则 transformers 会告警并自动关掉 checkpointing
        self.backbone.config.use_cache = False
        if hasattr(self.config, "use_cache"):
            self.config.use_cache = False
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()
            self._gradient_checkpointing = True
            print("[model] 已开启 gradient_checkpointing（use_cache=False）")
        else:
            print("[warn] backbone 不支持 gradient_checkpointing_enable，已跳过")

    def _identify_gated_attention_layers(self):
        """识别 Gated Attention 层（每 4 层的第 4 层）。"""
        layers = self.backbone.layers
        print(f"[model] 总层数: {len(layers)}")

        # 根据 layer_types 识别（text_config 是对象，不是字典）
        layer_types = None
        if hasattr(self.config, 'text_config'):
            text_config = self.config.text_config
            # text_config 可能是对象或字典
            if hasattr(text_config, 'layer_types'):
                layer_types = text_config.layer_types
            elif isinstance(text_config, dict) and 'layer_types' in text_config:
                layer_types = text_config['layer_types']

        if layer_types:
            self.gated_attention_indices = [
                i for i, t in enumerate(layer_types) if t == 'full_attention'
            ]
        else:
            # 默认：每 4 层的第 4 层
            self.gated_attention_indices = GATED_ATTENTION_LAYERS

        print(f"[model] Gated Attention 层索引: {self.gated_attention_indices}")
        self.gated_deltanet_indices = [i for i in range(len(layers)) if i not in self.gated_attention_indices]
        print(f"[model] Gated DeltaNet 层索引: {self.gated_deltanet_indices}")

    def _build_banded_mask(self, attention_mask, window_size: int = 128):
        """构建全序列双向注意力的 Banded 加性偏置矩阵。

        Transformers 会将自定义 4D mask 原样传给 Qwen3.5 的注意力实现，
        后者把它加到 attention logits 上。因此这里的 0 不表示屏蔽：
        距当前位置不超过 window_size 的位置获得 +1 偏置，其他位置偏置为 0，
        但带外 token 仍参与注意力计算。window_size 控制偏置范围，不是可见窗口。

        Args:
            attention_mask: [batch, seq_len]，1=有效 token，0=padding
            window_size: 当前位置前后各自的偏置范围（默认 128）

        Returns:
            banded_mask: [batch, 1, seq_len, seq_len]，带内加性偏置为 1，带外为 0
        """
        batch_size, seq_len = attention_mask.shape
        device = attention_mask.device

        # 构造位置索引矩阵
        positions = torch.arange(seq_len, device=device).unsqueeze(0) - \
                    torch.arange(seq_len, device=device).unsqueeze(1)
        banded = (positions.abs() <= window_size).float()

        # 结合原始 attention_mask
        valid = attention_mask.unsqueeze(1).unsqueeze(2)
        banded = banded.unsqueeze(0).unsqueeze(0)
        banded_mask = banded * valid

        return banded_mask.to(dtype=self.backbone.dtype)

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        """前向传播。

        Args:
            input_ids: [batch, seq_len]
            attention_mask: [batch, seq_len]，1=有效 token，0=padding
            labels: [batch, seq_len]，token 级标签（-100 表示忽略）

        Returns:
            TokenClassifierOutput: loss, logits, hidden_states, attentions
        """
        batch_size, seq_len = input_ids.shape

        # 构造 Banded Attention 加性偏置矩阵
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, seq_len, device=input_ids.device, dtype=torch.long)

        banded_mask = self._build_banded_mask(attention_mask, window_size=self.banded_window_size)

        # 前向 backbone（传入 Banded 加性偏置）
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=banded_mask,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state  # [batch, seq_len, hidden_size]

        # 分类头
        logits = self.classifier(hidden_states)  # [batch, seq_len, num_labels]

        # 计算 loss（用 CrossEntropyLoss）
        loss = None
        if labels is not None:
            if (labels != -100).any():
                loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            else:
                loss = logits.sum() * 0.0

        return TokenClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=hidden_states,
            attentions=getattr(outputs, 'attentions', None),
        )

    @classmethod
    def from_pretrained(cls, model_name_or_path, num_labels: int,
                        banded_window_size: int = 128,
                        gradient_checkpointing: bool = False,
                        load_dtype: str = "fp32", **kwargs):
        """从预训练模型创建。

        Args:
            model_name_or_path: 模型路径或 HuggingFace 名称
            num_labels: 分类标签数
            banded_window_size: Banded Attention 窗口大小（默认 128）
            gradient_checkpointing: 是否开启梯度检查点（长序列训练必需，
                见 _enable_gradient_checkpointing 的显存分析）
        """
        config = AutoConfig.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        )
        config._name_or_path = model_name_or_path
        config.banded_window_size = banded_window_size

        return cls(config, num_labels=num_labels, banded_window_size=banded_window_size,
                   gradient_checkpointing=gradient_checkpointing,
                   load_dtype=load_dtype)

    def save_pretrained(self, save_directory, save_backbone: bool = False):
        """保存模型。

        Args:
            save_directory: 保存目录
            save_backbone: 是否保存 backbone。默认 False（冻结时不需要重复保存）。
        """
        import os
        import json
        os.makedirs(save_directory, exist_ok=True)

        # 保存 backbone（可选）
        if save_backbone:
            self.backbone.save_pretrained(save_directory)

        # 保存分类头
        classifier_path = os.path.join(save_directory, "classifier.pt")
        torch.save(self.classifier.state_dict(), classifier_path)

        # 获取 hidden_size（Qwen3.5 的配置是嵌套的）
        hidden_size = getattr(self.config, 'hidden_size', None)
        if hidden_size is None and hasattr(self.config, 'text_config'):
            text_config = self.config.text_config
            if hasattr(text_config, 'hidden_size'):
                hidden_size = text_config.hidden_size
            elif isinstance(text_config, dict) and 'hidden_size' in text_config:
                hidden_size = text_config['hidden_size']
        if hidden_size is None:
            hidden_size = 2048

        # 保存配置
        config_dict = {
            "num_labels": self.num_labels,
            "hidden_size": hidden_size,
            "backbone_path": self.config._name_or_path,
            "banded_window_size": self.banded_window_size,
            # 标签体系。两套方案（openai / meddies）都是 37 个 BIOES 标签，
            # 数量相同但 id 语义完全不同，用错方案评测不会报错、结果全错。
            # 因此必须落盘，评测时据此校验。由 pii_train 在建模后写到实例上。
            "label_scheme": getattr(self, "label_scheme", None),
            "entity_labels": getattr(self, "entity_labels", None),
        }
        with open(os.path.join(save_directory, "pii_config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)

    @classmethod
    def from_saved(cls, save_directory, num_labels: int, backbone_path: str = None):
        """从保存的目录加载。

        Args:
            save_directory: 保存目录（包含 classifier.pt 和 pii_config.json）
            num_labels: 分类标签数
            backbone_path: backbone 模型路径。如果为 None，从 pii_config.json 读取。
        """
        import os
        import json

        # 加载配置
        with open(os.path.join(save_directory, "pii_config.json"), "r") as f:
            config_dict = json.load(f)

        # 确定 backbone 路径
        # 优先使用 checkpoint 内保存的完整 backbone（全量微调/部分微调场景）；
        # 冻结 backbone 时 checkpoint 内没有 model.safetensors，回退到 pii_config.json
        if backbone_path is None:
            if os.path.exists(os.path.join(save_directory, "model.safetensors")):
                backbone_path = save_directory
            else:
                backbone_path = config_dict.get("backbone_path", save_directory)

        # 创建模型
        config = AutoConfig.from_pretrained(
            backbone_path,
            trust_remote_code=True,
        )
        config._name_or_path = backbone_path
        config.banded_window_size = config_dict.get("banded_window_size", 128)

        model = cls(config, num_labels=config_dict["num_labels"],
                    banded_window_size=config_dict.get("banded_window_size", 128))

        # 加载分类头
        classifier_path = os.path.join(save_directory, "classifier.pt")
        model.classifier.load_state_dict(torch.load(classifier_path, map_location="cpu"))

        return model
