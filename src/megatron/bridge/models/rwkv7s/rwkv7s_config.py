# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Builder configuration for the transformers-rwkv RWKV-7S implementation."""

from dataclasses import dataclass
from typing import Any, ClassVar

from megatron.bridge.models.rwkv7.rwkv7_config import RWKV7ModelConfig


@dataclass(kw_only=True)
class RWKV7SModelConfig(RWKV7ModelConfig):
    """RWKV-7S architecture plus Megatron training and serialization settings.

    The HF configuration stores RWKV-7S-specific MoE, DeepEmbed, ROSA, loop,
    AutoDeco, LightMTP, and TimeMix rank fields; the nested transformer
    configuration owns distributed training settings.
    """

    builder: ClassVar[str] = "megatron.bridge.models.rwkv7s.RWKV7SModelBuilder"
    freeze_inactive_modules: bool = True
    """Freeze modules excluded from the active loss (AutoDeco, unused MTP, unused loop_gate)."""
    router_bias_update_rate: float = 0.0
    """Aux-loss-free sigmoid router bias update step size; zero disables updates."""
    use_te_projections: bool = False
    """Replace TimeMix r/k/v/o and shared_experts linears with TransformerEngine Linear (uses FlashRWKV2 T0)."""

    def resolved_hf_config(self) -> dict[str, Any]:
        """Apply declared architecture overrides to the HF construction config."""
        resolved = {
            **self.hf_config,
            "num_hidden_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "num_attention_heads": self.num_attention_heads,
            "head_size": self.kv_channels,
            "vocab_size": self.vocab_size,
            "context_length": self.seq_length,
            "tie_word_embeddings": self.share_embeddings_and_output_weights,
        }
        if self.ffn_hidden_size is not None:
            resolved["shared_expert_intermediate_size"] = self.ffn_hidden_size
        if self.num_moe_experts is not None:
            resolved["num_experts"] = self.num_moe_experts
        if self.moe_ffn_hidden_size is not None:
            resolved["moe_intermediate_size"] = self.moe_ffn_hidden_size
        if self.moe_router_topk is not None:
            resolved["num_experts_per_tok"] = self.moe_router_topk
        return resolved

    def _get_num_floating_point_operations_with_runtime_stats(
        self, batch_size: int, seqlen_sum: int | None = None, **kwargs: Any
    ) -> float:
        """Estimate active full-parameter training FLOPs with linear sequence scaling.

        Uses forward plus two backward passes over active TimeMix, MoE (shared +
        top-k routed), router, DeepEmbed, ROSA, LM head, and optional LightMTP
        projections. Elementwise operations and LoRA GEMMs are omitted.
        """
        c = self.resolved_hf_config()
        h, layers = c["hidden_size"], c["num_hidden_layers"]
        tokens = seqlen_sum if seqlen_sum is not None else batch_size * self.seq_length
        active_ffn = c["shared_expert_intermediate_size"] + c["num_experts_per_tok"] * c["moe_intermediate_size"]
        deep_embed = c["deep_embed_dim"]
        rosa = c["rosa_dim"]

        # TimeMix linears, low-rank controls, active MoE, router, DeepEmbed, ROSA, and LM head.
        matrices = layers * (4 * h * h + 2 * h * active_ffn + h * c["num_experts"])
        matrices += layers * 2 * h * (c["decay_low_rank_dim"] + c["a_low_rank_dim"] + c["gate_low_rank_dim"])
        matrices += (layers - 1) * 2 * h * c["v_low_rank_dim"]
        matrices += layers * (2 * h * deep_embed + deep_embed * deep_embed + h * rosa)
        matrices += h * c["vocab_size"]
        if c.get("train_mtp", False) or c.get("mtp_loss_scaling_factor", 0.0) > 0:
            mtp_ffn = c["mtp_intermediate_size"]
            matrices += c["mtp_depth"] * (2 * h * h + 3 * h * mtp_ffn + h * c["vocab_size"])

        # DPLR WKV-7 recurrence per layer: 9 FLOPs per state entry per token.
        recurrent = layers * 9 * h * c["head_size"]
        return float(tokens * 3 * (2 * matrices + recurrent))
