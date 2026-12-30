# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Builder configuration for the transformers-rwkv RWKV-7S implementation."""

from dataclasses import dataclass
from functools import cache
from typing import Any, ClassVar, Literal

import torch

from megatron.bridge.models.rwkv7.rwkv7_config import RWKV7ModelConfig
from megatron.bridge.utils.import_utils import safe_import_from


RWKV7SLowPrecisionMode = Literal["bf16", "fp8", "nvfp4_mixed", "nvfp4_all"]


@cache
def _flashinfer_op(name: str) -> Any:
    module = "flashinfer.gemm" if name == "group_gemm_nvfp4_nt_groupwise" else "flashinfer"
    op, available = safe_import_from(module, name)
    return op if available else None


@dataclass(kw_only=True)
class RWKV7SModelConfig(RWKV7ModelConfig):
    """RWKV-7S architecture plus Megatron training and serialization settings.

    The HF configuration stores RWKV-7S-specific MoE, DeepEmbed, ROSA, loop,
    AutoDeco, and TimeMix rank fields. The nested transformer
    configuration owns distributed training settings.
    """

    builder: ClassVar[str] = "megatron.bridge.models.rwkv7s.RWKV7SModelBuilder"
    freeze_inactive_modules: bool = True
    """Freeze parameters that receive no gradient under the configured loss mode."""
    router_bias_update_rate: float = 0.0
    """Aux-loss-free sigmoid router bias update step size; zero disables updates."""
    use_te_projections: bool = True
    """Use Transformer Engine for projections unless overridden by a FlashInfer or weight-only backend."""
    low_precision_mode: RWKV7SLowPrecisionMode = "nvfp4_mixed"
    """Use BF16 masters. Mixed mode uses NVFP4 for both interior routed expert projections and FP8 elsewhere."""
    low_precision_edge_layers: int = 1
    """Keep this many layers at each end in FP8 in nvfp4_mixed mode."""
    use_flashinfer_grouped_experts: bool | None = None
    """Automatically select FlashInfer grouped NVFP4 on SM12x when unset."""
    expert_weight_only: bool = False
    """Use BF16, W8A16 or mixed W4A16 experts with FlashRWKV2 dense projections and slot-ordered EP reduction."""
    native_nvfp4_lora: bool = False
    """Use per-token W4A4 interior experts, W8A16 edges and an FP32 residual stream for synchronized LoRA."""
    prepack_frozen_weights: bool = False
    """Keep execution copies of frozen FlashInfer projections for forward and dgrad."""
    shard_frozen_bf16_master: bool = False
    """Partition frozen master rows across DP ranks, including expert banks at EP=1."""
    checkpoint_strategy: Literal["all", "selective", "none"] = "all"
    """Use checkpoint_layers, checkpoint just the MLP, or skip outer checkpoints."""
    wkv_checkpoint_interval: int = 16
    """Number of tokens between saved WKV boundaries."""
    ep_all_to_all_fp8: bool | None = None
    """Use FP8 for EP dispatch forward and combine backward. None follows projection precision."""
    ep_all_to_all_fp8_combine: bool | None = None
    """Use FP8 for EP combine forward and dispatch backward. None follows ep_all_to_all_fp8."""
    ep_hierarchical_group_size: int | None = None
    """Number of contiguous EP ranks per subgroup for two-level hierarchical A2A. None disables it."""
    ep_overlap_chunks: int = 1
    """Number of token chunks in the intra-layer EP communication pipeline."""

    def __post_init__(self) -> None:
        self.validate_low_precision()

    @property
    def aligned_experts(self) -> bool:
        """Whether to share dense projections and slot-ordered route reduction with irwkv."""
        return self.expert_weight_only or self.native_nvfp4_lora

    def validate_low_precision(self) -> None:
        """Validate the model-specific precision settings and enable their TE projections."""
        if self.low_precision_mode not in ("bf16", "fp8", "nvfp4_mixed", "nvfp4_all"):
            raise ValueError(f"Unsupported RWKV-7S low_precision_mode: {self.low_precision_mode!r}.")
        if self.use_flashinfer_grouped_experts is not None and type(self.use_flashinfer_grouped_experts) is not bool:
            raise ValueError("use_flashinfer_grouped_experts must be a bool or None.")
        if type(self.expert_weight_only) is not bool:
            raise ValueError("expert_weight_only must be a bool.")
        if type(self.native_nvfp4_lora) is not bool:
            raise ValueError("native_nvfp4_lora must be a bool.")
        if self.native_nvfp4_lora:
            if self.expert_weight_only or self.low_precision_mode != "nvfp4_mixed":
                raise ValueError("native_nvfp4_lora requires nvfp4_mixed with expert_weight_only disabled.")
            if self.hidden_size % 128 or self.resolved_hf_config()["moe_intermediate_size"] % 128:
                raise ValueError("native_nvfp4_lora requires hidden_size and moe_intermediate_size divisible by 128.")
            self.prepack_frozen_weights = True
        if self.aligned_experts:
            backend = "expert_weight_only" if self.expert_weight_only else "native_nvfp4_lora"
            if self.low_precision_mode not in ("bf16", "fp8", "nvfp4_mixed"):
                raise ValueError("expert_weight_only requires low_precision_mode='bf16', 'fp8' or 'nvfp4_mixed'.")
            if self.use_flashinfer_grouped_experts is False:
                raise ValueError(f"{backend} requires FlashInfer grouped experts.")
            if self.ep_all_to_all_fp8 or self.ep_all_to_all_fp8_combine:
                raise ValueError(f"{backend} requires ep_all_to_all_fp8 and ep_all_to_all_fp8_combine off.")
        if type(self.prepack_frozen_weights) is not bool:
            raise ValueError("prepack_frozen_weights must be a bool.")
        if type(self.shard_frozen_bf16_master) is not bool:
            raise ValueError("shard_frozen_bf16_master must be a bool.")
        if self.shard_frozen_bf16_master and not self.prepack_frozen_weights:
            raise ValueError("shard_frozen_bf16_master requires prepack_frozen_weights.")
        if self.checkpoint_strategy not in ("all", "selective", "none"):
            raise ValueError("checkpoint_strategy must be 'all', 'selective', or 'none'.")
        if type(self.wkv_checkpoint_interval) is not int or self.wkv_checkpoint_interval not in (16, 32, 64, 128):
            raise ValueError("wkv_checkpoint_interval must be 16, 32, 64, or 128.")
        if type(self.low_precision_edge_layers) is not int or self.low_precision_edge_layers < 0:
            raise ValueError("low_precision_edge_layers must be a nonnegative integer.")
        if self.ep_all_to_all_fp8 is not None and type(self.ep_all_to_all_fp8) is not bool:
            raise ValueError("ep_all_to_all_fp8 must be a bool or None.")
        if self.ep_all_to_all_fp8_combine is not None and type(self.ep_all_to_all_fp8_combine) is not bool:
            raise ValueError("ep_all_to_all_fp8_combine must be a bool or None.")
        group_size = self.ep_hierarchical_group_size
        if group_size is not None and (type(group_size) is not int or group_size < 2):
            raise ValueError("ep_hierarchical_group_size must be an integer >= 2 or None.")
        if type(self.ep_overlap_chunks) is not int or self.ep_overlap_chunks < 1:
            raise ValueError("ep_overlap_chunks must be a positive integer.")
        if self.low_precision_mode != "bf16":
            self.use_te_projections = True

    def resolved_use_flashinfer_grouped_experts(self, device: torch.device | None = None) -> bool:
        """Resolve automatic grouped expert selection on the execution device."""
        if self.aligned_experts:
            return True
        if self.use_flashinfer_grouped_experts is not None:
            return self.use_flashinfer_grouped_experts
        return (
            self.low_precision_mode in ("nvfp4_mixed", "nvfp4_all")
            and (device is None or device.type == "cuda")
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability(device) >= (12, 0)
            and _flashinfer_op("group_gemm_nvfp4_nt_groupwise") is not None
        )

    def resolved_ep_all_to_all_fp8(self) -> bool:
        """Resolve the wire precision from the explicit override or projection settings."""
        if self.ep_all_to_all_fp8 is not None:
            return self.ep_all_to_all_fp8
        return not self.aligned_experts and self.low_precision_mode != "bf16" and self.use_te_projections

    def resolved_ep_all_to_all_fp8_combine(self) -> bool:
        """Resolve the FP8 wire setting for combine forward and dispatch backward."""
        if self.ep_all_to_all_fp8_combine is not None:
            return self.ep_all_to_all_fp8_combine
        return self.resolved_ep_all_to_all_fp8()

    def resolved_ep_hierarchical_group_size(self, ep_size: int) -> int | None:
        """Resolve the subgroup size for the configured expert-parallel degree."""
        group_size = self.ep_hierarchical_group_size
        if group_size is None:
            return None
        if not 1 < group_size < ep_size or ep_size % group_size:
            raise ValueError("ep_hierarchical_group_size must be a proper divisor of expert_model_parallel_size.")
        return group_size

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
        top-k routed), router, DeepEmbed, ROSA, and LM head projections.
        Elementwise operations and LoRA GEMMs are omitted.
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

        # DPLR WKV-7 recurrence per layer: 9 FLOPs per state entry per token.
        recurrent = layers * 9 * h * c["head_size"]
        return float(tokens * 3 * (2 * matrices + recurrent))
