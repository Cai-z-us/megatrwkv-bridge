# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RWKV-7S recipes, aux-loss-free router callback, and SSO optimizer partition."""

from copy import deepcopy
from dataclasses import replace
from typing import Literal

import torch
from transformers import PretrainedConfig

from megatron.bridge.models.conversion.auto_bridge import AutoBridge
from megatron.bridge.models.conversion.utils import unwrap_model
from megatron.bridge.models.rwkv7s.modeling_rwkv7s import RWKV7SModel
from megatron.bridge.models.rwkv7s.rwkv7s_config import RWKV7SLowPrecisionMode
from megatron.bridge.peft.rwkv7 import RWKV7SLoRA
from megatron.bridge.recipes.gpt.vanilla_gpt import vanilla_gpt_pretrain_config
from megatron.bridge.training.callbacks import Callback, CallbackContext
from megatron.bridge.training.config import ConfigContainer


_SSO_SUFFIXES = (
    ".linear_attn.r_proj.weight",
    ".linear_attn.k_proj.weight",
    ".linear_attn.v_proj.weight",
    ".linear_attn.o_proj.weight",
    ".mlp.shared_experts.up_proj.weight",
    ".mlp.shared_experts.down_proj.weight",
    ".mlp.experts.up_proj",
    ".mlp.experts.down_proj",
    ".mlp.s1",
)


def rwkv7s_sso_param_group(param_name: str) -> Literal["sso", "adamw"]:
    """Classify an RWKV-7S parameter name into the SSO or AdamW optimizer group.

    Matches the ``dense2sparse-rwkv`` contract:
    - SSO: ``shared_experts.{up_proj,down_proj}``, ``experts.{up_proj,down_proj}``
      (per-expert matrix retraction), TimeMix ``r_proj/k_proj/v_proj/o_proj``,
      and ``DeepEmbed.s1``.
    - AdamW: embeddings, LM head, ``s_emb``, ``rosa_emb``, TimeMix low-rank
      controls (``w1/w2``, ``a1/a2``, ``v1/v2``, ``g1/g2``), norms, shifts,
      1D controls, FP32 router/loop weights, ``s2/s0/rosa_proj``, AutoDeco,
      and LoRA adapters.
    """
    prefix, _, weight_index = param_name.rpartition(".weight")
    if weight_index.isdecimal() and prefix.endswith((".mlp.experts.up_proj", ".mlp.experts.down_proj")):
        return "sso"
    return "sso" if param_name.endswith(_SSO_SUFFIXES) else "adamw"


class RWKV7SRouterBiasCallback(Callback):
    """Invalidate merged execution weights and update FP32 router biases after each optimizer step."""

    def on_train_step_end(self, context: CallbackContext) -> None:
        """Finalize each RWKV7SModel chunk, including weight-only runs with a zero bias update rate."""
        apply_update = not bool(context.skipped_iter)
        for model in unwrap_model(context.model):
            if isinstance(model, RWKV7SModel):
                model.update_router_bias(apply_update=apply_update)


def rwkv7s_pretrain_config(
    hf_config: PretrainedConfig,
    *,
    pretrained_checkpoint: str | None = None,
    peft: RWKV7SLoRA | None = None,
    use_megatron_fsdp: bool = False,
    router_bias_update_rate: float = 0.0,
    use_te_projections: bool | None = None,
    low_precision_mode: RWKV7SLowPrecisionMode | None = None,
    low_precision_edge_layers: int | None = None,
    expert_model_parallel_size: int | None = None,
) -> ConfigContainer:
    """Build a training config with BF16 weights and mixed NVFP4 compute.

    Configure the data source, tokenizer, output directories and training budget
    before calling ``pretrain`` or ``finetune``.
    """
    if router_bias_update_rate < 0:
        raise ValueError("router_bias_update_rate must be nonnegative.")

    ep_size = 1 if expert_model_parallel_size is None else expert_model_parallel_size
    if ep_size < 1 or hf_config.num_experts % ep_size:
        raise ValueError("expert_model_parallel_size must be a positive divisor of num_experts.")
    if low_precision_mode is None:
        low_precision_mode = "bf16" if use_te_projections is False else "nvfp4_mixed"
    if use_te_projections is None:
        use_te_projections = low_precision_mode != "bf16"
    if not use_te_projections and low_precision_mode in ("fp8", "nvfp4_mixed"):
        raise ValueError("RWKV-7S low_precision_mode requires use_te_projections for FP8 and NVFP4.")
    if low_precision_edge_layers is None:
        low_precision_edge_layers = 1 if low_precision_mode == "nvfp4_mixed" else 0

    cfg = vanilla_gpt_pretrain_config()
    hf_config = deepcopy(hf_config)
    hf_config.architectures = ["Rwkv7sForCausalLM"]
    cfg.model = replace(
        AutoBridge.from_hf_config(hf_config).get_model_config(),
        router_bias_update_rate=router_bias_update_rate,
        use_te_projections=use_te_projections,
        low_precision_mode=low_precision_mode,
        low_precision_edge_layers=low_precision_edge_layers,
    )
    cfg.dataset.seq_length = hf_config.context_length
    cfg.dataset.create_attention_mask = False
    cfg.tokenizer.vocab_size = hf_config.vocab_size
    cfg.peft = peft
    cfg.checkpoint.pretrained_checkpoint = pretrained_checkpoint
    cfg.model.perform_initialization = pretrained_checkpoint is None
    cfg.model.expert_model_parallel_size = ep_size
    cfg.optimizer.use_distributed_optimizer = cfg.ddp.use_distributed_optimizer = use_megatron_fsdp or ep_size > 1
    if use_megatron_fsdp:
        cfg.dist.use_megatron_fsdp = True
        cfg.ddp.use_megatron_fsdp = True
        cfg.ddp.data_parallel_sharding_strategy = "optim_grads"
        cfg.ddp.expert_data_parallel_sharding_strategy = "optim_grads"
        cfg.ddp.average_in_collective = False
        cfg.ddp.megatron_fsdp_main_grads_dtype = torch.float32
        cfg.ddp.megatron_fsdp_grad_comm_dtype = torch.float32
        cfg.ddp.overlap_grad_reduce = True
        cfg.checkpoint.ckpt_format = "fsdp_dtensor"
    return cfg


def rwkv7s_peft_config(
    hf_config: PretrainedConfig,
    *,
    pretrained_checkpoint: str,
    dim: int,
    alpha: int,
    use_nora: bool = False,
    use_te_projections: bool | None = None,
    low_precision_mode: RWKV7SLowPrecisionMode | None = None,
    low_precision_edge_layers: int | None = None,
    expert_model_parallel_size: int | None = None,
) -> ConfigContainer:
    """Build continued pretraining with frozen base weights and RWKV-7S LoRA/NoRA."""
    return rwkv7s_pretrain_config(
        hf_config,
        pretrained_checkpoint=pretrained_checkpoint,
        peft=RWKV7SLoRA(dim=dim, alpha=alpha, use_nora=use_nora),
        use_te_projections=use_te_projections,
        low_precision_mode=low_precision_mode,
        low_precision_edge_layers=low_precision_edge_layers,
        expert_model_parallel_size=expert_model_parallel_size,
    )


def rwkv7s_8gpu_pro6000_config(
    hf_config: PretrainedConfig,
    *,
    pretrained_checkpoint: str | None = None,
    peft: RWKV7SLoRA | None = None,
    use_megatron_fsdp: bool | None = None,
    router_bias_update_rate: float | None = None,
    use_te_projections: bool | None = None,
    low_precision_mode: RWKV7SLowPrecisionMode | None = None,
    low_precision_edge_layers: int | None = None,
    expert_model_parallel_size: int | None = None,
) -> ConfigContainer:
    """Build an RTX PRO 6000 Blackwell eight-GPU training recipe for RWKV-7S.

    Supports the 7.2B-derived sparse presets (``34.6b-a3.8b``, ``y360``, ``y28``, ``y60``)
    and two-round expanded models at 4096, 16384, 32768 and 65536 context lengths.
    Large expert banks that divide evenly across eight ranks default to EP=8 with
    data-parallel gradient synchronization and the distributed optimizer.
    """
    if (
        getattr(hf_config, "architecture_version", None) != "rwkv7s"
        or hf_config.vocab_size != 65536
        or hf_config.head_size != 64
        or hf_config.context_length not in (4096, 16384, 32768, 65536)
    ):
        raise ValueError(
            "PRO 6000 x8 requires an RWKV-7S config (vocab=65536, head_size=64) and 4k/16k/32k/64k context"
        )

    if expert_model_parallel_size is None:
        expert_model_parallel_size = 8 if hf_config.num_experts >= 64 and hf_config.num_experts % 8 == 0 else 1
    large_bank = hf_config.num_experts >= 64 or hf_config.num_hidden_layers > 32
    fsdp = (
        use_megatron_fsdp
        if use_megatron_fsdp is not None
        else (peft is None and large_bank and expert_model_parallel_size == 1)
    )
    if fsdp and peft is not None:
        raise ValueError("PRO 6000 x8 FSDP is configured for full-parameter training")

    bias_rate = (1e-3 if peft is None else 0.0) if router_bias_update_rate is None else router_bias_update_rate
    cfg = rwkv7s_pretrain_config(
        hf_config,
        pretrained_checkpoint=pretrained_checkpoint,
        peft=peft,
        use_megatron_fsdp=fsdp,
        router_bias_update_rate=bias_rate,
        use_te_projections=use_te_projections,
        low_precision_mode=low_precision_mode,
        low_precision_edge_layers=low_precision_edge_layers,
        expert_model_parallel_size=expert_model_parallel_size,
    )
    cfg.train.micro_batch_size = 1
    cfg.train.global_batch_size = 8
    cfg.model.head_chunk_size = 1024
    if hf_config.context_length >= 32768:
        cfg.model.infctx_chunk_size = 2048 if hf_config.context_length == 32768 else 1024
        cfg.model.checkpoint_infctx = True
        cfg.model.checkpoint_layers = peft is None and large_bank
    else:
        cfg.model.infctx_chunk_size = 0
        cfg.model.checkpoint_infctx = False
        cfg.model.checkpoint_layers = peft is None or large_bank
    cfg.model.checkpoint_tmix = False
    cfg.optimizer.use_distributed_optimizer = cfg.ddp.use_distributed_optimizer = (
        peft is None or expert_model_parallel_size > 1
    )
    return cfg
