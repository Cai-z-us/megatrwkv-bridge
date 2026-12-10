# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reuse Megatron's distributed construction lifecycle for RWKV-7S replicas."""

import torch
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.training.models.gpt import GPTModelBuilder

from megatron.bridge.models.rwkv7s.modeling_rwkv7s import RWKV7SModel


class RWKV7SModelBuilder(GPTModelBuilder):
    """Build complete RWKV-7S replicas, with standard hooks and DP/FSDP wrapping."""

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> RWKV7SModel:
        """Construct one replica after validating supported execution settings."""
        cfg = self._model_config
        for field in (
            "tensor_model_parallel_size",
            "pipeline_model_parallel_size",
            "context_parallel_size",
        ):
            if getattr(cfg, field) != 1:
                raise ValueError(f"RWKV7S requires {field}=1.")
        # Megatron uses TP when ETP is omitted.
        if cfg.expert_tensor_parallel_size not in (None, 1):
            raise ValueError("RWKV7S requires expert_tensor_parallel_size=1.")
        ep_size = cfg.expert_model_parallel_size
        if ep_size < 1:
            raise ValueError("RWKV7S requires expert_model_parallel_size >= 1.")
        if ep_size > 1 and cfg.num_moe_experts % ep_size:
            raise ValueError("RWKV7S num_moe_experts must be divisible by expert_model_parallel_size.")
        if cfg.sequence_parallel or cfg.virtual_pipeline_model_parallel_size is not None:
            raise ValueError("RWKV7S does not support sequence or virtual pipeline parallelism.")
        if cfg.cuda_graph_impl != "none" or cfg.gradient_accumulation_fusion:
            raise ValueError("RWKV7S requires cuda_graph_impl='none' and gradient_accumulation_fusion=False.")
        if not cfg.bf16 or cfg.fp16:
            raise ValueError("FlashRWKV2 training requires BF16.")
        if pre_process is False or post_process is False or vp_stage is not None:
            raise ValueError("RWKV7S builds a complete model replica.")
        device = (
            torch.device("cpu") if cfg.use_cpu_initialization else torch.device("cuda", torch.cuda.current_device())
        )
        with device:
            return RWKV7SModel(cfg, pg_collection)
