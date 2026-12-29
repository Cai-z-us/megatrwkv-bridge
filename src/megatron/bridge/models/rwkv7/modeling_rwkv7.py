# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Megatron training interface around the canonical HF RWKV-7 computation."""

from functools import partial
from typing import Any

import torch
import torch.nn.functional as F
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import ensure_params_ready, make_sharded_tensor_for_checkpoint
from torch.utils.checkpoint import checkpoint

from megatron.bridge.models.rwkv7.rwkv7_config import RWKV7ModelConfig


class _RWKV7ReplicaBase(MegatronModule):
    """Shared Megatron replica lifecycle for HF-backed RWKV-7/7S models."""

    hf: Any

    def _configure_replica(
        self,
        model_config: RWKV7ModelConfig,
        pg_collection: Any,
        *,
        share_embeddings_and_output_weights: bool,
        checkpointing_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.head_chunk_size = model_config.head_chunk_size
        self.infctx_chunk_size = model_config.infctx_chunk_size
        self.detach_infctx_state = model_config.detach_infctx_state
        self.checkpoint_infctx = model_config.checkpoint_infctx
        strategy = getattr(model_config, "checkpoint_strategy", None)
        options = {"use_reentrant": False, **(checkpointing_kwargs or {})}
        if strategy in (None, "all") and model_config.checkpoint_layers:
            self.hf.activation_checkpointing_enable(activation_checkpointing_kwargs=options)
        elif strategy == "selective":
            for layer in self.hf.model.layers:
                layer.mlp.forward = partial(checkpoint, layer.mlp.forward, **options)
        if model_config.checkpoint_tmix:
            tmix_options = options if strategy is not None else {"use_reentrant": False}
            for layer in self.hf.model.layers:
                layer.linear_attn.forward = partial(checkpoint, layer.linear_attn.forward, **tmix_options)
        self.pg_collection = pg_collection
        self.pre_process = self.post_process = True
        self.share_embeddings_and_output_weights = share_embeddings_and_output_weights
        self.vp_stage = None

    def set_input_tensor(self, input_tensor: Any) -> None:
        """Accept the pipeline scheduler's empty input on a complete replica."""
        self.input_tensor = input_tensor

    def merge_lora(self) -> None:
        """Merge LoRA/NoRA into base projections before full-model HF export.

        This changes the model in place; save adapter checkpoints before merging.
        """
        from peft.tuners.lora.layer import Linear

        from megatron.bridge.peft.rwkv7 import _RWKV7LoRALinear

        for module in list(self.hf.modules()):
            for name, child in list(module.named_children()):
                if isinstance(child, Linear):
                    base = child.get_base_layer()
                    merge_delta = getattr(base, "merge_delta_and_refresh", None)
                    if merge_delta is None or not isinstance(child, _RWKV7LoRALinear):
                        child.merge()
                    elif not child.merged:
                        merge_delta(child.delta_weight(), torch.Tensor.add_)
                    setattr(module, name, base)

    def _head_spec(self) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, bool] | None:
        from transformers.integrations.flash_rwkv2 import flash_rwkv2_linear_spec

        head = self.hf.lm_head
        if getattr(head, "_merge_on_forward", False):
            return None  # The adapter waits for its own buckets on a cache miss.
        ensure_params_ready(head.parameters())
        return flash_rwkv2_linear_spec(head)

    def _head_loss(self, hidden: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        from transformers.integrations.flash_rwkv2 import load_flash_rwkv2

        spec = self._head_spec()
        if spec is None:
            logits = self.hf.lm_head(hidden.to(self.hf.model.norm.weight.dtype)).float()
            return F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100, reduction="none")
        weight, a, b, scale, nora = spec
        flash = load_flash_rwkv2()
        return flash.pretrain_head_ce_bf16(
            hidden.contiguous(),
            weight,
            labels.contiguous(),
            chunk_rows=self.head_chunk_size or labels.numel(),
            lora_a=a,
            lora_b=b,
            lora_scale=scale,
            use_nora=nora,
        )

    def sharded_state_dict(self, prefix: str = "", sharded_offsets: tuple = (), metadata: dict | None = None) -> dict:
        """Save every base, adapter, and buffer tensor as a DP-replicated tensor."""
        return {
            prefix + name: make_sharded_tensor_for_checkpoint(param, prefix + name, prepend_offsets=sharded_offsets)
            for name, param in self.state_dict(keep_vars=True).items()
            if not name.endswith("_extra_state")
        }


class RWKV7Model(_RWKV7ReplicaBase):
    """A complete RWKV-7 replica using transformers-rwkv and FlashRWKV2.

    Labels follow Megatron's convention: the dataset has already shifted them.
    Each forward starts with a fresh recurrent state. Continuous inputs can be
    supplied through ``inputs_embeds`` by a task-specific forward step.
    """

    def __init__(self, model_config: RWKV7ModelConfig, pg_collection: Any) -> None:
        super().__init__(config=model_config.transformer)
        from transformers import RwkvConfig, RwkvForCausalLM

        hf_config = RwkvConfig(**model_config.resolved_hf_config())
        if getattr(hf_config, "architecture_version", None) != "rwkv7":
            raise ValueError("RWKV7 requires transformers-rwkv with its RWKV-7 implementation.")

        if model_config.perform_initialization:
            self.hf = RwkvForCausalLM(hf_config).to(dtype=torch.bfloat16)
        else:
            with torch.device("meta"):
                self.hf = RwkvForCausalLM(hf_config).to(dtype=torch.bfloat16)
            device = (
                torch.device("cpu")
                if model_config.use_cpu_initialization
                else torch.device("cuda", torch.cuda.current_device())
            )
            self.hf.to_empty(device=device)
            if hf_config.tie_word_embeddings:
                self.hf.tie_weights()

        self._configure_replica(
            model_config, pg_collection, share_embeddings_and_output_weights=bool(hf_config.tie_word_embeddings)
        )

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        packed_seq_params: Any = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return batch-major logits or unreduced, already-aligned token losses."""
        if packed_seq_params is not None or padding_mask is not None:
            raise ValueError("RWKV7 requires equal-length, unpacked sequences.")
        # GPT's triangular mask describes causality, which RWKV enforces itself.
        # HF accepts only a 2-D validity mask and rejects padding.
        if attention_mask is not None and attention_mask.ndim != 2:
            raise ValueError("Set dataset.create_attention_mask=False for RWKV7.")
        if self.infctx_chunk_size and labels is not None:
            if input_ids is None or inputs_embeds is not None or attention_mask is not None:
                raise ValueError("State-passing training accepts unpacked token IDs with no padding mask.")
            losses: list[torch.Tensor] = []
            states: tuple[torch.Tensor, ...] = ()
            for start in range(0, input_ids.shape[1], self.infctx_chunk_size):
                args = (
                    input_ids[:, start : start + self.infctx_chunk_size],
                    labels[:, start : start + self.infctx_chunk_size],
                    *states,
                )
                if self.checkpoint_infctx and torch.is_grad_enabled():
                    loss, *next_states = checkpoint(self._forward_chunk, *args, use_reentrant=False)
                else:
                    loss, *next_states = self._forward_chunk(*args)
                losses.append(loss)
                states = tuple(state.detach() if self.detach_infctx_state else state for state in next_states)
            return torch.cat(losses, dim=1)
        if labels is not None:
            hidden = self.hf.model(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).last_hidden_state
            return self._head_loss(hidden, labels)
        return self.hf(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits.float()

    def _forward_chunk(self, tokens: torch.Tensor, labels: torch.Tensor, *states: torch.Tensor) -> tuple:
        from transformers.models.rwkv.modeling_rwkv import RwkvCache

        cache = RwkvCache(self.hf.config)
        for index in range(len(states) // 3):
            cache.update_layer(index, *states[index * 3 : index * 3 + 3], training=True)
        hidden = self.hf.model(input_ids=tokens, cache=cache, use_cache=True).last_hidden_state
        next_states = tuple(
            state for index in range(len(self.hf.model.layers)) for state in cache.layer_states(index, hidden)
        )
        return self._head_loss(hidden, labels), *next_states
