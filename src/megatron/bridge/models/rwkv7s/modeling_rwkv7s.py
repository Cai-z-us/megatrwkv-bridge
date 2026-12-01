# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Megatron training interface around the canonical HF RWKV-7S computation."""

from contextlib import nullcontext
from typing import Any

import torch
from megatron.core.transformer.module import (
    convert_module_to_dtype_except_fp32_marked,
    mark_keep_in_fp32,
)
from torch.utils.checkpoint import checkpoint

from megatron.bridge.models.rwkv7.modeling_rwkv7 import _RWKV7ReplicaBase
from megatron.bridge.models.rwkv7s.rwkv7s_config import RWKV7SModelConfig


def _mark_rwkv7s_fp32_tensors(hf_model: Any) -> None:
    """Keep RWKV-7S strict FP32 tensors immune to BF16 casting and Float16Module."""
    tensors = [hf_model.model.loop_gate]
    for layer in hf_model.model.layers:
        tensors.extend((layer.mlp.gate.weight, layer.mlp.gate.e_score_correction_bias))
    for tensor in tensors:
        if tensor.dtype != torch.float32:
            tensor.data = tensor.data.float()
        mark_keep_in_fp32(tensor)


def _replace_with_te_projections(hf_model: Any, *, copy_weights: bool) -> None:
    """Swap TimeMix r/k/v/o and shared_experts linears to TE Linear for FP8/MXFP8/NVFP4 QAT.

    Replacing ``r_proj/k_proj/v_proj/o_proj`` triggers ``Rwkv7sAttention``'s
    unfused-projection training path, which runs FlashRWKV2's fused
    ``pretrain_tmix_wkv_prepare_from_kv_bf16`` (T0) and decoupled readout
    ``pretrain_tmix_readout_bf16(..., output_weight=None)``.
    """
    import transformer_engine.pytorch as te

    def _swap(parent: torch.nn.Module, attr: str) -> None:
        linear = getattr(parent, attr)
        if not isinstance(linear, torch.nn.Linear) or linear.bias is not None:
            raise ValueError(f"Expected bias-free nn.Linear for TE projection '{attr}', got {type(linear).__name__}.")
        te_linear = te.Linear(
            linear.in_features,
            linear.out_features,
            bias=False,
            params_dtype=linear.weight.dtype,
            device=linear.weight.device,
        )
        if copy_weights and linear.weight.device.type != "meta":
            with torch.no_grad():
                te_linear.weight.copy_(linear.weight)
        setattr(parent, attr, te_linear)

    for layer in hf_model.model.layers:
        for name in ("r_proj", "k_proj", "v_proj", "o_proj"):
            _swap(layer.linear_attn, name)
        for name in ("up_proj", "down_proj"):
            _swap(layer.mlp.shared_experts, name)


def _mask_labels(labels: torch.Tensor, loss_mask: torch.Tensor | None) -> torch.Tensor:
    """Apply Megatron's loss_mask to already-shifted labels for HF scalar losses."""
    return labels if loss_mask is None else labels.masked_fill(~(loss_mask > 0), -100)


class RWKV7SModel(_RWKV7ReplicaBase):
    """A complete RWKV-7S replica using transformers-rwkv and FlashRWKV2.

    Labels follow Megatron's convention: the dataset has already shifted them.
    Each forward starts with a fresh recurrent state. Strict FP32 tensors
    (``model.loop_gate``, ``mlp.gate.weight``, and ``mlp.gate.e_score_correction_bias``)
    stay in FP32 even when wrapped by ``Float16Module``.
    """

    def __init__(self, model_config: RWKV7SModelConfig, pg_collection: Any) -> None:
        super().__init__(config=model_config.transformer)
        from transformers import Rwkv7sConfig, Rwkv7sForCausalLM

        hf_config = Rwkv7sConfig(**model_config.resolved_hf_config())
        if getattr(hf_config, "architecture_version", None) != "rwkv7s":
            raise ValueError("RWKV7S requires transformers-rwkv with its RWKV-7S implementation.")
        if model_config.router_bias_update_rate < 0:
            raise ValueError("router_bias_update_rate must be nonnegative.")

        init_ctx = nullcontext() if model_config.perform_initialization else torch.device("meta")
        with init_ctx:
            self.hf = Rwkv7sForCausalLM(hf_config)
            _mark_rwkv7s_fp32_tensors(self.hf)
            convert_module_to_dtype_except_fp32_marked(self.hf, torch.bfloat16)
            if model_config.use_te_projections:
                _replace_with_te_projections(self.hf, copy_weights=model_config.perform_initialization)
        if not model_config.perform_initialization:
            device = (
                torch.device("cpu")
                if model_config.use_cpu_initialization
                else torch.device("cuda", torch.cuda.current_device())
            )
            self.hf.to_empty(device=device)
            if hf_config.tie_word_embeddings:
                self.hf.tie_weights()
            _mark_rwkv7s_fp32_tensors(self.hf)

        self.router_bias_update_rate = model_config.router_bias_update_rate
        self._router_expert_counts: list[torch.Tensor | None] = [None] * len(self.hf.model.layers)

        self._configure_replica(
            model_config, pg_collection, share_embeddings_and_output_weights=bool(hf_config.tie_word_embeddings)
        )
        if model_config.freeze_inactive_modules:
            self._freeze_inactive_modules()
        if self.router_bias_update_rate > 0:
            self._register_router_load_hooks()

    def _freeze_inactive_modules(self) -> None:
        """Freeze parameters that receive no gradient under the configured loss mode."""
        cfg = self.hf.config
        if cfg.train_autodeco or cfg.train_mtp:
            active_prefix = "autodeco." if cfg.train_autodeco else "mtp."
            for name, param in self.hf.named_parameters():
                if not name.startswith(active_prefix):
                    param.requires_grad_(False)
            return
        for param in self.hf.autodeco.parameters():
            param.requires_grad_(False)
        if cfg.mtp_loss_scaling_factor == 0.0:
            for param in self.hf.mtp.parameters():
                param.requires_grad_(False)
        if (cfg.loop_layer_index_start, cfg.loop_layer_index_end) == (0, 0):
            self.hf.model.loop_gate.requires_grad_(False)

    def _register_router_load_hooks(self) -> None:
        """Track per-expert token counts once per microbatch (eager and checkpointed)."""
        num_experts = self.hf.config.num_experts

        for layer_idx, layer in enumerate(self.hf.model.layers):

            def _record_load(
                _module: torch.nn.Module,
                _inputs: tuple[Any, ...],
                outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                idx: int = layer_idx,
            ) -> None:
                # In eager mode grad is enabled on forward; with non-reentrant checkpointing,
                # grad is disabled on the first forward and enabled once during recomputation.
                if not self.training or not torch.is_grad_enabled():
                    return
                counts = torch.bincount(outputs[2].reshape(-1), minlength=num_experts).to(torch.float32)
                prev = self._router_expert_counts[idx]
                self._router_expert_counts[idx] = counts if prev is None else prev + counts

            layer.mlp.gate.register_forward_hook(_record_load)

    @torch.no_grad()
    def update_router_bias(self, dp_group: Any = None, *, apply_update: bool = True) -> None:
        """Apply aux-loss-free sign update to FP32 ``e_score_correction_bias`` buffers."""
        if self.router_bias_update_rate <= 0:
            return
        if not apply_update or all(counts is None for counts in self._router_expert_counts):
            self._router_expert_counts = [None] * len(self._router_expert_counts)
            return
        stacked = torch.stack(
            [
                counts
                if counts is not None
                else torch.zeros(
                    self.hf.config.num_experts,
                    device=self.hf.model.layers[idx].mlp.gate.e_score_correction_bias.device,
                    dtype=torch.float32,
                )
                for idx, counts in enumerate(self._router_expert_counts)
            ],
            dim=0,
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if dp_group is None and self.pg_collection is not None:
                dp_group = getattr(self.pg_collection, "dp", None)
            if dp_group is not None and torch.distributed.get_world_size(dp_group) > 1:
                torch.distributed.all_reduce(stacked, op=torch.distributed.ReduceOp.SUM, group=dp_group)
        for idx, layer in enumerate(self.hf.model.layers):
            counts = stacked[idx]
            violation = counts.mean() - counts
            layer.mlp.gate.e_score_correction_bias.add_(self.router_bias_update_rate * violation.sign())
            self._router_expert_counts[idx] = None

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
        rosa_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return batch-major logits or unreduced, already-aligned token losses."""
        if padding_mask is not None:
            raise ValueError("RWKV7S does not support padded sequence masks.")
        cu_seq_lens_q = None
        if packed_seq_params is not None:
            cu_seq_lens_q = getattr(packed_seq_params, "cu_seqlens_q", None)
            if cu_seq_lens_q is None:
                raise ValueError("RWKV7S packed training requires packed_seq_params.cu_seqlens_q.")
            cu_seqlens_padded = getattr(packed_seq_params, "cu_seqlens_q_padded", None)
            if cu_seqlens_padded is not None and cu_seqlens_padded is not cu_seq_lens_q:
                raise ValueError("RWKV7S packed training does not support padded cu_seqlens.")
            if self.infctx_chunk_size:
                raise ValueError("RWKV7S cannot combine packed sequences with state-passing infctx chunks.")
        if attention_mask is not None and attention_mask.ndim != 2:
            raise ValueError("Set dataset.create_attention_mask=False for RWKV7S.")

        if labels is not None and (self.hf.config.train_autodeco or self.hf.config.train_mtp):
            if self.infctx_chunk_size:
                raise ValueError("AutoDeco/MTP standalone training does not support infctx chunking.")
            effective_labels = _mask_labels(labels, loss_mask)
            outputs = self.hf(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                attention_mask=attention_mask,
                labels=effective_labels,
                shift_labels=effective_labels,
                use_cache=False,
                rosa_ids=rosa_ids,
                cu_seq_lens_q=cu_seq_lens_q,
            )
            return self._broadcast_scalar_loss(outputs.loss, labels, loss_mask)

        if self.infctx_chunk_size and labels is not None:
            if input_ids is None or inputs_embeds is not None or attention_mask is not None:
                raise ValueError("State-passing training accepts unpacked token IDs with no padding mask.")
            if self.hf.config.mtp_loss_scaling_factor > 0.0:
                raise ValueError("Auxiliary LightMTP loss is not supported with infctx chunking.")
            if rosa_ids is None:
                from transformers.models.rwkv7s.modeling_rwkv7s import compute_rwkv7s_rosa_ids

                rosa_ids = compute_rwkv7s_rosa_ids(input_ids)
            else:
                rosa_ids = rosa_ids.to(device=input_ids.device)
            losses: list[torch.Tensor] = []
            states: tuple[torch.Tensor, ...] = ()
            for start in range(0, input_ids.shape[1], self.infctx_chunk_size):
                end = start + self.infctx_chunk_size
                args = (
                    input_ids[:, start:end],
                    labels[:, start:end],
                    rosa_ids[:, start:end],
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
            outputs = self.hf.model(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                attention_mask=attention_mask,
                use_cache=False,
                rosa_ids=rosa_ids,
                cu_seq_lens_q=cu_seq_lens_q,
            )
            token_losses = self._head_loss(outputs.last_hidden_state, labels)
            if self.hf.config.mtp_loss_scaling_factor > 0.0:
                from transformers.integrations.flash_rwkv2 import flash_rwkv2_linear_spec

                head_spec = flash_rwkv2_linear_spec(self.hf.lm_head)
                effective_labels = _mask_labels(labels, loss_mask)
                token_embeds = inputs_embeds if inputs_embeds is not None else self.hf.model.embed_tokens(input_ids)
                mtp_loss = self.hf._mtp_loss(
                    outputs.last_hidden_state,
                    token_embeds,
                    effective_labels,
                    head_spec,
                    head_spec is None,
                    detach_head=False,
                    shift_labels=effective_labels,
                    cu_seq_lens_q=cu_seq_lens_q,
                )
                token_losses = token_losses + self._broadcast_scalar_loss(
                    self.hf.config.mtp_loss_scaling_factor * mtp_loss, labels, loss_mask
                )
            return token_losses

        return self.hf(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            use_cache=False,
            rosa_ids=rosa_ids,
            cu_seq_lens_q=cu_seq_lens_q,
        ).logits.float()

    @staticmethod
    def _broadcast_scalar_loss(
        scalar_loss: torch.Tensor, labels: torch.Tensor, loss_mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Distribute a scalar loss onto active token slots for Megatron's masked reduction."""
        active = (loss_mask > 0) if loss_mask is not None else (labels != -100)
        return torch.where(active, scalar_loss.float(), torch.zeros((), device=labels.device, dtype=torch.float32))

    def _forward_chunk(
        self, tokens: torch.Tensor, labels: torch.Tensor, rosa_ids: torch.Tensor, *states: torch.Tensor
    ) -> tuple:
        from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sCache

        cache = Rwkv7sCache(self.hf.config)
        for index in range(len(states) // 3):
            cache.update_layer(index, *states[index * 3 : index * 3 + 3], training=True)
        hidden = self.hf.model(input_ids=tokens, cache=cache, use_cache=True, rosa_ids=rosa_ids).last_hidden_state
        next_states = tuple(
            state for index in range(len(self.hf.model.layers)) for state in cache.layer_states(index, hidden)
        )
        return self._head_loss(hidden, labels), *next_states
