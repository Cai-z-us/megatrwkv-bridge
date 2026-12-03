# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Megatron training interface around the canonical HF RWKV-7S computation."""

from __future__ import annotations

from contextlib import nullcontext
from functools import cache
from itertools import accumulate
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from megatron.core.transformer.module import (
    convert_module_to_dtype_except_fp32_marked,
    mark_keep_in_fp32,
)
from torch.utils.checkpoint import checkpoint

from megatron.bridge.models.rwkv7.modeling_rwkv7 import _RWKV7ReplicaBase
from megatron.bridge.models.rwkv7s.rwkv7s_config import RWKV7SLowPrecisionMode, RWKV7SModelConfig


if TYPE_CHECKING:
    from transformer_engine.common.recipe import Recipe
    from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sExperts

try:
    from transformer_engine.pytorch import Linear as _TELinearBase
except ImportError:
    _TELinearBase = torch.nn.Module


def _mark_rwkv7s_fp32_tensors(hf_model: Any) -> None:
    """Keep RWKV-7S strict FP32 tensors immune to BF16 casting and Float16Module."""
    tensors = [hf_model.model.loop_gate]
    for layer in hf_model.model.layers:
        tensors.extend((layer.mlp.gate.weight, layer.mlp.gate.e_score_correction_bias))
    for tensor in tensors:
        if tensor.dtype != torch.float32:
            tensor.data = tensor.data.float()
        mark_keep_in_fp32(tensor)


@cache
def _te_recipe(precision: RWKV7SLowPrecisionMode, device: torch.device) -> tuple[Recipe | None, int]:
    """Choose a TE recipe and its token-axis alignment on the compute device."""
    from transformer_engine.common.recipe import (
        Float8BlockScaling,
        Float8CurrentScaling,
        MXFP8BlockScaling,
        NVFP4BlockScaling,
    )

    if precision == "bf16":
        return None, 1
    major, _ = torch.cuda.get_device_capability(device)
    if precision == "nvfp4_mixed":
        sm12 = major >= 12
        # TE 2.16 grouped NVFP4 on SM12x accepts multiples of 64 without RHT or SR.
        return NVFP4BlockScaling(disable_rht=sm12, disable_stochastic_rounding=sm12), 64 if sm12 else 128
    if major >= 12 or major == 9:
        return Float8BlockScaling(), 16
    if major >= 10:
        return MXFP8BlockScaling(), 32
    return Float8CurrentScaling(), 16


def _load_te_extra_state(
    module: torch.nn.Module, state_dict: dict[str, torch.Tensor], prefix: str, *args: Any
) -> None:
    # HF checkpoints contain the BF16 weights; these recipes do not need saved amax history.
    state_dict.setdefault(f"{prefix}_extra_state", torch.empty(0, dtype=torch.uint8))


class _TERwkv7sLinear(_TELinearBase):
    """TE Linear scoped to its own autocast recipe with automatic row-alignment padding."""

    def __init__(self, *args: Any, precision: RWKV7SLowPrecisionMode, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.precision = precision

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        import transformer_engine.pytorch as te

        recipe, alignment = _te_recipe(self.precision, inp.device)
        num_rows = inp.numel() // inp.size(-1)
        padding = -num_rows % alignment
        projection_input = F.pad(inp.reshape(num_rows, inp.size(-1)), (0, 0, 0, padding)) if padding else inp
        with te.autocast(enabled=recipe is not None, recipe=recipe):
            out = super().forward(projection_input)
        return out[:num_rows].reshape(*inp.shape[:-1], self.out_features) if padding else out


class _TERwkv7sExperts(torch.nn.Module):
    """Dispatch RWKV-7S routed tokens to bias-free, non-gated TE grouped GEMMs."""

    def __init__(
        self,
        experts: Rwkv7sExperts,
        *,
        up_precision: RWKV7SLowPrecisionMode,
        down_precision: RWKV7SLowPrecisionMode,
        copy_weights: bool,
    ) -> None:
        super().__init__()
        import transformer_engine.pytorch as te

        self.num_experts = experts.num_experts
        self.up_precision = up_precision
        self.down_precision = down_precision
        options = dict(bias=False, params_dtype=torch.bfloat16, device=experts.up_proj.device)
        self.up_proj = te.GroupedLinear(self.num_experts, experts.hidden_dim, experts.intermediate_dim, **options)
        self.down_proj = te.GroupedLinear(self.num_experts, experts.intermediate_dim, experts.hidden_dim, **options)
        for name in ("up_proj", "down_proj"):
            projection = getattr(self, name)
            projection.register_load_state_dict_pre_hook(_load_te_extra_state)
            source = getattr(experts, name)
            if copy_weights and source.device.type != "meta":
                with torch.no_grad():
                    for i, weight in enumerate(source.unbind(0)):
                        getattr(projection, f"weight{i}").copy_(weight)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing, unexpected, errors):
        # TE already unbinds a packed ``weight`` into its individual GEMM parameters.
        for name in ("up_proj", "down_proj"):
            if (key := f"{prefix}{name}") in state_dict:
                state_dict[f"{key}.weight"] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing, unexpected, errors)

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        """Run grouped ReLU-squared experts and combine their real routed rows."""
        import transformer_engine.pytorch as te

        # Stable sort preserves HF's top-k-position-major order within each expert.
        expert_ids, order = top_k_index.T.reshape(-1).sort(stable=True)
        offsets = torch.searchsorted(
            expert_ids, torch.arange(self.num_experts + 1, device=expert_ids.device, dtype=expert_ids.dtype)
        )
        boundaries = offsets.tolist()
        num_routes = boundaries[-1]
        if num_routes == 0:
            return torch.zeros_like(hidden_states)

        up_recipe, up_align = _te_recipe(self.up_precision, hidden_states.device)
        down_recipe, down_align = _te_recipe(self.down_precision, hidden_states.device)
        alignment = max(up_align, down_align)
        splits = [
            ((end - start + alignment - 1) // alignment) * alignment for start, end in zip(boundaries, boundaries[1:])
        ]
        order = order[:num_routes]
        num_tokens = hidden_states.size(0)
        token_idx, top_k_pos = order % num_tokens, order // num_tokens
        routed = hidden_states.index_select(0, token_idx)

        padded_rows = sum(splits)
        if padded_rows != num_routes:
            padding_before = offsets.new_tensor(list(accumulate(splits, initial=0))) - offsets
            real_rows = torch.arange(num_routes, device=order.device) + padding_before[expert_ids[:num_routes].long()]
            routed = routed.new_zeros(padded_rows, routed.size(-1)).index_copy_(0, real_rows, routed)

        with te.autocast(enabled=up_recipe is not None, recipe=up_recipe):
            up = self.up_proj(routed, splits)
        activated = up.relu().square()
        with te.autocast(enabled=down_recipe is not None, recipe=down_recipe):
            down = self.down_proj(activated, splits)

        if padded_rows != num_routes:
            down = down.index_select(0, real_rows)
        weighted = down * top_k_weights[token_idx, top_k_pos, None]
        output = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
        return output.index_add_(0, token_idx, weighted.to(output.dtype)).to(hidden_states.dtype)


def _replace_with_te_projections(hf_model: Any, model_config: RWKV7SModelConfig) -> None:
    """Replace projections while keeping FlashRWKV2's T0 and readout outside TE autocast."""
    precision = model_config.low_precision_mode
    fp8_or_bf16: RWKV7SLowPrecisionMode = "bf16" if precision == "bf16" else "fp8"
    copy_weights = model_config.perform_initialization

    def _swap(parent: torch.nn.Module, attr: str) -> None:
        linear = getattr(parent, attr)
        if not isinstance(linear, torch.nn.Linear) or linear.bias is not None:
            raise ValueError(f"Expected bias-free nn.Linear for TE projection '{attr}', got {type(linear).__name__}.")
        te_linear = _TERwkv7sLinear(
            linear.in_features,
            linear.out_features,
            bias=False,
            params_dtype=linear.weight.dtype,
            device=linear.weight.device,
            precision=fp8_or_bf16,
        )
        te_linear.register_load_state_dict_pre_hook(_load_te_extra_state)
        if copy_weights and linear.weight.device.type != "meta":
            with torch.no_grad():
                te_linear.weight.copy_(linear.weight)
        setattr(parent, attr, te_linear)

    layers = hf_model.model.layers
    edge = model_config.low_precision_edge_layers
    for i, layer in enumerate(layers):
        for name in ("r_proj", "k_proj", "v_proj", "o_proj"):
            _swap(layer.linear_attn, name)
        for name in ("up_proj", "down_proj"):
            _swap(layer.mlp.shared_experts, name)
        layer.mlp.experts = _TERwkv7sExperts(
            layer.mlp.experts,
            up_precision=precision if edge <= i < len(layers) - edge else fp8_or_bf16,
            down_precision=fp8_or_bf16,
            copy_weights=copy_weights,
        )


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
        model_config.validate_low_precision()

        init_ctx = nullcontext() if model_config.perform_initialization else torch.device("meta")
        with init_ctx:
            self.hf = Rwkv7sForCausalLM(hf_config)
            _mark_rwkv7s_fp32_tensors(self.hf)
            convert_module_to_dtype_except_fp32_marked(self.hf, torch.bfloat16)
            if model_config.use_te_projections:
                _replace_with_te_projections(self.hf, model_config)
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
        if cfg.train_autodeco:
            for name, param in self.hf.named_parameters():
                if not name.startswith("autodeco."):
                    param.requires_grad_(False)
            return
        for param in self.hf.autodeco.parameters():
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

        if labels is not None and self.hf.config.train_autodeco:
            if self.infctx_chunk_size:
                raise ValueError("Standalone AutoDeco training does not support infctx chunking.")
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
            return self._head_loss(outputs.last_hidden_state, labels)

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
