# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HF config and lossless replicated weight mapping for RWKV-7S."""

from collections.abc import Iterable
from copy import copy
from dataclasses import replace

import torch
from megatron.core.utils import ensure_params_ready
from torch.distributed.tensor import DTensor
from transformers import PretrainedConfig

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import (
    HFPreTrained,
    HFSourcedWeightTuple,
    HFWeightTuple,
    MegatronModel,
    MegatronModelBridge,
    WeightConversionTask,
)
from megatron.bridge.models.conversion.param_mapping import LocalHFParamSpec, ReplicatedMapping
from megatron.bridge.models.conversion.utils import unwrap_model
from megatron.bridge.models.rwkv7.rwkv7_bridge import RWKV7Bridge
from megatron.bridge.models.rwkv7s.modeling_rwkv7s import RWKV7SModel, _gather_master_rows, _local_master_rows
from megatron.bridge.models.rwkv7s.rwkv7s_config import RWKV7SModelConfig
from megatron.bridge.models.transformer_config import TransformerConfig
from megatron.bridge.peft.rwkv7 import _lora_delta_weight, _merge_expert_weights, _RWKV7SGroupedLoRA
from megatron.bridge.utils.common_utils import extract_expert_number_from_param


_RWKV7S_MLP_PARAMS = (
    "x_k",
    "gate.weight",
    "gate.e_score_correction_bias",
    "experts.up_proj",
    "experts.down_proj",
    "shared_experts.up_proj.weight",
    "shared_experts.down_proj.weight",
    "s_emb.weight",
    "s1",
    "s2",
    "s0",
    "rosa_emb.weight",
    "rosa_proj.weight",
)


class _RWKV7SMapping(ReplicatedMapping):
    """Convert a DP-partitioned frozen master one projection at a time."""

    export_adapter: _RWKV7SGroupedLoRA | None = None

    def hf_to_megatron(self, hf_weights: torch.Tensor, megatron_module: torch.nn.Module) -> torch.Tensor:
        """Select the local master rows before transferring the tensor."""
        group = getattr(megatron_module, "master_group", None)
        return super().hf_to_megatron(_local_master_rows(hf_weights, group), megatron_module)

    def megatron_to_hf(
        self, megatron_weights: torch.Tensor | None, megatron_module: torch.nn.Module | None
    ) -> dict[str, torch.Tensor]:
        """Reassemble the full BF16 weight before adapter merging and EP export."""
        if megatron_weights is not None:
            adapter = self.export_adapter
            params = (megatron_weights,) if adapter is None else (megatron_weights, adapter.lora_A, adapter.lora_B)
            ensure_params_ready(params)
            megatron_weights = _gather_master_rows(megatron_weights, getattr(megatron_module, "master_group", None))
        return super().megatron_to_hf(megatron_weights, megatron_module)


class _ReplicatedExpertMapping(_RWKV7SMapping):
    """Map local expert weights to the packed HF bank, with replication over ETP."""

    @property
    def is_expert(self) -> bool:
        """Use the expert process groups for both expert layouts."""
        return True

    @property
    def is_grouped_export(self) -> bool:
        """Assemble the TE matrices across the per-expert conversion tasks."""
        return ".weight" in self.megatron_param

    def hf_to_megatron(self, hf_weights: torch.Tensor, megatron_module: torch.nn.Module) -> torch.Tensor:
        """Load this rank's expert slice or one TE matrix within that slice."""
        weights = hf_weights.chunk(self.ep_size, dim=0)[self.ep_rank]
        if self.is_grouped_export:
            weights = weights[extract_expert_number_from_param(self.megatron_param)]
        return super().hf_to_megatron(weights, megatron_module)

    def gather_from_ep_ranks(
        self, megatron_weights: torch.Tensor, megatron_module: torch.nn.Module | None, hf_param_name: str
    ) -> dict[str, torch.Tensor]:
        """Merge the local expert slice before the existing EP gather."""
        adapter = self.export_adapter
        if adapter is not None:
            a, b = adapter.lora_A, adapter.lora_B
            if isinstance(a, DTensor):
                from megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor import (
                    uneven_dtensor_to_full_tensor,
                )

                a, b = uneven_dtensor_to_full_tensor(a), uneven_dtensor_to_full_tensor(b)

            if self.is_grouped_export:
                index = extract_expert_number_from_param(self.megatron_param)
                delta = _lora_delta_weight(a[index], b[index], use_nora=adapter.use_nora, scaling=adapter.scaling)
                megatron_weights = (megatron_weights.float() + delta).to(megatron_weights.dtype)
            else:
                megatron_weights = _merge_expert_weights(
                    megatron_weights, a, b, use_nora=adapter.use_nora, scaling=adapter.scaling
                )
        if self.is_grouped_export or self.ep_size == 1:
            return super().gather_from_ep_ranks(megatron_weights, megatron_module, hf_param_name)
        shards = [torch.empty_like(megatron_weights) for _ in range(self.ep_size)]
        torch.distributed.all_gather(shards, megatron_weights, group=self.ep_group)
        return {hf_param_name: torch.cat(shards, dim=0)}

    def local_hf_param_specs(self, global_param_name: str | None = None) -> tuple[LocalHFParamSpec, ...]:
        """Require gathered export when the local BF16 tensor represents a slice."""
        return () if self.ep_size > 1 else super().local_hf_param_specs(global_param_name)


@MegatronModelBridge.register_bridge(source="Rwkv7sForCausalLM", target=RWKV7SModel, model_type="rwkv7s")
class RWKV7SBridge(RWKV7Bridge):
    """Bridge the RWKV-7S architecture provided by transformers-rwkv."""

    MODEL_CONFIG_CLASS = RWKV7SModelConfig

    def _is_adapter_param_name(self, param_name: str) -> bool:
        return super()._is_adapter_param_name(param_name) or param_name.endswith(
            (".up_lora.lora_A", ".up_lora.lora_B", ".down_lora.lora_A", ".down_lora.lora_B")
        )

    def _stream_weight_events_megatron_to_hf(
        self,
        megatron_model: MegatronModel | list[MegatronModel],
        hf_pretrained: HFPreTrained,
        cpu: bool = True,
        show_progress: bool = True,
        conversion_tasks: list[WeightConversionTask] | None = None,
        merge_adapter_weights: bool = True,
        weight_dtype: torch.dtype | None = None,
        with_megatron_names: bool = False,
        current_pp_stage_only: bool = False,
    ) -> Iterable[HFWeightTuple | HFSourcedWeightTuple | None]:
        if merge_adapter_weights:
            models = unwrap_model(megatron_model if isinstance(megatron_model, list) else [megatron_model])
            if conversion_tasks is None:
                conversion_tasks = self.build_conversion_tasks(hf_pretrained, models, weight_dtype=weight_dtype)
                weight_dtype = None
            tasks = []
            for task in conversion_tasks:
                if isinstance(task.mapping, _ReplicatedExpertMapping) and task.vp_stage is not None:
                    prefix, _, projection = task.param_name.rpartition(".experts.")
                    experts = models[task.vp_stage].get_submodule(f"{prefix}.experts")
                    adapter = getattr(experts, f"{projection.split('_', 1)[0]}_lora", None)
                    if adapter is not None:
                        # Leave caller-supplied conversion tasks reusable for unmerged export.
                        mapping = copy(task.mapping)
                        mapping.export_adapter = adapter
                        task = replace(task, mapping=mapping)
                tasks.append(task)
            conversion_tasks = tasks
        return super()._stream_weight_events_megatron_to_hf(
            megatron_model,
            hf_pretrained,
            cpu=cpu,
            show_progress=show_progress,
            conversion_tasks=conversion_tasks,
            merge_adapter_weights=merge_adapter_weights,
            weight_dtype=weight_dtype,
            with_megatron_names=with_megatron_names,
            current_pp_stage_only=current_pp_stage_only,
        )

    def hf_config_to_model_config(self, hf_config: PretrainedConfig) -> RWKV7SModelConfig:
        """Preserve all RWKV-7S architecture fields and configure BF16 training."""
        if getattr(hf_config, "architecture_version", None) != "rwkv7s":
            raise ValueError("Expected transformers-rwkv architecture_version='rwkv7s'.")
        from transformers import Rwkv7sConfig

        validated = Rwkv7sConfig(**hf_config.to_dict())
        return RWKV7SModelConfig(
            hf_config=validated.to_dict(),
            transformer=TransformerConfig(
                num_layers=validated.num_hidden_layers,
                hidden_size=validated.hidden_size,
                num_attention_heads=validated.num_attention_heads,
                ffn_hidden_size=validated.shared_expert_intermediate_size,
                kv_channels=validated.head_size,
                num_moe_experts=validated.num_experts,
                moe_ffn_hidden_size=validated.moe_intermediate_size,
                moe_router_topk=validated.num_experts_per_tok,
                moe_router_dtype="fp32",
                moe_router_load_balancing_type="none",
                moe_token_dispatcher_type="alltoall",
                normalization="LayerNorm",
                layernorm_epsilon=validated.layer_norm_epsilon,
                params_dtype=torch.bfloat16,
                bf16=True,
                gradient_accumulation_fusion=False,
            ),
            vocab_size=validated.vocab_size,
            seq_length=validated.context_length,
            should_pad_vocab=False,
            position_embedding_type="none",
            share_embeddings_and_output_weights=bool(validated.tie_word_embeddings),
        )

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Map replicated parameters and pack TE routed expert matrices on export."""
        names = [*self._base_param_names(), "model.loop_gate"]
        expert_names = tuple(
            f"model.layers.*.mlp.{param}" for param in _RWKV7S_MLP_PARAMS if param.startswith("experts.")
        )
        names.extend(f"model.layers.*.mlp.{param}" for param in _RWKV7S_MLP_PARAMS if not param.startswith("experts."))
        for head in ("autodeco.temp_fc1", "autodeco.temp_fc2", "autodeco.top_p_fc1", "autodeco.top_p_fc2"):
            names.extend(f"{head}.{param}" for param in ("weight", "bias"))
        return MegatronMappingRegistry(
            *(_RWKV7SMapping(megatron_param=f"hf.{name}", hf_param=name) for name in names),
            *(_ReplicatedExpertMapping(megatron_param=f"hf.{name}", hf_param=name) for name in expert_names),
            *(_ReplicatedExpertMapping(megatron_param=f"hf.{name}.weight*", hf_param=name) for name in expert_names),
        )
