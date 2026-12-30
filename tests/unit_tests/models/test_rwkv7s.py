# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RWKV-7S construction, strict FP32 preservation, conversion, SSO partition, and LoRA contracts."""

import copy
import json
import math
import runpy
import sys
import weakref
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


pytest.importorskip("transformers.models.rwkv7s", reason="Requires transformers-rwkv RWKV-7S")

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import Float16Module
from megatron.core.utils import PARAM_READY_CALLBACK_ATTR
from transformers import Rwkv7sConfig, Rwkv7sForCausalLM

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.utils import persistent_buffers
from megatron.bridge.models.rwkv7s import RWKV7SBridge, RWKV7SModel, RWKV7SModelBuilder, RWKV7SModelConfig
from megatron.bridge.models.rwkv7s import modeling_rwkv7s as modeling
from megatron.bridge.models.rwkv7s.modeling_rwkv7s import (
    _checkpoint_contexts,
    _CombineAllToAll,
    _DispatchAllToAll,
    _ep_subgroups,
    _FlashInferNVFP4Experts,
    _FlashInferNVFP4Linear,
    _has_triton_fp8,
    _NativeRwkv7sExperts,
    _pack_fp8_rows,
    _unpack_fp8_rows,
    _WeightedPreCombine,
)
from megatron.bridge.peft.rwkv7 import (
    HAVE_TE_GROUPED_LINEAR,
    RWKV7SLoRA,
    _grouped_bf16,
    _grouped_lora_wgrad,
    _RWKV7SGroupedLoRA,
    _SM120GroupedLoRAFunction,
    merge_and_reset_lora_adapters,
    stochastic_round_to_bf16,
)
from megatron.bridge.recipes.rwkv7s import (
    RWKV7SRouterBiasCallback,
    rwkv7s_8gpu_pro6000_config,
    rwkv7s_peft_config,
    rwkv7s_pretrain_config,
    rwkv7s_sso_param_group,
)


pytestmark = pytest.mark.unit


@pytest.fixture
def hf_config():
    return Rwkv7sConfig(
        hidden_size=64,
        num_hidden_layers=2,
        vocab_size=128,
        context_length=16,
        loop_layer_index_start=0,
        loop_layer_index_end=0,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        routed_scaling_factor=2.0,
        deep_embed_dim=4,
        rosa_dim=8,
        architectures=["Rwkv7sForCausalLM"],
    )


def _rwkv7s_34_6b_config(*, context_length: int = 4096) -> Rwkv7sConfig:
    return Rwkv7sConfig(
        hidden_size=4096,
        num_hidden_layers=32,
        vocab_size=65536,
        context_length=context_length,
        loop_layer_index_start=0,
        loop_layer_index_end=0,
        num_experts=224,
        num_experts_per_tok=4,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=2048,
        routed_scaling_factor=4.0,
        deep_embed_dim=16,
        rosa_dim=128,
    )


def _native_bf16_config(hf_config: Rwkv7sConfig) -> RWKV7SModelConfig:
    return replace(
        RWKV7SBridge().hf_config_to_model_config(hf_config), low_precision_mode="bf16", use_te_projections=False
    )


def test_builder_config_roundtrip(hf_config):
    cfg = AutoBridge.from_hf_config(hf_config).get_model_config()
    assert isinstance(cfg, RWKV7SModelConfig)
    restored = RWKV7SModelConfig.from_dict(cfg.as_dict())
    assert restored.resolved_hf_config() == cfg.resolved_hf_config()
    assert RWKV7SBridge.megatron_to_hf_config(cfg)["architecture_version"] == "rwkv7s"
    assert cfg.position_embedding_type == "none" and not cfg.should_pad_vocab
    assert cfg._get_num_floating_point_operations_with_runtime_stats(batch_size=2) > 0

    cfg.num_layers = 4
    cfg.num_moe_experts = 8
    cfg.moe_ffn_hidden_size = 48
    cfg.ffn_hidden_size = 96
    cfg.moe_router_topk = 3
    resolved = cfg.resolved_hf_config()
    assert resolved["num_hidden_layers"] == 4
    assert resolved["num_experts"] == 8
    assert resolved["moe_intermediate_size"] == 48
    assert resolved["shared_expert_intermediate_size"] == 96
    assert resolved["num_experts_per_tok"] == 3


@pytest.mark.parametrize(
    "field",
    [
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "context_parallel_size",
        "expert_tensor_parallel_size",
    ],
)
def test_reject_model_parallelism(hf_config, field):
    cfg = RWKV7SBridge().hf_config_to_model_config(hf_config)
    if not hasattr(cfg, field):
        raise ValueError(f"Config has no field '{field}'")
    setattr(cfg, field, 2)
    with pytest.raises(ValueError, match=field):
        RWKV7SModelBuilder(cfg).build_model(Mock())


@pytest.mark.parametrize("ep_size", [0, 3])
def test_reject_invalid_expert_parallel_size(hf_config, ep_size):
    cfg = _native_bf16_config(hf_config)
    cfg.expert_model_parallel_size = ep_size
    with pytest.raises(ValueError, match="expert_model_parallel_size"):
        RWKV7SModelBuilder(cfg).build_model(None)
    with pytest.raises(ValueError, match="expert_model_parallel_size"):
        rwkv7s_pretrain_config(hf_config, expert_model_parallel_size=ep_size)


@pytest.mark.parametrize("use_te", [False, True])
def test_expert_parallel_parameter_tags(hf_config, monkeypatch, use_te):
    if use_te:
        pytest.importorskip("transformer_engine.pytorch")
        if not torch.cuda.is_available():
            pytest.skip("Transformer Engine module construction requires CUDA")
    cfg = replace(
        _native_bf16_config(hf_config),
        use_te_projections=use_te,
        ep_all_to_all_fp8=True,
        ep_all_to_all_fp8_combine=True,
        ep_overlap_chunks=2,
    )
    cfg.use_cpu_initialization = True
    cfg.expert_model_parallel_size = 2
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    ep = Mock(spec=torch.distributed.ProcessGroup)
    ep.size.return_value = 2
    ep.rank.return_value = 1
    dp = Mock(spec=dist.ProcessGroup)
    dp.rank.return_value = 3
    edp = Mock(spec=dist.ProcessGroup)
    edp.rank.return_value = 1
    model = RWKV7SModelBuilder(cfg).build_model(ProcessGroupCollection(ep=ep, dp=dp, expt_dp=edp))
    routed_params = {name: param for name, param in model.named_parameters() if ".mlp.experts." in name}
    assert len(routed_params) == hf_config.num_hidden_layers * (4 if use_te else 2)
    assert all(not param.allreduce and rwkv7s_sso_param_group(name) == "sso" for name, param in routed_params.items())
    for layer in model.hf.model.layers:
        experts = layer.mlp.experts
        assert experts.local_num_experts == 2
        assert experts.ep_all_to_all_fp8 and experts.ep_all_to_all_fp8_combine
        assert experts.ep_overlap_chunks == 2
        assert getattr(layer.mlp.gate.weight, "allreduce", True)
        assert getattr(layer.mlp.shared_experts.up_proj.weight, "allreduce", True)

    RWKV7SLoRA(dim=4, expert_dim=4, train_router=True)(model)
    sharded = model.sharded_state_dict()
    for i, layer in enumerate(model.hf.model.layers):
        prefix = f"hf.model.layers.{i}.mlp"
        for projection in ("up_lora", "down_lora"):
            for factor in ("lora_A", "lora_B"):
                name = f"{prefix}.experts.{projection}.{factor}"
                param = getattr(getattr(layer.mlp.experts, projection), factor)
                assert not param.allreduce and param.requires_grad
                assert sharded[name].key == name
                assert sharded[name].global_shape == (hf_config.num_experts, *param.shape[1:])
                assert sharded[name].global_offset == (2, 0, 0)
                assert sharded[name].axis_fragmentations == (2, 1, 1)
                assert sharded[name].replica_id == (0, 0, 1)
        gate = sharded[f"{prefix}.gate.weight"]
        assert gate.replica_id == (0, 0, 3)
        assert gate.global_shape == layer.mlp.gate.weight.shape
        assert gate.global_offset == (0, 0)


def _check_expert_parallel_dispatch(rank, group, hf_config):
    from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sExperts

    # Each pair of experts uses a different EP rank. Include two routes from a
    # token to one rank, mixed with routes to both ranks and masked routes.
    cross_rank = ([[1, 0, 2, 4], [3, 2, 4, 4]], [[3, 2, 1, 4], [0, 1, 4, 4], [4, 4, 4, 4]])
    cases = (
        (cross_rank, ((5, 5), (3, 3))),
        (([[0, 1, 4, 4]], [[1, 0, 4, 4]]), ((4, 0), (2, 0))),
        (([[2, 3, 4, 4]], [[4, 4, 4, 4]]), ((0, 2), (0, 1))),
        (([[4, 4, 4, 4]], []), ((0, 0), (0, 0))),
    )
    local_config = Rwkv7sConfig(**{**hf_config.to_dict(), "num_experts": 2})
    for dtype in (torch.float32, torch.bfloat16):
        generator = torch.Generator().manual_seed(56)
        full = _NativeRwkv7sExperts(Rwkv7sExperts(hf_config), None, ep_all_to_all_fp8=False).to(dtype)
        local = _NativeRwkv7sExperts(Rwkv7sExperts(local_config), group, ep_all_to_all_fp8=False).to(dtype)
        with torch.no_grad():
            for parameter, shard in zip(full.parameters(), local.parameters(), strict=True):
                parameter.copy_(0.1 * torch.randn(parameter.shape, generator=generator))
                shard.copy_(parameter.chunk(2)[rank])

        for routes, (route_totals, unique_totals) in cases:
            full.zero_grad()
            local.zero_grad()
            ids = torch.tensor(routes[rank], dtype=torch.long).reshape(-1, 4)
            local_x = torch.randn(len(ids), hf_config.hidden_size, generator=generator).to(dtype).requires_grad_()
            local_w = torch.rand(ids.shape, generator=generator).requires_grad_()
            x = local_x.detach().clone().requires_grad_()
            weights = local_w.detach().clone().requires_grad_()
            expected = full(x, ids, weights)
            with patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as a2a:
                actual = checkpoint(local, local_x, ids, local_w, use_reentrant=False)
            counts, metadata, route_weights, dispatched, combined = (call.args[1] for call in a2a.call_args_list)
            assert counts.shape == (2, 2)
            num_routes = sum(i < 4 for row in routes[rank] for i in row)
            num_unique = sum(len({i // 2 for i in row if i < 4}) for row in routes[rank])
            assert metadata.shape == route_weights.shape == (num_routes,)
            assert metadata.dtype == torch.int64 and route_weights.dtype == torch.float32
            assert dispatched.shape == (num_unique, hf_config.hidden_size)
            assert combined.shape == (unique_totals[rank], hf_config.hidden_size)
            assert sum(a2a.call_args_list[1].args[2]) == route_totals[rank]
            tol = {"rtol": 0.025, "atol": 0.003} if dtype == torch.bfloat16 else {"rtol": 1e-5, "atol": 1e-6}
            torch.testing.assert_close(actual, expected, **tol)
            upstream = torch.randn(actual.shape, generator=generator).to(dtype)
            expected.backward(upstream)
            actual.backward(upstream)
            torch.testing.assert_close(local_x.grad, x.grad, **tol)
            torch.testing.assert_close(local_w.grad, weights.grad, **tol)
            assert local_w.grad[ids == 4].count_nonzero() == 0
            for parameter, shard in zip(full.parameters(), local.parameters(), strict=True):
                grad = parameter.grad.float()
                dist.all_reduce(grad, group=group)
                torch.testing.assert_close(shard.grad, grad.chunk(2)[rank].to(dtype), **tol)


def _check_fp8_collectives(rank, group, fp8_combine):
    # Rank 0 sends two rows to rank 1. The reverse leg has an empty sender.
    send, recv = ([0, 2], [0, 0]) if rank == 0 else ([0, 0], [2, 0])
    rows = (torch.arange(258, dtype=torch.bfloat16).reshape(2, 129) / 256).transpose(0, 1).contiguous().T
    weights = torch.tensor([0.25, 0.75])
    x = rows[: sum(send)].requires_grad_()
    w = weights[: sum(send)].requires_grad_()
    with patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as a2a:
        received, received_weights = _DispatchAllToAll.apply(x, w, send, recv, send, recv, group, True, fp8_combine)
        (received.mul(rows[: sum(recv)]).float().sum() + received_weights.square().sum()).backward()
    combine_wire_dtype = torch.uint8 if fp8_combine else torch.bfloat16
    assert [call.args[1].dtype for call in a2a.call_args_list] == [
        torch.float32,
        torch.uint8,
        combine_wire_dtype,
        torch.float32,
    ]
    assert a2a.call_args_list[1].args[1].shape == (sum(send), 133)
    expected = _unpack_fp8_rows(_pack_fp8_rows(rows), 129, rows.dtype)
    torch.testing.assert_close(received, rows[: sum(recv)], rtol=0.07, atol=0.001)
    torch.testing.assert_close(received_weights, weights[: sum(recv)], rtol=0, atol=0)
    torch.testing.assert_close(x.grad, (expected if fp8_combine else rows)[: sum(send)], rtol=0, atol=0)
    torch.testing.assert_close(w.grad, 2 * w, rtol=0, atol=0)

    y = rows[: sum(recv)].detach().requires_grad_()
    with patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as a2a:
        returned = _CombineAllToAll.apply(y, recv, send, group, True, fp8_combine)
        returned.backward(rows[: sum(send)])
    assert [call.args[1].dtype for call in a2a.call_args_list] == [combine_wire_dtype, torch.uint8]
    torch.testing.assert_close(returned, (expected if fp8_combine else rows)[: sum(send)], rtol=0, atol=0)
    torch.testing.assert_close(y.grad, expected[: sum(recv)], rtol=0, atol=0)


def _check_weight_only_combine(rank, group):
    send, recv = ([0, 2], [0, 0]) if rank == 0 else ([0, 0], [2, 0])
    rows = torch.arange(258, dtype=torch.float32).view(2, 129) / 41
    x = rows[: sum(send)].requires_grad_()
    with patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as a2a:
        returned = _CombineAllToAll.apply(x, send, recv, group, False, False, True)
        returned.backward(rows[: sum(recv)])
    assert [call.args[1].dtype for call in a2a.call_args_list] == [torch.float32, torch.bfloat16]
    torch.testing.assert_close(returned, rows[: sum(recv)], rtol=0, atol=0)
    torch.testing.assert_close(x.grad, x.detach().bfloat16().float(), rtol=0, atol=0)


def _check_ep_feed_forward(group, hf_config):
    from transformers.integrations import flash_rwkv2
    from transformers.models.rwkv7s import modeling_rwkv7s as hf_modeling

    torch.manual_seed(412)
    serial = RWKV7SModel(_native_bf16_config(hf_config), None)
    cfg = replace(_native_bf16_config(hf_config), router_bias_update_rate=0.01)
    cfg.use_cpu_initialization = True
    cfg.expert_model_parallel_size = 2
    parallel = RWKV7SModel(cfg, Mock(ep=group))
    assert serial.state_dict().keys() == parallel.state_dict().keys()
    serial_mlp, parallel_mlp = (model.hf.model.layers[0].mlp for model in (serial, parallel))
    with patch.object(hf_modeling.Rwkv7sFeedForward, "forward", autospec=True) as inference_forward:
        flat = torch.empty(2, hf_config.hidden_size, dtype=torch.bfloat16)
        metadata = (None, None, 2, object())
        assert parallel_mlp(flat, inference_metadata=metadata) is inference_forward.return_value
        assert inference_forward.call_args.args == (parallel_mlp, flat)
        assert inference_forward.call_args.kwargs["inference_metadata"] is metadata

    for model in (serial, parallel):
        RWKV7SLoRA(dim=4, alpha=8)(model)
    assert serial.state_dict().keys() == parallel.state_dict().keys()
    assert serial_mlp.shared_experts.up_proj.lora_A.keys() == parallel_mlp.shared_experts.up_proj.lora_A.keys()
    assert serial_mlp.shared_experts.down_proj.lora_B.keys() == parallel_mlp.shared_experts.down_proj.lora_B.keys()
    # Use the same EP collectives in the reference and vary only forward scheduling.
    reference_forward = hf_modeling.Rwkv7sFeedForward.forward.__get__(parallel_mlp)

    def token_shift(normed, x_k, *, initial_shift, cu_seqlens, return_final_state):
        assert normed.ndim == 2 and cu_seqlens.tolist() == [0, 4]
        assert return_final_state
        mixed = normed + initial_shift * x_k
        return mixed, mixed[-1:]

    def epilogue(routed, shared, *, residual, normed, input_ids, s_emb, s1, s2, s0, rosa_tokens, rosa_emb, rosa_proj):
        deep = torch.bmm(F.linear(normed, s1.T).unsqueeze(1), s_emb[input_ids].reshape(-1, s1.size(1), s1.size(1)))
        return (
            residual
            + (routed + shared) * s0
            + F.linear(deep.squeeze(1), s2.T)
            + F.linear(rosa_emb[rosa_tokens], rosa_proj)
        )

    with torch.no_grad():
        for name, param in parallel_mlp.named_parameters():
            if "lora_B" in name or name in {"s1", "s2", "rosa_proj.weight"}:
                param.normal_(std=0.1)
    trainable = {name: param for name, param in parallel_mlp.named_parameters() if param.requires_grad}
    hidden = torch.randn(1, 4, hf_config.hidden_size, dtype=torch.bfloat16)
    shift = torch.randn(1, hf_config.hidden_size, dtype=torch.bfloat16)
    residual = torch.randn_like(hidden)
    ids = torch.tensor([[1, 3, 5, 7]])
    cu_seqlens = torch.tensor([0, 4], dtype=torch.int32)
    with (
        patch.object(hf_modeling, "load_flash_rwkv2") as load,
        patch.object(flash_rwkv2, "load_flash_rwkv2", load),
    ):
        load.return_value.pretrain_cmix_tokenshift_bf16.side_effect = token_shift
        load.return_value.pretrain_cmix_deepembed_rosa_bf16.side_effect = epilogue

        def run(forward, tokens, chunks):
            parallel_mlp.experts.ep_overlap_chunks = chunks
            parallel.zero_grad()
            parallel.update_router_bias(apply_update=False)
            inputs = [t.detach().requires_grad_() for t in (tokens, shift, residual)]
            with (
                patch.object(
                    parallel_mlp.shared_experts, "forward", wraps=parallel_mlp.shared_experts.forward
                ) as shared,
                patch.object(parallel_mlp.experts, "forward", wraps=parallel_mlp.experts.forward) as routed,
            ):
                out, state = checkpoint(
                    forward,
                    *inputs,
                    use_reentrant=False,
                    context_fn=_checkpoint_contexts,
                    input_ids=ids,
                    rosa_tokens=ids.flatten(),
                    cu_seq_lens_q=cu_seqlens,
                )
            assert shared.call_count == chunks
            routed.assert_called_once()
            forward_counts = parallel._router_expert_counts[0].clone()
            assert forward_counts.sum() == tokens.size(1) * hf_config.num_experts_per_tok
            (out.float().sum() + state.float().sum()).backward()
            torch.testing.assert_close(parallel._router_expert_counts[0], forward_counts, rtol=0, atol=0)
            grads = {name: param.grad.clone() for name, param in trainable.items()}
            assert all(grad.count_nonzero() for grad in grads.values())
            return out, state, [t.grad for t in inputs], grads, forward_counts

        single = run(parallel_mlp, hidden, 1)
        torch.testing.assert_close(single, run(reference_forward, hidden, 1), rtol=0.016, atol=0.001)
        torch.testing.assert_close(single, run(parallel_mlp, hidden, 2), rtol=0.016, atol=0.008)
        # Equal chunks make the BF16 LoRA gradient accumulation exact and let
        # us check the forward, backward and checkpoint counts bit for bit.
        repeated = hidden[:, :2].repeat(1, 2, 1)
        torch.testing.assert_close(run(parallel_mlp, repeated, 1), run(parallel_mlp, repeated, 2), rtol=0, atol=0)
        uneven = hidden.flatten(0, 1)[: (4 if group.rank() == 0 else 3)]
        assert not parallel_mlp.experts.use_chunked_dispatch(uneven)


def _rwkv7s_ep_worker(rank, rendezvous, hf_config):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        group = dist.group.WORLD
        _check_expert_parallel_dispatch(rank, group, hf_config)
        for fp8_combine in (False, True):
            _check_fp8_collectives(rank, group, fp8_combine)
        _check_weight_only_combine(rank, group)
        _check_ep_feed_forward(group, hf_config)
        singleton = [dist.new_group([peer]) for peer in range(group.size())][rank]
        _check_ep_grouped_export(group, singleton, hf_config, use_te=False)
        _check_ep_grouped_export(group, singleton, hf_config, use_te=False, use_flashinfer=True)
        _check_dp_frozen_masters(group, singleton, hf_config)
        if HAVE_TE_GROUPED_LINEAR and torch.cuda.is_available():
            _check_ep_grouped_export(group, singleton, hf_config, use_te=True)
    finally:
        dist.destroy_process_group()


@torch.no_grad()
def _check_dp_frozen_masters(group, singleton, hf_config):
    groups = ProcessGroupCollection(dp=group, ep=singleton, pp=singleton, tp=singleton, expt_tp=singleton)
    cfg = replace(
        _native_bf16_config(hf_config),
        low_precision_mode="nvfp4_all",
        use_flashinfer_grouped_experts=True,
        prepack_frozen_weights=True,
        shard_frozen_bf16_master=True,
    )
    torch.manual_seed(91)
    model = RWKV7SModel(cfg, groups)
    full = RWKV7SModel(replace(cfg, shard_frozen_bf16_master=False), groups)
    model.load_state_dict(full.state_dict())
    for replica in (model, full):
        torch.manual_seed(97)
        RWKV7SLoRA(dim=4, expert_dim=4, use_nora=True)(replica)
        _fill_lora_b(replica)
    state = model.sharded_state_dict()
    for suffix in ("linear_attn.r_proj.base_layer.weight", "mlp.experts.up_proj", "mlp.experts.down_proj"):
        key = "hf.model.layers.0." + suffix
        weight = full.get_parameter(key)
        torch.testing.assert_close(model.get_parameter(key), weight.chunk(2)[group.rank()])
        assert state[key].global_shape == weight.shape
        assert state[key].global_offset[0] == group.rank() * weight.size(0) // 2
        assert state[key].replica_id == (0, 0, 0)
    adapter = state["hf.model.layers.0.mlp.experts.up_lora.lora_A"]
    assert adapter.global_shape[0] == hf_config.num_experts and adapter.replica_id[-1] == group.rank()

    bridge = AutoBridge.from_hf_config(hf_config)

    def export(replica):
        tasks = RWKV7SBridge().build_conversion_tasks(hf_config, [replica])
        return dict(bridge.export_hf_weights([replica], show_progress=False, conversion_tasks=tasks))

    expected = export(full)
    torch.testing.assert_close(export(model), expected, rtol=0, atol=0)
    _, reference_stats = merge_and_reset_lora_adapters(full, stochastic_rounding=False)

    def fake_pack(matrix):
        # Encode a sample of the master in each compact tensor to check gather order.
        codes = matrix.contiguous().view(torch.uint8)
        return codes[..., 1::4].contiguous(), codes[..., 1::32].contiguous(), matrix.float().abs().amax().view(1)

    experts = model.hf.model.layers[0].mlp.experts
    assert experts.master_group is group
    with (
        patch.object(experts, "_uses_nvfp4", return_value=True),
        patch.object(modeling, "_flashinfer_op", return_value=None),
        patch.object(modeling, "_quantize_nvfp4_activations", side_effect=fake_pack),
    ):
        _, actual_stats = merge_and_reset_lora_adapters(model, stochastic_rounding=False)
        assert actual_stats == pytest.approx(reference_stats, rel=1e-5)
        torch.testing.assert_close(export(model), expected, rtol=0, atol=0)
        torch.testing.assert_close(experts.up_fp4, fake_pack(expected["model.layers.0.mlp.experts.up_proj"])[0])

        # Exercise in-place export with nonzero deltas and populated execution caches.
        torch.manual_seed(101)
        _fill_lora_b(model)
        expected = export(model)
        model.merge_lora()
    assert not any("lora_" in name for name, _ in model.named_parameters())
    merged = export(model)
    torch.testing.assert_close(merged, expected, rtol=0, atol=0)
    Rwkv7sForCausalLM(hf_config).load_state_dict(merged, strict=True)
    for name in ("up", "down"):
        weight = expected[f"model.layers.0.mlp.experts.{name}_proj"]
        for prefix, matrix in ((name, weight), (f"{name}_t", weight.mT)):
            codes, scales, alpha = modeling._packed_weight(experts, prefix)
            torch.testing.assert_close((codes, scales), fake_pack(matrix)[:2])
            maxima = torch.stack([shard.abs().float().amax() for shard in matrix.chunk(group.size())])
            torch.testing.assert_close(alpha, maxima.repeat_interleave(weight.size(0) // group.size()))

    # FP8 edge layers keep the same sharded BF16 masters as the interior NVFP4 banks.
    edge = _FlashInferNVFP4Experts(
        full.hf.model.layers[0].mlp.experts,
        up_precision="fp8",
        down_precision="fp8",
        shard_frozen_bf16_master=True,
        dp_group=group,
    )
    edge.load_state_dict(
        {f"{name}_proj": expected[f"model.layers.0.mlp.experts.{name}_proj"] for name in ("up", "down")}
    )
    for name in ("up", "down"):
        weight = expected[f"model.layers.0.mlp.experts.{name}_proj"].float()
        scale = weight.abs().amax((1, 2)) / 448
        codes = (weight / scale[:, None, None]).to(torch.float8_e4m3fn).view(torch.uint8)
        torch.testing.assert_close(getattr(edge, f"{name}_fp8"), codes)
        torch.testing.assert_close(getattr(edge, f"{name}_fp8_scale"), scale)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo for CPU expert parallelism")
def test_expert_parallel_collectives_and_feed_forward(hf_config, tmp_path):
    mp.spawn(_rwkv7s_ep_worker, args=(f"file://{tmp_path / 'ep_rendezvous'}", hf_config), nprocs=2)


@torch.no_grad()
def _check_ep_grouped_export(group, singleton, hf_config, *, use_te, use_flashinfer=False):
    torch.manual_seed(89)
    cfg = replace(_native_bf16_config(hf_config), use_te_projections=use_te)
    if use_flashinfer:
        cfg = replace(
            cfg,
            low_precision_mode="nvfp4_all",
            use_flashinfer_grouped_experts=True,
            prepack_frozen_weights=True,
            shard_frozen_bf16_master=True,
        )
    cfg.expert_model_parallel_size = group.size()
    cfg.use_cpu_initialization = True
    groups = ProcessGroupCollection(ep=group, dp=group, pp=singleton, tp=singleton, expt_tp=singleton)
    model = RWKV7SModel(cfg, groups)
    if use_flashinfer:
        block = model.hf.model.layers[0]
        assert block.mlp.experts.master_group is None
        assert block.linear_attn.r_proj.master_group is group
    RWKV7SLoRA(dim=4, expert_dim=4, use_nora=True)(model)
    adapter = model.hf.model.layers[0].mlp.experts.up_lora
    initial = [torch.empty_like(adapter.lora_A) for _ in range(group.size())]
    dist.all_gather(initial, adapter.lora_A, group=group)
    assert not torch.equal(initial[0], initial[1])
    _fill_lora_b(model)
    bridge = AutoBridge.from_hf_config(hf_config)
    tasks = RWKV7SBridge().build_conversion_tasks(hf_config, [model])
    merged = dict(bridge.export_hf_weights([model], show_progress=False, conversion_tasks=tasks))
    unmerged = dict(
        bridge.export_hf_weights([model], show_progress=False, conversion_tasks=tasks, merge_adapter_weights=False)
    )
    for i, layer in enumerate(model.hf.model.layers):
        experts = layer.mlp.experts
        for name in ("up", "down"):
            key = f"model.layers.{i}.mlp.experts.{name}_proj"
            w = getattr(experts, f"{name}_proj")
            if use_te:
                w = torch.stack([getattr(w, f"weight{j}") for j in range(experts.local_num_experts)])
            local_merged = (w.float() + getattr(experts, f"{name}_lora").delta_weight()).to(w.dtype)
            for exported, local in ((merged, local_merged), (unmerged, w)):
                shards = [torch.empty_like(local) for _ in range(group.size())]
                dist.all_gather(shards, local, group=group)
                torch.testing.assert_close(exported[key], torch.cat(shards), rtol=0, atol=0)
    merge_and_reset_lora_adapters(model, seed=123)
    reset = [torch.empty_like(adapter.lora_A) for _ in range(group.size())]
    dist.all_gather(reset, adapter.lora_A, group=group)
    assert not torch.equal(reset[0], reset[1])


def _check_weight_only_dispatch(
    hf_config: Rwkv7sConfig, *, group: dist.ProcessGroup, intra: dist.ProcessGroup, inter: dist.ProcessGroup
) -> None:
    from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sExperts

    # The first token distinguishes slot order from a per-peer partial sum.
    # The second distinguishes fused multiply-add from a rounded product.
    rank = group.rank()
    ids = torch.tensor([[0, 2, 1, 4], [3, 4, 8, 8], [8, 8, 8, 8], [2, 3, 8, 8]])
    offsets = torch.tensor([2**26, -(2**26), 1, -1, 3, 0, 0, 0, 0], dtype=torch.bfloat16)
    local_config = Rwkv7sConfig(**{**hf_config.to_dict(), "num_experts": 2})

    def expert(rows: torch.Tensor, local_ids: torch.Tensor) -> torch.Tensor:
        return rows + offsets[rank * 2 + local_ids, None]

    for chunks, inner, outer in ((1, None, None), (2, None, None), (1, intra, inter)):
        bank = _FlashInferNVFP4Experts(
            Rwkv7sExperts(local_config),
            expert_weight_only=True,
            ep_group=group,
            intra_group=inner,
            inter_group=outer,
            ep_overlap_chunks=chunks,
        )
        x = torch.tensor([[0], [0], [0], [rank]], dtype=torch.bfloat16, requires_grad=True)
        weights = torch.ones(ids.shape)
        weights[1, 1] = 1 / 3
        weights.requires_grad_()
        with patch.object(bank, "_run_local", side_effect=expert):
            shared = Mock() if chunks > 1 else None
            output = checkpoint(bank, x, ids, weights, run_shared_chunk=shared, use_reentrant=False)
            torch.testing.assert_close(output, x.new_tensor([[3], [2**-25], [0], [2 * rank]]), rtol=0, atol=0)
            output.sum().backward()
        expected_grad = (x.detach() + offsets[ids]).float().masked_fill(ids == 8, 0)
        torch.testing.assert_close(weights.grad, expected_grad, rtol=0, atol=0)
        torch.testing.assert_close(x.grad, x.new_tensor([[4], [4 / 3], [0], [2]]), rtol=0, atol=0)


def _check_bf16_expert_parallel(hf_config: Rwkv7sConfig, group: dist.ProcessGroup) -> None:
    torch.manual_seed(229 + group.rank())
    experts = max(8, hf_config.num_experts)
    config = Rwkv7sConfig(**{**hf_config.to_dict(), "num_experts": experts, "num_experts_per_tok": 4})
    cfg = replace(_native_bf16_config(config), expert_weight_only=True, ep_hierarchical_group_size=2)
    cfg.expert_model_parallel_size = group.size()
    cfg.use_cpu_initialization = True
    model = RWKV7SModel(cfg, Mock(ep=group))
    bank = model.hf.model.layers[0].mlp.experts
    x = torch.randn(7 + group.rank(), config.hidden_size, dtype=torch.bfloat16)
    ids = torch.rand(len(x), experts).topk(4).indices
    weights = torch.rand(ids.shape, requires_grad=True)

    @torch.no_grad()
    def reference() -> torch.Tensor:
        def gather(shard: torch.Tensor) -> torch.Tensor:
            full = shard.new_empty((experts, *shard.shape[1:]))
            dist.all_gather_into_tensor(full, shard, group=group)
            return full[ids].float()

        def project(rows: torch.Tensor, name: str) -> torch.Tensor:
            weight = gather(getattr(bank, f"{name}_proj"))
            high = rows.bfloat16().float()
            out = weight @ high
            adapter = getattr(bank, f"{name}_lora")
            if adapter is None:
                return out.bfloat16()
            if name == "down":
                out += weight @ (rows - high).bfloat16().float()
            h = (gather(adapter.effective_a().bfloat16()) @ high).bfloat16()
            return out + (gather(adapter.lora_B) @ h.float()) * adapter.scaling

        hidden = project(x[:, None, :, None].float(), "up").float().relu().square()
        outputs = project(hidden.float(), "down").squeeze(-1)
        combined = torch.zeros_like(x, dtype=torch.float32)
        for slot in range(ids.size(1)):
            combined = (combined + outputs[:, slot].double() * weights[:, slot, None]).float()
        return combined.to(outputs.dtype)

    for adapt in (False, True):
        if adapt:
            RWKV7SLoRA(dim=4, expert_dim=4, expert_alpha=8, use_nora=True)(model)
        optimizer = torch.optim.AdamW((p for p in bank.parameters() if p.requires_grad), lr=0.01)
        before = checkpoint(bank, x, ids, weights, use_reentrant=False)
        torch.testing.assert_close(before, reference(), atol=0, rtol=0)
        before.float().square().sum().backward()
        optimizer.step()
        model.update_router_bias()
        after = bank(x, ids, weights)
        assert not torch.equal(before, after)
        torch.testing.assert_close(after, reference(), atol=0, rtol=0)


def _rwkv7s_hierarchical_ep_worker(rank, rendezvous, hf_config):
    from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sExperts

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=30))
    try:
        world = dist.group.WORLD
        assert world is not None
        serial = _NativeRwkv7sExperts(Rwkv7sExperts(hf_config), None, ep_all_to_all_fp8=False).float()
        cfg = replace(_native_bf16_config(hf_config), ep_hierarchical_group_size=2)
        cfg.expert_model_parallel_size = 4
        cfg.use_cpu_initialization = True
        local = RWKV7SModel(cfg, Mock(ep=world)).hf.model.layers[0].mlp.experts.float()
        assert dist.get_process_group_ranks(local.intra_group) == [rank // 2 * 2, rank // 2 * 2 + 1]
        inter_ranks = [rank % 2, rank % 2 + 2]
        assert dist.get_process_group_ranks(local.inter_group) == inter_ranks
        assert _ep_subgroups(world, 2) == (local.intra_group, local.inter_group)
        _check_weight_only_dispatch(hf_config, group=world, intra=local.intra_group, inter=local.inter_group)
        _check_bf16_expert_parallel(hf_config, world)

        generator = torch.Generator().manual_seed(56)
        with torch.no_grad():
            for full, shard in zip(serial.parameters(), local.parameters(), strict=True):
                full.copy_(0.1 * torch.randn(full.shape, generator=generator))
                shard.copy_(full[rank : rank + 1])

        cases = (
            ([[2, 3, 4], [0, 1, 3], [4, 4, 4]], [[3, 2, 4], [1, 0, 4]], [[1, 0, 4], [3, 2, 0]], [[0, 1, 4]]),
            ([[2, 3, 4], [2, 4, 4]], [], [[4, 4, 4]], []),
            ([], [[4, 4, 4]], [], []),
        )
        for routes in cases:
            ids = torch.tensor(routes[rank], dtype=torch.long).reshape(-1, 3)
            x = torch.randn((len(ids), hf_config.hidden_size), generator=generator, requires_grad=True)
            w = torch.rand(ids.shape, generator=generator, requires_grad=True)
            ref_x, ref_w = x.detach().requires_grad_(), w.detach().requires_grad_()
            serial.zero_grad()
            local.zero_grad()
            baseline = serial(ref_x, ids, ref_w)

            def unique_count(source, subgroup):
                return sum(any(expert < 4 and expert // 2 == subgroup for expert in row) for row in routes[source])

            send_splits = [unique_count(rank, subgroup) for subgroup in range(2)]
            recv_splits = [unique_count(peer, rank // 2) for peer in inter_ranks]
            shared = Mock()
            with patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as a2a:
                actual = checkpoint(local, x, ids, w, use_reentrant=False, run_shared=shared)
            shared.assert_called_once_with()
            dispatch, combine = [
                call
                for call in a2a.call_args_list
                if call.kwargs["group"] is local.inter_group
                and call.args[1].is_floating_point()
                and call.args[1].ndim == 2
            ]
            assert dispatch.args[2:4] == (recv_splits, send_splits)
            assert combine.args[2:4] == (send_splits, recv_splits)
            assert dispatch.args[1].shape == (sum(send_splits), hf_config.hidden_size)
            assert combine.args[1].shape == (sum(recv_splits), hf_config.hidden_size)
            torch.testing.assert_close(actual, baseline, rtol=1e-5, atol=1e-6)
            upstream = torch.randn(actual.shape, generator=generator)
            baseline.backward(upstream)
            actual.backward(upstream)
            torch.testing.assert_close(x.grad, ref_x.grad, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(w.grad, ref_w.grad, rtol=1e-5, atol=1e-6)
            assert w.grad[ids == 4].count_nonzero() == 0
            for full, shard in zip(serial.parameters(), local.parameters(), strict=True):
                dist.all_reduce(full.grad, group=world)
                torch.testing.assert_close(shard.grad, full.grad[rank : rank + 1], rtol=1e-5, atol=1e-6)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo for CPU expert parallelism")
def test_hierarchical_expert_parallel_collectives(hf_config, tmp_path):
    mp.spawn(_rwkv7s_hierarchical_ep_worker, args=(f"file://{tmp_path / 'hierarchical_ep'}", hf_config), nprocs=4)


@pytest.mark.parametrize(("num_rows", "width"), [(0, 256), (0, 129), (1, 129), (3, 129), (3, 256)])
def test_fp8_wire_packing(num_rows, width):
    rows = torch.linspace(-1, 1, width, dtype=torch.bfloat16).repeat(num_rows, 1)
    if num_rows > 1:
        rows[0].zero_()
    if width == 256:
        rows[:, :128] *= 1e-4
    rows = rows.T.contiguous().T
    packed = _pack_fp8_rows(rows)
    num_blocks = width // 128 if width % 128 == 0 else 1
    assert packed.is_contiguous() and packed.dtype == torch.uint8
    assert packed.shape == (num_rows, width + 4 * num_blocks)
    restored = _unpack_fp8_rows(packed, width, rows.dtype)
    assert torch.isfinite(restored).all()
    if num_rows > 1:
        assert restored[0].count_nonzero() == 0
    torch.testing.assert_close(restored, rows, rtol=0.067, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_gather_routes_accumulates_bf16_grad_in_fp32():
    pytest.importorskip("triton")
    x = torch.zeros(2, 129, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    indices = torch.tensor([0, 1, 0, 1, 0, 1], device=x.device)
    rows, _ = modeling._gather_routes(x, indices)
    grad = x.new_tensor([256, 512, 1, 1, -256, -512])[:, None].expand_as(rows)
    rows.backward(grad)
    torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_fp8_wire_packing(dtype):
    if not _has_triton_fp8(torch.device("cuda")):
        pytest.skip("Requires Triton E4M3FN support")
    rows = torch.randn(512, 5, generator=torch.Generator().manual_seed(18)).T.to(dtype)
    rows[0].zero_()
    rows[:, :128] *= 1e-6
    reference = _pack_fp8_rows(rows.float())
    packed = _pack_fp8_rows(rows.cuda())
    torch.testing.assert_close(packed.cpu(), reference, rtol=0, atol=0)
    restored = _unpack_fp8_rows(packed, 512, dtype)
    expected = _unpack_fp8_rows(reference, 512, torch.float32).to(dtype)
    torch.testing.assert_close(restored.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA"))],
)
@pytest.mark.parametrize(
    ("dtype", "num_routes", "need_local", "need_weights"),
    [
        (torch.float32, 43, True, True),
        (torch.bfloat16, 0, True, True),
        (torch.bfloat16, 9, True, True),
        (torch.bfloat16, 9, False, True),
        (torch.bfloat16, 9, True, False),
    ],
)
def test_weighted_precombine_fp32_reference(device, dtype, num_routes, need_local, need_weights):
    if device == "cuda":
        pytest.importorskip("triton")
    generator = torch.Generator().manual_seed(26)
    x = torch.randn(513, num_routes, generator=generator).T.to(dtype).requires_grad_(need_local)
    w = torch.rand(num_routes, generator=generator, requires_grad=need_weights)
    indices = torch.arange(num_routes) % 5
    dy = torch.randn(513, 7, generator=generator).T.to(dtype)
    reference = torch.zeros(7, 513).index_add(0, indices, x.float() * w[:, None]).to(dtype)
    reference.backward(dy)
    rows, weights = (t.detach().to(device).requires_grad_(t.requires_grad) for t in (x, w))
    actual = _WeightedPreCombine.apply(rows, weights, indices.to(device), 7)
    actual.backward(dy.to(device))
    torch.testing.assert_close(actual.cpu(), reference, atol=1e-4, rtol=0)
    for inp, ref in ((rows, x), (weights, w)):
        if ref.requires_grad:
            torch.testing.assert_close(inp.grad.cpu(), ref.grad, atol=1e-4, rtol=1e-5)


def test_weight_mapping_covers_every_hf_parameter_and_buffer(hf_config):
    reference = Rwkv7sForCausalLM(hf_config)
    registry = RWKV7SBridge().mapping_registry()
    for name, _ in list(reference.named_parameters()) + list(persistent_buffers(reference)):
        mapping = registry.megatron_to_hf_lookup("hf." + name)
        assert mapping is not None, f"Missing mapping for {name}"
        assert mapping.hf_param == name


@pytest.mark.parametrize("perform_init", [True, False])
@pytest.mark.parametrize("tie_embeddings", [False, True])
def test_strict_fp32_and_tied_weights_under_float16_module(hf_config, perform_init, tie_embeddings):
    cfg_src = Rwkv7sConfig(**{**hf_config.to_dict(), "tie_word_embeddings": tie_embeddings})
    cfg = _native_bf16_config(cfg_src)
    cfg.perform_initialization = perform_init
    cfg.use_cpu_initialization = True
    ctx = (
        patch("torch.cuda.current_device", side_effect=AssertionError("CPU construction must not initialize CUDA"))
        if not perform_init
        else nullcontext()
    )
    with ctx:
        model = RWKV7SModel(cfg, Mock())
    assert (model.hf.lm_head.weight is model.hf.model.embed_tokens.weight) is tie_embeddings
    wrapped = Float16Module(cfg.transformer, model)

    fp32_names = {"hf.model.loop_gate"}
    for i in range(hf_config.num_hidden_layers):
        fp32_names.add(f"hf.model.layers.{i}.mlp.gate.weight")
        fp32_names.add(f"hf.model.layers.{i}.mlp.gate.e_score_correction_bias")

    for name, tensor in list(wrapped.module.named_parameters()) + list(persistent_buffers(wrapped.module)):
        expected_dtype = torch.float32 if name in fp32_names else torch.bfloat16
        assert tensor.dtype == expected_dtype, (name, tensor.dtype, expected_dtype)
        assert tensor.device.type == "cpu"


def test_inactive_module_freezing(hf_config):
    single = RWKV7SModel(_native_bf16_config(hf_config), Mock())
    assert not single.hf.model.loop_gate.requires_grad
    assert all(not p.requires_grad for p in single.hf.autodeco.parameters())
    assert single.hf.model.layers[0].mlp.gate.weight.requires_grad

    two_round_cfg = Rwkv7sConfig(
        **{
            **hf_config.to_dict(),
            "num_hidden_layers": 4,
            "loop_layer_index_start": 1,
            "loop_layer_index_end": 3,
        }
    )
    two_round = RWKV7SModel(_native_bf16_config(two_round_cfg), Mock())
    assert two_round.hf.model.loop_gate.requires_grad
    assert all(not p.requires_grad for p in two_round.hf.autodeco.parameters())

    autodeco_cfg = Rwkv7sConfig(**{**hf_config.to_dict(), "train_autodeco": True})
    autodeco_model = RWKV7SModel(_native_bf16_config(autodeco_cfg), Mock())
    trainable = {name for name, param in autodeco_model.hf.named_parameters() if param.requires_grad}
    assert trainable and all(name.startswith("autodeco.") for name in trainable)


@pytest.mark.parametrize("chunk_size", [0, 3])
def test_labels_are_not_shifted_twice(hf_config, chunk_size):
    cfg = _native_bf16_config(hf_config)
    cfg.head_chunk_size = chunk_size
    model = RWKV7SModel(cfg, Mock())
    tokens = torch.randint(hf_config.vocab_size, (2, 8))
    labels = tokens[:, 1::2]
    labels[0, -1] = -100
    hidden = torch.randn(2, 4, hf_config.hidden_size, dtype=torch.bfloat16, requires_grad=True)

    def head_ce(hidden, weight, targets, *, chunk_rows, lora_a, lora_b, lora_scale, use_nora):
        assert chunk_rows == (chunk_size or labels.numel())
        assert targets.is_contiguous()
        logits = F.linear(hidden, weight).float()
        return F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")

    with (
        patch.object(model.hf.model, "forward", return_value=Mock(last_hidden_state=hidden)),
        patch("transformers.integrations.flash_rwkv2.load_flash_rwkv2") as load_flash,
    ):
        op = load_flash.return_value.pretrain_head_ce_bf16
        op.side_effect = head_ce
        losses = model(tokens[:, ::2], labels=labels)
        expected = F.cross_entropy(model.hf.lm_head(hidden).float().transpose(1, 2), labels, reduction="none")
        torch.testing.assert_close(losses, expected)
        losses.sum().backward()
    load_flash.assert_called_once_with()
    op.assert_called_once()
    assert hidden.grad[0, -1].count_nonzero() == 0


@pytest.mark.parametrize("infctx_chunk_size", [0, 4])
def test_chunked_head_metrics(hf_config: Rwkv7sConfig, infctx_chunk_size: int) -> None:
    cfg = replace(
        _native_bf16_config(hf_config), head_chunk_size=2, infctx_chunk_size=infctx_chunk_size, checkpoint_infctx=True
    )
    model = RWKV7SModel(cfg, None)
    tokens = torch.arange(7).unsqueeze(0)
    labels = torch.tensor([[0, 0, 2, -100, 1, 5, -100]])
    hidden = torch.eye(7, hf_config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    weight = model.hf.lm_head.weight
    with torch.no_grad():
        weight.zero_()
        weight.diagonal()[:7].copy_(torch.arange(1, 8))

    def backbone(input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(last_hidden_state=hidden[input_ids])

    def head_ce(x: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, **kwargs: object) -> torch.Tensor:
        logits = F.linear(x.float(), weight.float())
        return F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")

    def head_linear(x: torch.Tensor, weight: torch.Tensor, **kwargs: object) -> torch.Tensor:
        assert not torch.is_grad_enabled()
        assert x.ndim == 2 and x.size(0) <= cfg.head_chunk_size
        return F.linear(x.float(), weight.float())

    with (
        patch.object(model.hf.model, "forward", side_effect=backbone),
        patch("transformers.integrations.flash_rwkv2.load_flash_rwkv2") as load,
        torch.utils.checkpoint.set_checkpoint_early_stop(False),
    ):
        flash = load.return_value
        flash.pretrain_head_ce_bf16.side_effect = head_ce
        project = flash.pretrain_head_linear_bf16
        project.side_effect = head_linear
        baseline = model(tokens, labels=labels, rosa_ids=tokens)
        baseline_grads = torch.autograd.grad(baseline.sum(), (hidden, weight))
        assert model.head_metrics_eos_id is None and not model.head_metrics
        project.assert_not_called()

        model.head_metrics_eos_id = 0
        losses = model(tokens, labels=labels, rosa_ids=tokens)
        torch.testing.assert_close(losses, baseline)
        calls = project.call_count
        torch.testing.assert_close(torch.autograd.grad(losses.sum(), (hidden, weight)), baseline_grads)
        assert project.call_count == calls > 0

        with torch.no_grad():
            logits = F.linear(hidden[tokens].float(), weight.float())[labels != -100]
            log_probs = logits.log_softmax(-1)
            expected = {
                "nll_sum": baseline.sum(),
                "correct_sum": torch.tensor(3),
                "entropy_sum": -(log_probs.exp() * log_probs).sum(),
                "confidence_sum": logits.softmax(-1).amax(-1).sum(),
                "tokens_sum": torch.tensor(5),
                "eos_correct_sum": torch.tensor(1),
                "eos_tokens_sum": torch.tensor(2),
            }
            torch.testing.assert_close(model.head_metrics, expected)
            assert all(not value.requires_grad for value in model.head_metrics.values())
            model(tokens, labels=torch.full_like(labels, -100), rosa_ids=tokens)
            torch.testing.assert_close(
                model.head_metrics, {key: torch.zeros_like(value) for key, value in expected.items()}
            )


def test_chunked_lm_head_skips_autodeco_and_preserves_sapo_projection(hf_config: Rwkv7sConfig) -> None:
    cfg = replace(RWKV7SBridge().hf_config_to_model_config(hf_config), expert_weight_only=True, head_chunk_size=4)
    model = RWKV7SModel(cfg, None)
    tokens = torch.arange(10).view(2, 5)
    hidden = torch.randn(2, 5, hf_config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    selector = torch.eye(2, hf_config.hidden_size, requires_grad=True)
    indices = torch.arange(20).view(10, 2)
    ranges = [(0, 4), (4, 8), (8, 10)]
    projected: list[int] = []
    chunks: list[tuple[int, int]] = []

    def project(
        hidden_states: torch.Tensor,
        head_spec: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, bool],
        use_unfused_projections: bool,
    ) -> torch.Tensor:
        # SAPO overrides the HF projection to update two vocabulary rows.
        assert not use_unfused_projections
        projected.append(hidden_states.numel() // hidden_states.size(-1))
        logits = F.linear(hidden_states.float(), head_spec[0].float())
        return logits.index_add_(-1, torch.tensor([1, 3]), F.linear(hidden_states.float(), selector))

    def readout(logits: torch.Tensor, start: int, end: int) -> torch.Tensor:
        assert logits.shape == (end - start, hf_config.vocab_size) and logits.dtype == torch.float32
        chunks.append((start, end))
        return logits.log_softmax(-1).gather(-1, indices[start:end])

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        assert not tensor.ndim or tensor.size(-1) != hf_config.vocab_size
        return tensor

    with (
        patch.object(model.hf.model, "forward", return_value=SimpleNamespace(last_hidden_state=hidden)),
        patch.object(model.hf, "_project_lm_head", project),
        patch.object(model.hf.autodeco, "forward", side_effect=AssertionError("Unexpected AutoDeco call")),
    ):
        with pytest.raises(ValueError, match="labels"):
            model(tokens, labels=tokens, head_chunk_fn=readout)
        expected = model(tokens).log_softmax(-1).gather(-1, indices.view(2, 5, 2))
        grads = torch.autograd.grad(expected.sum(), (hidden, selector))
        projected.clear()
        with torch.no_grad(), patch.object(modeling, "checkpoint", wraps=checkpoint) as replay:
            torch.testing.assert_close(model(tokens, head_chunk_fn=readout), expected)
            replay.assert_not_called()
        assert projected == [4, 4, 2] and chunks == ranges

        projected.clear()
        chunks.clear()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            actual = model(tokens, head_chunk_fn=readout)
        torch.testing.assert_close(actual, expected)
        assert projected == [4, 4, 2] and chunks == ranges
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), (hidden, selector)), grads)
        assert sorted(projected) == sorted([4, 4, 2] * 2)
        assert sorted(chunks) == sorted(ranges * 2)

        previous: weakref.ReferenceType[torch.Tensor] | None = None

        def select_view(logits: torch.Tensor, start: int, end: int) -> torch.Tensor:
            nonlocal previous
            assert previous is None or previous() is None
            previous = weakref.ref(logits)
            return logits[:, :2]

        with torch.no_grad():
            torch.testing.assert_close(model(tokens, head_chunk_fn=select_view), model(tokens)[:, :, :2])


def _defer_bucket(*params: torch.Tensor) -> Mock:
    # A flat buffer write bypasses _version. Post-gather processing may also bump it.
    @torch.no_grad()
    def publish() -> None:
        for i, param in enumerate(params):
            (param.data if i == 0 else param).fill_(0.125 * (i + 1))

    callback = Mock(side_effect=publish)
    for param in params:
        setattr(param, PARAM_READY_CALLBACK_ATTR, callback)
    return callback


@torch.no_grad()
def test_weight_only_cache_waits_for_mcore_param_gather(hf_config: Rwkv7sConfig) -> None:
    model = RWKV7SModel(
        replace(_native_bf16_config(hf_config), low_precision_mode="fp8", expert_weight_only=True), None
    )
    RWKV7SLoRA(dim=4, alpha=4, expert_dim=4, expert_alpha=4)(model)
    layer = model.hf.model.layers[0]
    dense, bank = layer.linear_attn.r_proj, layer.mlp.experts
    x = torch.eye(hf_config.hidden_size, dtype=torch.bfloat16)
    old = dense(x)
    packed = bank._weight_only_pack("up", bank.up_proj)
    model.update_router_bias()
    dense_bucket = _defer_bucket(dense.lora_A["default"].weight, dense.lora_B["default"].weight)
    expert_bucket = _defer_bucket(bank.up_lora.lora_A, bank.up_lora.lora_B)
    actual = dense(x)
    expert_bucket.assert_not_called()
    torch.testing.assert_close(actual, (old.float() + 0.125).bfloat16(), atol=0, rtol=0)
    assert bank._weight_only_pack("up", bank.up_proj) is packed
    ids = torch.zeros(len(x), dtype=torch.long)
    with patch.object(modeling, "_sm120", return_value=True), patch.object(modeling, "triton", True):
        output = bank._run_local(x, ids)
        bank.up_lora.disable_adapter_layers()
        assert not torch.equal(output, bank._run_local(x, ids))
    torch.testing.assert_close(dense(x), actual, atol=0, rtol=0)
    dense_bucket.assert_called_once()
    expert_bucket.assert_called_once()


@torch.no_grad()
def test_weight_only_fused_reads_wait_for_mcore_buckets(hf_config: Rwkv7sConfig) -> None:
    model = RWKV7SModel(replace(RWKV7SBridge().hf_config_to_model_config(hf_config), expert_weight_only=True), None)
    backbone = model.hf.model
    layer = backbone.layers[-1]
    _defer_bucket(backbone.embedding_norm.weight)
    _defer_bucket(layer.input_layernorm.weight, layer.linear_attn.g_norm.weight)
    _defer_bucket(layer.mlp.rosa_proj.weight)
    final = _defer_bucket(backbone.norm.weight)
    head = _defer_bucket(model.hf.lm_head.weight)

    def fused_layer(x: torch.Tensor) -> torch.Tensor:
        final.assert_not_called()
        output: torch.Tensor = layer.mlp(x * layer.input_layernorm.weight * layer.linear_attn.g_norm.weight)
        return output

    def fused_backbone(**kwargs: object) -> SimpleNamespace:
        x = layer(backbone.embedding_norm.weight.expand(1, 2, -1))
        head.assert_not_called()
        return SimpleNamespace(last_hidden_state=x * backbone.norm.weight)

    with (
        patch.object(backbone, "forward", side_effect=fused_backbone),
        patch.object(layer, "forward", side_effect=fused_layer),
        patch.object(layer.mlp, "forward", side_effect=lambda x: x * layer.mlp.rosa_proj.weight[:, 0]),
        patch("transformers.models.rwkv7s.modeling_rwkv7s.load_flash_rwkv2") as flash,
    ):
        flash.return_value.pretrain_head_linear_bf16.side_effect = lambda x, w, **kwargs: F.linear(
            x.float(), w.float()
        )
        logits = model(torch.arange(2).view(1, 2))
    torch.testing.assert_close(
        logits, torch.full_like(logits, 0.125**5 * 0.25 * hf_config.hidden_size), rtol=0, atol=0
    )


@pytest.mark.parametrize("operation", ["export", "merge"])
@torch.no_grad()
def test_weight_only_export_waits_for_mcore_param_gather(hf_config: Rwkv7sConfig, operation: str) -> None:
    from megatron.bridge.training.model_load_save import temporary_distributed_context

    bridge = AutoBridge.from_hf_config(hf_config)
    model = RWKV7SModel(replace(bridge.get_model_config(), expert_weight_only=True), None)
    RWKV7SLoRA(dim=4, alpha=4, expert_dim=4, expert_alpha=4, train_router=True)(model)
    layer = model.hf.model.layers[0]
    dense, bank = layer.linear_attn.r_proj, layer.mlp.experts
    expected_dense = (dense.weight.float() + 0.125).bfloat16()
    expected_expert = (bank.up_proj.float() + 0.125).bfloat16()
    _defer_bucket(dense.lora_A["default"].weight, dense.lora_B["default"].weight)
    _defer_bucket(bank.up_lora.lora_A, bank.up_lora.lora_B)
    if operation == "export":
        _defer_bucket(layer.mlp.gate.weight)
        with temporary_distributed_context():
            exported = dict(bridge.export_hf_weights([model], show_progress=False))
        torch.testing.assert_close(
            exported["model.layers.0.mlp.gate.weight"], torch.full_like(layer.mlp.gate.weight, 0.125)
        )
        actual_dense = exported["model.layers.0.linear_attn.r_proj.weight"]
        actual_expert = exported["model.layers.0.mlp.experts.up_proj"]
    else:
        model.merge_lora()
        actual_dense, actual_expert = layer.linear_attn.r_proj.weight, bank.up_proj
    torch.testing.assert_close(actual_dense, expected_dense, atol=0, rtol=0)
    torch.testing.assert_close(actual_expert, expected_expert, atol=0, rtol=0)


@pytest.mark.parametrize("operation", ["refresh", "cpu", "to", "load"])
@torch.no_grad()
def test_weight_only_cache_release_before_offload(hf_config: Rwkv7sConfig, operation: str) -> None:
    model = RWKV7SModel(
        replace(_native_bf16_config(hf_config), low_precision_mode="fp8", expert_weight_only=True), None
    )
    RWKV7SLoRA(dim=4, target_modules=["r_proj"])(model)
    _fill_lora_b(model)
    layer = model.hf.model.layers[0]
    dense, bank = layer.linear_attn.r_proj, layer.mlp.experts
    x = torch.randn(2, hf_config.hidden_size, dtype=torch.bfloat16)
    expected = dense(x)
    merged = weakref.ref(dense._merged_weight_cache[1])
    codes = weakref.ref(bank._weight_only_pack("up", bank.up_proj)[0])
    model.update_router_bias(apply_update=False)
    assert merged() is not None and codes() is not None
    state = model.state_dict()
    if operation == "refresh":
        model.refresh_cache()
    elif operation == "cpu":
        model.cpu()
    elif operation == "to":
        model.to(device="meta")
    else:
        model.load_state_dict(state)
    assert merged() is None and codes() is None
    if operation == "to":
        model.load_state_dict(state, assign=True)
    torch.testing.assert_close(dense(x), expected, rtol=0, atol=0)
    packed = bank._weight_only_pack("up", bank.up_proj)
    model.update_router_bias()
    assert dense._merged_weight_cache is None
    assert packed is bank._weight_only_pack("up", bank.up_proj)


@pytest.mark.parametrize("use_nora", [False, True])
def test_weight_only_dense_adapter_step_and_export(hf_config: Rwkv7sConfig, use_nora: bool) -> None:
    from megatron.bridge.training.model_load_save import temporary_distributed_context

    torch.manual_seed(7)
    bridge = AutoBridge.from_hf_config(hf_config)
    model = RWKV7SModel(replace(_native_bf16_config(hf_config), expert_weight_only=True), None)
    peft = RWKV7SLoRA(dim=4, alpha=8, use_nora=use_nora, target_modules=["r_proj"])
    peft(model)
    projection = model.hf.model.layers[0].linear_attn.r_proj
    a, b = projection.lora_A["default"].weight, projection.lora_B["default"].weight
    optimizer = torch.optim.AdamW([a, b], lr=0.01)
    x = torch.randn(2, 7, hf_config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    with torch.inference_mode():
        initial = projection(x)
    projection(x).float().square().mean().backward()
    assert b.grad.count_nonzero()
    optimizer.step()
    optimizer.zero_grad()
    x.grad = None
    with temporary_distributed_context(), torch.no_grad(), torch.autocast("cpu"):
        exported = dict(bridge.export_hf_weights([model], show_progress=False))
    merged = exported["model.layers.0.linear_attn.r_proj.weight"]
    expected = F.linear(x, merged)
    assert not torch.equal(initial, expected)
    with patch.object(projection, "delta_weight", wraps=projection.delta_weight) as merge:
        out = checkpoint(projection, x, use_reentrant=False)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        with peft.disable_adapter(model):
            torch.testing.assert_close(projection(x), initial, rtol=0, atol=0)
        grad = torch.randn_like(out)
        out.backward(grad)
        assert merge.call_count == 1
    torch.testing.assert_close(x.grad, torch.autograd.grad(expected, x, grad)[0], rtol=0, atol=0)
    effective_a = a.float()
    if use_nora:
        effective_a = effective_a / (effective_a.norm(dim=0, keepdim=True) + 1e-6)
    update = F.linear(F.linear(x.detach(), effective_a.bfloat16()), b) * 2
    torch.testing.assert_close((a.grad, b.grad), torch.autograd.grad(update, (a, b), grad), rtol=0, atol=0)
    # A flat optimizer buffer write bypasses the factor's version counter.
    saved_b = b.detach().clone()
    b.data.zero_()
    model.update_router_bias()
    torch.testing.assert_close(projection(x), initial, rtol=0, atol=0)
    b.data.copy_(saved_b)
    with torch.autocast("cpu"):
        model.merge_lora()
    torch.testing.assert_close(model.hf.model.layers[0].linear_attn.r_proj.weight, merged, rtol=0, atol=0)


@pytest.mark.parametrize("use_nora", [False, True])
@pytest.mark.parametrize("autocast", [False, True])
def test_weight_only_head_adapter_fp32_gradients(hf_config: Rwkv7sConfig, use_nora: bool, autocast: bool) -> None:
    cfg = replace(_native_bf16_config(hf_config), expert_weight_only=True, head_chunk_size=1, checkpoint_infctx=True)
    model = RWKV7SModel(cfg, None)
    RWKV7SLoRA(dim=2, alpha=2, use_nora=use_nora, target_modules=["lm_head"])(model)
    head = model.hf.lm_head
    a, b = head.lora_A["default"].weight, head.lora_B["default"].weight
    with torch.no_grad():
        a.zero_()
        b.zero_()
        a[0, 0] = b[0, 0] = 1
        if use_nora:
            # Close normalized columns expose premature rounding of the effective A.
            a[:, :2] = torch.tensor([[1, 1], [1, 1 + 2**-7]])
        else:
            # Cancel the adapter so cross entropy gives column 0 a gradient of 1 / vocab_size.
            head.weight.zero_()
            head.weight[0, 0] = -1
    # Two batch rows keep token_loss chunked even within a single infctx step.
    tokens = torch.ones(2, 2, dtype=torch.long)
    hidden = torch.zeros(2, hf_config.hidden_size, dtype=torch.bfloat16)
    hidden[:, 0], hidden[:, 1] = 1, -1
    dy = torch.tensor([[0.5 + 2**-10, -0.5], [0.25, -0.25]])

    def backbone(input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(last_hidden_state=hidden[input_ids])

    with (
        patch.object(model.hf.model, "forward", side_effect=backbone),
        torch.autocast("cpu", enabled=autocast),
    ):
        selected = model(tokens, head_chunk_fn=lambda logits, start, end: logits[:, 0])
        da, db = torch.autograd.grad(selected, (a, b), dy)
        if not use_nora:
            assert da[0, 0] == db[0, 0] == 2**-10
            for chunk_size in (0, 1):
                model.infctx_chunk_size = chunk_size
                losses = model(tokens, labels=tokens, rosa_ids=tokens)
                da_loss, db_loss = torch.autograd.grad(losses, (a, b), dy * hf_config.vocab_size)
                assert da_loss[0, 0] == db_loss[0, 0] == 2**-10

    effective_a = a.float()
    if use_nora:
        effective_a = effective_a / (effective_a.norm(dim=0, keepdim=True) + 1e-6)
    update = F.linear(F.linear(hidden[tokens].float(), effective_a), b.float())[..., 0]
    torch.testing.assert_close((da, db), torch.autograd.grad(update, (a, b), dy), rtol=0, atol=0)


def test_weight_only_head_adapter_step_and_export(hf_config: Rwkv7sConfig) -> None:
    from transformers.integrations.flash_rwkv2 import flash_rwkv2_linear_spec

    from megatron.bridge.training.model_load_save import temporary_distributed_context

    torch.manual_seed(17)
    bridge = AutoBridge.from_hf_config(hf_config)
    model = RWKV7SModel(replace(bridge.get_model_config(), expert_weight_only=True, head_chunk_size=4), None)
    RWKV7SLoRA(dim=4, alpha=8, use_nora=True, target_modules=["lm_head"])(model)
    head = model.hf.lm_head
    a, b = head.lora_A["default"].weight, head.lora_B["default"].weight
    optimizer = torch.optim.AdamW([a, b], lr=0.01)
    tokens = torch.arange(8).view(2, 4)
    hidden = torch.randn(2, 4, hf_config.hidden_size, dtype=torch.bfloat16, requires_grad=True)

    def project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return F.linear(x.float(), weight.float())

    with patch.object(model.hf.model, "forward", return_value=SimpleNamespace(last_hidden_state=hidden)):
        model(tokens, labels=tokens).mean().backward()
        optimizer.step()
        optimizer.zero_grad()
        hidden.grad = None
        with temporary_distributed_context(), torch.no_grad():
            merged = dict(bridge.export_hf_weights([model], show_progress=False))["lm_head.weight"]
        expected = project(hidden, merged)
        assert not torch.equal(head.weight, merged)
        torch.testing.assert_close(model(tokens), expected, rtol=0, atol=0)
        selected = model(tokens, head_chunk_fn=lambda logits, start, end: logits[:, :3])
        torch.testing.assert_close(selected, expected[..., :3], rtol=0, atol=0)
        dy = torch.randn_like(selected)
        dx = torch.autograd.grad(selected, hidden, dy)[0]
        torch.testing.assert_close(dx, torch.autograd.grad(expected[..., :3], hidden, dy)[0], rtol=0, atol=0)
        model.head_metrics_eos_id = 0
        losses = model(tokens, labels=tokens)
        torch.testing.assert_close(losses, F.cross_entropy(expected.transpose(1, 2), tokens, reduction="none"))
        torch.testing.assert_close(model.head_metrics["confidence_sum"], expected.softmax(-1).amax(-1).sum())
        losses.mean().backward()
        for p in (a, b, hidden):
            assert p.grad is not None and p.grad.isfinite().all() and p.grad.count_nonzero()
        model.merge_lora()
        assert flash_rwkv2_linear_spec(model.hf.lm_head) is not None
        torch.testing.assert_close(model.hf.lm_head.weight, merged, rtol=0, atol=0)


@pytest.mark.parametrize("use_nora", [False, True])
def test_lora_fused_spec_and_merge(hf_config, use_nora):
    from transformers.integrations.flash_rwkv2 import flash_rwkv2_linear_spec

    cfg = _native_bf16_config(hf_config)
    model = RWKV7SModel(cfg, Mock())
    peft = RWKV7SLoRA(dim=4, alpha=8, use_nora=use_nora)
    peft(model)
    peft.set_params_to_save(model)
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    assert len(trainable) == 24
    assert all("lora_A" in name or "lora_B" in name for name in trainable)
    assert peft.params_to_save == trainable
    for block in model.hf.model.layers:
        assert getattr(block.mlp.experts, "up_lora", None) is None
        assert getattr(block.mlp.experts, "down_lora", None) is None
        assert not block.mlp.gate.weight.requires_grad

    layer = model.hf.model.layers[0].linear_attn.r_proj
    _, a, b, scale, nora = flash_rwkv2_linear_spec(layer)
    assert a.shape == (4, 64) and b.shape == (64, 4)
    assert scale == 2 and nora == use_nora

    with torch.no_grad():
        b.fill_(0.1)
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    unmerged = layer(x)
    with peft.disable_adapter(model):
        assert flash_rwkv2_linear_spec(layer)[1] is None
    assert flash_rwkv2_linear_spec(layer)[1] is not None

    model.merge_lora()
    assert all("lora_" not in name for name, _ in model.named_parameters())
    torch.testing.assert_close(model.hf.model.layers[0].linear_attn.r_proj(x), unmerged, rtol=0.05, atol=0.05)


@torch.no_grad()
def _fill_lora_b(model: torch.nn.Module, *, std: float = 0.015) -> None:
    for name, param in model.named_parameters():
        if "lora_B" in name:
            param.normal_(std=std)


@pytest.mark.parametrize(
    ("kwargs", "field"), [({"expert_dim": -1}, "expert_dim"), ({"expert_dim": 2, "expert_alpha": 0}, "expert_alpha")]
)
def test_grouped_lora_config_validation(kwargs, field):
    with pytest.raises(ValueError, match=field):
        RWKV7SLoRA(**kwargs)


@pytest.mark.parametrize("use_nora", [False, True])
@pytest.mark.parametrize("train_router", [False, True])
def test_grouped_lora_training(hf_config, caplog, use_nora, train_router):
    torch.manual_seed(41)
    model = RWKV7SModel(_native_bf16_config(hf_config), None)
    block = model.hf.model.layers[0]
    rows = torch.randn(16, hf_config.hidden_size, dtype=torch.bfloat16)

    def forward():
        _, weights, indices = block.mlp.gate(rows)
        return block.linear_attn.r_proj(rows), block.mlp.experts(rows, indices, weights)

    original = forward()
    peft = RWKV7SLoRA(dim=4, alpha=8, expert_dim=3, expert_alpha=6, use_nora=use_nora, train_router=train_router)
    peft(model)
    assert "No modules matched" not in caplog.text
    torch.testing.assert_close(forward(), original, rtol=0, atol=0)
    gate = block.mlp.gate
    assert gate.weight.requires_grad is train_router and gate.weight.dtype == torch.float32
    assert not gate.e_score_correction_bias.requires_grad
    peft.set_params_to_save(model)
    assert ("hf.model.layers.0.mlp.gate.weight" in peft.params_to_save) is train_router
    experts = block.mlp.experts
    assert not experts.up_proj.requires_grad and not experts.down_proj.requires_grad
    _fill_lora_b(model)
    with peft.disable_adapter(model):
        torch.testing.assert_close(forward(), original, rtol=0, atol=0)

    sum(t.float().square().mean() for t in forward()).backward()
    dense = block.linear_attn.r_proj
    parameters = [dense.lora_A["default"].weight, dense.lora_B["default"].weight]
    if train_router:
        parameters.append(gate.weight)
    else:
        assert gate.weight.grad is None
    for adapter in (experts.up_lora, experts.down_lora):
        parameters.extend((adapter.lora_A, adapter.lora_B))
        offsets = torch.tensor([0, adapter.in_features, adapter.in_features * adapter.out_features - 1])
        delta = adapter.delta_weight()
        torch.testing.assert_close(adapter.sample_delta(offsets), delta.flatten(1)[:, offsets])
        torch.testing.assert_close(adapter.delta_weight(1), delta[1])
    for param in parameters:
        assert param.grad is not None and param.grad.isfinite().all() and param.grad.count_nonzero() > 0


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or not hasattr(torch, "_grouped_mm"), reason="Requires CUDA grouped GEMM"
            ),
        ),
    ],
)
def test_grouped_lora_backward_with_empty_experts(device):
    adapter = _RWKV7SGroupedLoRA(
        3, in_features=5, out_features=7, dim=3, alpha=3, use_nora=True, device=torch.device(device)
    )
    rows = torch.randn(4, 5, device=device, dtype=torch.bfloat16, requires_grad=True)
    offsets = torch.tensor([0, 2, 2, 4], device=device)
    assert adapter(rows, offsets=offsets).count_nonzero() == 0
    _fill_lora_b(adapter)
    out = adapter(rows, offsets=offsets)
    torch.testing.assert_close(out, adapter(rows, m_indptr=offsets.int()), rtol=0, atol=0)
    expected = torch.cat(
        [
            F.linear(F.linear(rows[start:end], adapter.effective_a()[i].to(rows.dtype)), adapter.lora_B[i])
            for i, start, end in ((0, 0, 2), (2, 2, 4))
        ]
    )
    torch.testing.assert_close(out, expected, rtol=0.016, atol=0.00025)
    torch.testing.assert_close(out, adapter(rows, splits=[2, 0, 2]), rtol=0, atol=0)
    out.sum().backward()
    for grad in (rows.grad, adapter.lora_A.grad, adapter.lora_B.grad):
        assert grad.isfinite().all() and grad.count_nonzero() > 0
    assert not adapter.lora_A.grad[1].count_nonzero() and not adapter.lora_B.grad[1].count_nonzero()
    adapter.zero_grad()
    adapter(rows[:0], splits=[0, 0, 0]).sum().backward()
    for param in adapter.parameters():
        assert param.grad is not None and not param.grad.count_nonzero()


@pytest.fixture
def sm120_flashinfer():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (12, 0):
        pytest.skip("Requires SM120+")
    pytest.importorskip("triton")
    return pytest.importorskip("flashinfer")


@pytest.mark.parametrize("rank", [8, 16, 32])
@pytest.mark.parametrize("use_nora", [False, True])
def test_sm120_grouped_lora(sm120_flashinfer, rank, use_nora):
    torch.manual_seed(37)
    adapter = _RWKV7SGroupedLoRA(
        4, in_features=128, out_features=64, dim=rank, alpha=rank * 2, use_nora=use_nora, device=torch.device("cuda")
    )
    _fill_lora_b(adapter)
    x = torch.randn(53, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ptr = torch.tensor([0, 5, 5, 53, 53], device=x.device, dtype=torch.int32)
    with patch.object(_SM120GroupedLoRAFunction, "apply", wraps=_SM120GroupedLoRAFunction.apply) as grouped:
        out = adapter(x, m_indptr=ptr)
    grouped.assert_called_once()
    dy = torch.randn_like(out)
    grads = torch.autograd.grad(out, (x, *adapter.parameters()), dy)
    a = adapter.effective_a().to(x.dtype)
    ref = (
        torch.cat(
            [
                F.linear(F.linear(x[:5], a[0]), adapter.lora_B[0]),
                F.linear(F.linear(x[5:], a[2]), adapter.lora_B[2]),
            ]
        )
        * adapter.scaling
    )
    expected = torch.autograd.grad(ref, (x, *adapter.parameters()), dy)
    torch.testing.assert_close(out, ref, atol=0.002, rtol=0.02)
    torch.testing.assert_close(grads, expected, atol=0.005, rtol=0.02)
    for grad in grads[1:]:
        assert grad[1::2].count_nonzero() == 0
    dh = torch.randn(53, rank, device="cuda", dtype=x.dtype)
    wg = _grouped_lora_wgrad(dh, x, ptr)
    torch.testing.assert_close(wg[2], (dh[5:].float().T @ x[5:].float()).to(x.dtype))
    assert not wg[1::2].count_nonzero()
    empty = adapter(x[:0], m_indptr=torch.zeros_like(ptr))
    assert all(not g.count_nonzero() for g in torch.autograd.grad(empty.sum(), (x, *adapter.parameters())))


@pytest.mark.parametrize("backend", ["auto", "b12x"])
def test_sm120_nvfp4_dense(sm120_flashinfer, backend):
    if backend == "b12x":
        pytest.importorskip("cutlass.cute")
    linear = torch.nn.Linear(128, 256, bias=False, device="cuda", dtype=torch.bfloat16)
    module = _FlashInferNVFP4Linear(linear).requires_grad_(False)
    weight = torch.eye(128, device="cuda", dtype=torch.bfloat16).repeat(2, 1)
    module.load_state_dict({"weight": weight})
    assert module.w_fp4.shape == (256, 64) and module.wt_fp4.shape == (128, 128)
    assert list(module.state_dict()) == ["weight"]
    # SM121 auto excludes b12x, so exercise both using the same packed rows.
    lookup = modeling._flashinfer_op

    def mm_fp4(*args, **kwargs):
        assert kwargs.pop("backend") == "auto"
        return sm120_flashinfer.mm_fp4(*args, backend=backend, **kwargs)

    gemm = Mock(side_effect=mm_fp4)
    x = torch.randn(1, 4099, 128, device="cuda", dtype=weight.dtype).sign().requires_grad_()
    with patch.object(modeling, "_flashinfer_op", side_effect=lambda name: gemm if name == "mm_fp4" else lookup(name)):
        y = module(x)
        dy = torch.randn_like(y).sign()
        y.backward(dy)
    assert gemm.call_count == 2
    torch.testing.assert_close(y, F.linear(x, weight), rtol=0, atol=0)
    torch.testing.assert_close(x.grad, dy @ weight, rtol=0, atol=0)
    module.load_state_dict({"weight": -weight})
    torch.testing.assert_close(module(x), -y)
    module.weight.requires_grad_(True)
    module(x).sum().backward()
    assert module.weight.grad is not None


@pytest.mark.parametrize("precision", ["nvfp4_mixed", "fp8"])
def test_sm120_nvfp4_grouped(sm120_flashinfer, precision):
    from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sExperts

    cfg = Rwkv7sConfig(hidden_size=128, moe_intermediate_size=128, num_experts=4, num_experts_per_tok=2)
    bank = Rwkv7sExperts(cfg).to(device="cuda", dtype=torch.bfloat16)
    experts = _FlashInferNVFP4Experts(bank, up_precision=precision, down_precision=precision).requires_grad_(False)
    eye = torch.eye(128, device="cuda", dtype=torch.bfloat16)
    up = torch.stack([eye.roll(i * 16, 0) for i in range(4)])
    down = torch.stack([eye.roll(i + 1, 0) for i in range(4)])
    experts.load_state_dict({"up_proj": up, "down_proj": down})
    if precision == "fp8":
        assert experts.up_fp8.shape == experts.down_fp8.shape == up.shape
        # With a row maximum of one, 0.984375 rounds to 1 in E4M3 and stays distinct in BF16.
        probe = eye.new_ones(1, 128)
        probe[0, 0] = 0.984375
        projected = experts._run_local(probe, torch.zeros(1, dtype=torch.long, device="cuda"))
        torch.testing.assert_close(projected, torch.ones_like(probe), rtol=0, atol=0)
    else:
        assert experts.up_fp4.shape == experts.down_fp4.shape == (4, 128, 64)
        assert experts.up_t_sf.shape == experts.down_t_sf.shape == (4, 128, 8)
    assert set(experts.state_dict()) == {"up_proj", "down_proj"}
    ids = torch.tensor([0] * 3 + [2] * 131 + [3] * 5, device="cuda")
    # Powers of two keep both quantization stages exact while changing the scale of every block.
    block = torch.arange(len(ids), device="cuda")[:, None] + torch.arange(8, device="cuda")
    x = (2.0 ** -(block % 4)).repeat_interleave(16, dim=1).to(eye.dtype).requires_grad_()
    result = experts._run_local(x, ids)
    ref = torch.bmm(up[ids], x.unsqueeze(2)).relu().square()
    ref = torch.bmm(down[ids], ref).squeeze(2)
    torch.testing.assert_close(result, ref)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), x), torch.autograd.grad(ref.sum(), x))
    experts.requires_grad_(True)
    uncached = experts._run_local(x, ids)
    torch.testing.assert_close(uncached, ref)
    uncached.sum().backward()
    for projection in (experts.up_proj, experts.down_proj):
        assert projection.grad.isfinite().all() and projection.grad.count_nonzero()
        assert not projection.grad[1].count_nonzero()
    experts.requires_grad_(False)
    assert experts._run_local(x[:0], ids[:0]).shape == (0, 128)
    routes = torch.tensor([[0, 2], [3, 4], [4, 4]], device="cuda")
    weights = torch.ones(3, 2, device="cuda", requires_grad=True)
    tokens = x[:3].detach().clone()
    tokens[-1].fill_(1e6)
    tokens.requires_grad_()
    output = experts(tokens, routes, weights)
    expected = torch.stack(
        [
            x[0].square().roll(1) + x[0].square().roll(35),
            x[1].square().roll(52),
            torch.zeros_like(x[2]),
        ]
    )
    torch.testing.assert_close(output, expected)
    output.sum().backward()
    assert not tokens.grad[-1].count_nonzero() and not weights.grad[routes == 4].count_nonzero()
    experts.load_state_dict({"up_proj": -up, "down_proj": down})
    assert not experts._run_local(x, ids).count_nonzero()
    with patch.object(modeling, "_flashinfer_op", return_value=None), pytest.raises(RuntimeError, match="FlashInfer"):
        experts._run_local(x, ids)


def test_stochastic_bf16_rounding_expected_value_and_seed():
    values = torch.tensor([1.0 + 1e-4, -1.0 - 1e-4, 0.25 + 3e-5, -0.25 + 3e-5])
    samples = values.expand(1 << 18, -1)
    rounded = stochastic_round_to_bf16(samples, torch.Generator().manual_seed(71))
    assert torch.equal(rounded, stochastic_round_to_bf16(samples, torch.Generator().manual_seed(71)))
    torch.testing.assert_close(rounded.float().mean(dim=0), values, rtol=0, atol=6e-6)
    # Include a signaling NaN with its entire payload in the discarded bits.
    specials = torch.tensor([0, -(1 << 31), 0x7F800001, 0x7F800000, -0x800000, 0x7F7FFFFF], dtype=torch.int32)
    rounded = stochastic_round_to_bf16(specials.view(torch.float32)).float()
    expected = torch.tensor([0.0, -0.0, math.nan, math.inf, -math.inf, torch.finfo(torch.bfloat16).max])
    torch.testing.assert_close(rounded, expected, rtol=0, atol=0, equal_nan=True)
    assert rounded[1].signbit()
    assert stochastic_round_to_bf16(torch.tensor(1.0)).item() == 1.0


@pytest.mark.parametrize("stochastic_rounding", [False, True])
def test_grouped_lora_merge_and_reset(hf_config, stochastic_rounding):
    torch.manual_seed(93)
    model = RWKV7SModel(_native_bf16_config(hf_config), None)
    peft = RWKV7SLoRA(dim=4, expert_dim=4, use_nora=True, train_router=True)
    peft(model)
    _fill_lora_b(model)
    twin = copy.deepcopy(model) if stochastic_rounding else None
    block = model.hf.model.layers[0]
    dense, experts, gate = block.linear_attn.r_proj, block.mlp.experts, block.mlp.gate
    before_a = {name: param.detach().clone() for name, param in model.named_parameters() if "lora_A" in name}
    before_gate = (gate.weight.detach().clone(), gate.e_score_correction_bias.clone())
    rows = torch.randn(12, hf_config.hidden_size, dtype=torch.bfloat16)

    def forward():
        _, weights, indices = gate(rows)
        with torch.no_grad():
            return dense(rows), experts(rows, indices, weights)

    before = forward()
    reset, stats = peft.merge_and_reset_lora_adapters([model], stochastic_rounding=stochastic_rounding, seed=131)
    assert {id(param) for param in reset} == {id(param) for name, param in model.named_parameters() if "lora_" in name}
    for name, param in model.named_parameters():
        if "lora_A" in name:
            assert not torch.equal(param, before_a[name])
        elif "lora_B" in name:
            assert not param.count_nonzero()
    torch.testing.assert_close((gate.weight, gate.e_score_correction_bias), before_gate, rtol=0, atol=0)
    assert stats["num_dense_merged"] == 6 * hf_config.num_hidden_layers
    assert stats["num_expert_modules_merged"] == hf_config.num_hidden_layers
    assert all(math.isfinite(value) and value > 0 for value in stats.values())
    if twin is None:
        torch.testing.assert_close(forward(), before, rtol=0.035, atol=0.008)
    else:
        _, other_stats = merge_and_reset_lora_adapters(twin, seed=131)
        assert stats == other_stats
        torch.testing.assert_close(model.state_dict(), twin.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("use_te", [False, True])
@torch.no_grad()
def test_grouped_lora_merged_hf_export(hf_config, tmp_path, use_te):
    from safetensors.torch import load_file

    from megatron.bridge.training.model_load_save import temporary_distributed_context

    if use_te:
        pytest.importorskip("transformer_engine.pytorch")
        if not torch.cuda.is_available():
            pytest.skip("Transformer Engine module construction requires CUDA")
    torch.manual_seed(97)
    config = replace(_native_bf16_config(hf_config), use_te_projections=use_te)
    model = RWKV7SModel(config, None)
    RWKV7SLoRA(dim=4, alpha=8, expert_dim=4, expert_alpha=8, use_nora=True)(model)
    _fill_lora_b(model)
    bridge = AutoBridge.from_hf_config(hf_config)
    with temporary_distributed_context():
        merged = dict(bridge.export_hf_weights([model], show_progress=False, cpu=True))
        unmerged = dict(bridge.export_hf_weights([model], show_progress=False, cpu=True, merge_adapter_weights=False))
        bridge.save_hf_pretrained([model], tmp_path, show_progress=False)
        bridge.save_hf_weights([model], tmp_path / "base", show_progress=False, merge_adapter_weights=False)
    torch.testing.assert_close(load_file(tmp_path / "model.safetensors"), merged, rtol=0, atol=0)
    torch.testing.assert_close(load_file(tmp_path / "base/model.safetensors"), unmerged, rtol=0, atol=0)
    assert (tmp_path / "config.json").is_file()
    fresh = Rwkv7sForCausalLM(hf_config)
    assert fresh.state_dict().keys() == merged.keys() == unmerged.keys()
    fresh.load_state_dict(merged, strict=True, assign=True)
    for i, layer in enumerate(model.hf.model.layers):
        prefix = f"model.layers.{i}"
        experts = layer.mlp.experts
        for name in ("up", "down"):
            key = f"{prefix}.mlp.experts.{name}_proj"
            base = getattr(experts, f"{name}_proj")
            if use_te:
                base = torch.stack([getattr(base, f"weight{j}") for j in range(experts.local_num_experts)])
            delta = getattr(experts, f"{name}_lora").delta_weight()
            torch.testing.assert_close(unmerged[key], base, rtol=0, atol=0)
            torch.testing.assert_close(merged[key], (base.float() + delta).to(base.dtype), rtol=0, atol=0)
        dense = layer.linear_attn.r_proj
        a, b = dense.lora_A["default"].weight.float(), dense.lora_B["default"].weight.float()
        delta = (b @ (a / (a.norm(dim=0, keepdim=True) + 1e-6))) * dense.scaling["default"]
        key = f"{prefix}.linear_attn.r_proj.weight"
        torch.testing.assert_close(unmerged[key], dense.weight, rtol=0, atol=0)
        torch.testing.assert_close(merged[key], (dense.weight.float() + delta).to(dense.weight.dtype), rtol=0, atol=0)

    if use_te:
        # TE also accepts packed base weights in native checkpoints alongside the factors.
        state = model.state_dict()
        for key, weight in unmerged.items():
            if key.endswith((".mlp.experts.up_proj", ".mlp.experts.down_proj")):
                for j in range(weight.size(0)):
                    del state[f"hf.{key}.weight{j}"]
                state[f"hf.{key}"] = weight
        model.load_state_dict(state, strict=True)

    merge_and_reset_lora_adapters(model, stochastic_rounding=False)
    with temporary_distributed_context():
        reset = dict(bridge.export_hf_weights([model], show_progress=False, cpu=True, merge_adapter_weights=False))
    torch.testing.assert_close(reset, merged, rtol=0, atol=0)

    _fill_lora_b(model)
    with temporary_distributed_context():
        expected_after_merge = dict(bridge.export_hf_weights([model], show_progress=False, cpu=True))
    model.merge_lora()
    assert all("lora_" not in name for name, _ in model.named_parameters())
    with temporary_distributed_context():
        merged_in_place = dict(bridge.export_hf_weights([model], show_progress=False, cpu=True))
    for key, expected_weight in expected_after_merge.items():
        if ".mlp.experts." in key:
            torch.testing.assert_close(merged_in_place[key], expected_weight, rtol=0, atol=0)
        else:
            # PEFT's Linear.merge() casts delta to BF16 before adding (1 BF16 ULP vs FP32 accumulate).
            torch.testing.assert_close(merged_in_place[key], expected_weight, rtol=0.02, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="RWKV-7S model forward requires CUDA")
@pytest.mark.parametrize("use_te", [False, True])
@torch.no_grad()
def test_grouped_lora_exported_hf_logits(hf_config, use_te):
    pytest.importorskip("flashrwkv2")
    from megatron.bridge.training.model_load_save import temporary_distributed_context

    if use_te:
        pytest.importorskip("transformer_engine.pytorch")
    torch.manual_seed(53)
    config = replace(_native_bf16_config(hf_config), use_te_projections=use_te)
    model = RWKV7SModel(config, None).cuda().train()
    tokens = torch.tensor([[14, 8, 58, 45, 39, 22, 3, 101]], device="cuda")
    base = model.hf(input_ids=tokens, use_cache=False).logits
    RWKV7SLoRA(dim=4, expert_dim=4, train_router=True)(model)
    torch.testing.assert_close(model.hf(input_ids=tokens, use_cache=False).logits, base, rtol=0, atol=0)
    _fill_lora_b(model)
    with temporary_distributed_context():
        exported = dict(AutoBridge.from_hf_config(hf_config).export_hf_weights([model], show_progress=False, cpu=True))
    fresh = Rwkv7sForCausalLM(hf_config)
    fresh.load_state_dict(exported, strict=True, assign=True)
    fresh.cuda().train()
    adapted = model.hf(input_ids=tokens, use_cache=False).logits
    restored = fresh(input_ids=tokens, use_cache=False).logits
    # The fused TimeMix rounds the low-rank path and the base projection separately.
    assert (restored - adapted).float().norm() / adapted.float().norm() < 0.035


@pytest.mark.parametrize("use_nora", [False, True])
def test_native_adapter_export(hf_config, tmp_path, use_nora):
    from safetensors.torch import load_file

    bridge = AutoBridge.from_hf_config(hf_config)
    model = RWKV7SModel(_native_bf16_config(hf_config), Mock())
    peft = RWKV7SLoRA(dim=4, alpha=8, use_nora=use_nora)
    peft(model)
    _fill_lora_b(model, std=0.1)
    expected = {
        name.removeprefix("hf.").replace(".default.", "."): parameter
        for name, parameter in model.named_parameters()
        if ".lora_A." in name or ".lora_B." in name
    }
    assert len(expected) == 24
    exported = list(bridge.export_adapter_weights([model], show_progress=False, with_megatron_names=True))
    bridge.save_hf_adapter([model], tmp_path, peft, show_progress=False, base_model_name_or_path="rwkv7s-base")
    assert {item.param_name for item in exported} == expected.keys()
    for item in exported:
        assert item.megatron_param_names == ("hf." + item.param_name.replace(".weight", ".default.weight"),)
        torch.testing.assert_close(item.weight, expected[item.param_name], rtol=0, atol=0)
    saved = load_file(tmp_path / "adapter_model.safetensors")
    assert saved.keys() == {"base_model.model." + name for name in expected}
    config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert config["r"] == 4 and config["lora_alpha"] == 8
    assert config.get("use_nora") is (True if use_nora else None)
    assert config["base_model_name_or_path"] == "rwkv7s-base"


@pytest.mark.parametrize("use_nora", [False, True])
def test_native_merged_export_includes_buffers_and_fp32(hf_config, use_nora):
    from megatron.bridge.training.model_load_save import temporary_distributed_context

    bridge = AutoBridge.from_hf_config(hf_config)
    model = RWKV7SModel(_native_bf16_config(hf_config), pg_collection=None)
    with torch.no_grad():
        model.hf.model.layers[0].mlp.gate.e_score_correction_bias.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))
    expected = {
        name: tensor.detach().clone()
        for name, tensor in list(model.hf.named_parameters()) + list(persistent_buffers(model.hf))
    }
    RWKV7SLoRA(dim=4, alpha=8, use_nora=use_nora)(model)
    _fill_lora_b(model, std=0.1)
    with torch.no_grad():
        for name, module in model.hf.named_modules():
            if not hasattr(module, "lora_A"):
                continue
            weight_name = f"{name}.weight"
            a = module.lora_A["default"].weight.float()
            if use_nora:
                a = a / (a.norm(dim=0, keepdim=True) + 1e-6)
            weight = expected[weight_name]
            delta = 2 * (module.lora_B["default"].weight.float() @ a)
            expected[weight_name] = (weight.float() + delta).to(weight.dtype)
    with temporary_distributed_context():
        exported = list(bridge.export_hf_weights([model], show_progress=False, cpu=True))
    exported_dict = {item.param_name: item.weight for item in exported}
    assert exported_dict.keys() == expected.keys()
    for name, tensor in expected.items():
        assert exported_dict[name].dtype == tensor.dtype, name
        torch.testing.assert_close(exported_dict[name], tensor, rtol=0, atol=0)


def test_sso_param_partition_covers_every_parameter(hf_config):
    model = RWKV7SModel(_native_bf16_config(hf_config), Mock())
    sso_names = {n for n, _ in model.named_parameters() if rwkv7s_sso_param_group(n) == "sso"}
    adamw_names = {n for n, _ in model.named_parameters() if rwkv7s_sso_param_group(n) == "adamw"}
    assert sso_names | adamw_names == {n for n, _ in model.named_parameters()}
    assert not (sso_names & adamw_names)

    expected_sso = {
        f"hf.model.layers.{i}.{suffix}"
        for i in range(hf_config.num_hidden_layers)
        for suffix in (
            "linear_attn.r_proj.weight",
            "linear_attn.k_proj.weight",
            "linear_attn.v_proj.weight",
            "linear_attn.o_proj.weight",
            "mlp.shared_experts.up_proj.weight",
            "mlp.shared_experts.down_proj.weight",
            "mlp.experts.up_proj",
            "mlp.experts.down_proj",
            "mlp.s1",
        )
    }
    assert sso_names == expected_sso


@pytest.mark.parametrize("projection", ["up_proj", "down_proj"])
def test_sso_te_expert_weights(projection):
    prefix = f"hf.model.layers.12.mlp.experts.{projection}"
    assert rwkv7s_sso_param_group(f"{prefix}.weight0") == "sso"
    assert rwkv7s_sso_param_group(f"{prefix}.weight129") == "sso"
    assert rwkv7s_sso_param_group(f"{prefix}._extra_state") == "adamw"
    assert rwkv7s_sso_param_group("hf.model.layers.12.mlp.gate.weight") == "adamw"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("low_precision_mode", "fp4"),
        ("low_precision_edge_layers", -1),
        ("use_flashinfer_grouped_experts", 1),
        ("expert_weight_only", 1),
        ("prepack_frozen_weights", None),
        ("shard_frozen_bf16_master", 0),
        ("shard_frozen_bf16_master", True),
        ("checkpoint_strategy", "layers"),
        ("wkv_checkpoint_interval", 8),
        ("wkv_checkpoint_interval", 16.0),
        ("ep_all_to_all_fp8", 1),
        ("ep_all_to_all_fp8_combine", 1),
        ("ep_hierarchical_group_size", 1),
        ("ep_hierarchical_group_size", 2.0),
        ("ep_overlap_chunks", 0),
        ("ep_overlap_chunks", True),
    ],
)
def test_invalid_precision_and_ep_config(hf_config, field, value):
    with pytest.raises(ValueError, match=field):
        replace(_native_bf16_config(hf_config), **{field: value})


@pytest.mark.parametrize("mode", ["bf16", "fp8"])
def test_weight_only_precision_config(hf_config, mode):
    cfg = replace(_native_bf16_config(hf_config), low_precision_mode=mode, expert_weight_only=True)
    restored = RWKV7SModelConfig.from_dict(cfg.as_dict())
    assert restored.resolved_use_flashinfer_grouped_experts()
    assert not restored.resolved_ep_all_to_all_fp8()
    assert not restored.resolved_ep_all_to_all_fp8_combine()
    for override in (
        {"low_precision_mode": "nvfp4_all"},
        {"use_flashinfer_grouped_experts": False},
        {"ep_all_to_all_fp8": True},
        {"ep_all_to_all_fp8_combine": True},
    ):
        with pytest.raises(ValueError, match="expert_weight_only"):
            replace(cfg, **override)


def test_native_nvfp4_lora_config():
    cfg = replace(
        _native_bf16_config(_rwkv7s_34_6b_config()), low_precision_mode="nvfp4_mixed", native_nvfp4_lora=True
    )
    restored = RWKV7SModelConfig.from_dict(cfg.as_dict())
    assert restored.prepack_frozen_weights and restored.aligned_experts and not restored.expert_weight_only
    assert restored.resolved_use_flashinfer_grouped_experts()
    assert not restored.resolved_ep_all_to_all_fp8()
    assert not restored.resolved_ep_all_to_all_fp8_combine()
    for field in ("moe_ffn_hidden_size", "hidden_size"):
        invalid = RWKV7SModelConfig.from_dict(cfg.as_dict())
        setattr(invalid, field, 192)
        with pytest.raises(ValueError, match="divisible by 128"):
            invalid.validate_low_precision()
    for override in (
        {"low_precision_mode": "bf16"},
        {"expert_weight_only": True},
        {"use_flashinfer_grouped_experts": False},
        {"ep_all_to_all_fp8": True},
    ):
        with pytest.raises(ValueError, match="native_nvfp4_lora"):
            replace(cfg, **override)


def test_flashinfer_selection(hf_config):
    cfg = replace(_native_bf16_config(hf_config), low_precision_mode="nvfp4_all")
    assert cfg.checkpoint_strategy == "all" and cfg.wkv_checkpoint_interval == 16
    assert not cfg.prepack_frozen_weights and not cfg.shard_frozen_bf16_master
    assert not cfg.resolved_use_flashinfer_grouped_experts(torch.device("cpu"))
    assert replace(cfg, use_flashinfer_grouped_experts=True).resolved_use_flashinfer_grouped_experts()
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)) as capability,
        patch("megatron.bridge.models.rwkv7s.rwkv7s_config._flashinfer_op") as op,
    ):
        assert cfg.resolved_use_flashinfer_grouped_experts()
        assert not replace(cfg, use_flashinfer_grouped_experts=False).resolved_use_flashinfer_grouped_experts()
        assert not replace(cfg, low_precision_mode="bf16").resolved_use_flashinfer_grouped_experts()
        capability.return_value = (10, 0)
        assert not cfg.resolved_use_flashinfer_grouped_experts()
        capability.return_value = (12, 1)
        op.return_value = None
        assert not cfg.resolved_use_flashinfer_grouped_experts()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Transformer Engine module construction requires CUDA")
@pytest.mark.parametrize("mode", ["nvfp4_mixed", "nvfp4_all"])
def test_prepacked_projection_precision(hf_config, mode):
    pytest.importorskip("transformer_engine.pytorch")
    cfg = replace(
        _native_bf16_config(hf_config),
        low_precision_mode=mode,
        use_flashinfer_grouped_experts=True,
        prepack_frozen_weights=True,
    )
    cfg.num_layers = 3
    for i, layer in enumerate(RWKV7SModel(cfg, None).hf.model.layers):
        shared = layer.mlp.shared_experts
        dense = [getattr(layer.linear_attn, name) for name in ("r_proj", "k_proj", "v_proj", "o_proj")]
        for projection in (*dense, shared.up_proj, shared.down_proj):
            if mode == "nvfp4_mixed":
                assert isinstance(projection, modeling._TERwkv7sLinear) and projection.precision == "fp8"
            else:
                assert isinstance(projection, _FlashInferNVFP4Linear)
        experts = layer.mlp.experts
        assert isinstance(experts, _FlashInferNVFP4Experts)
        expected = "fp8" if mode == "nvfp4_mixed" and i != 1 else mode
        assert experts.up_precision == experts.down_precision == expected


@pytest.mark.parametrize("strategy", ["all", "selective", "none"])
def test_checkpoint_strategy(hf_config, strategy):
    cfg = replace(
        _native_bf16_config(hf_config),
        checkpoint_layers=True,
        checkpoint_strategy=strategy,
        wkv_checkpoint_interval=32,
    )
    model = RWKV7SModel(cfg, None)
    assert model.hf.is_gradient_checkpointing == (strategy == "all")
    for layer in model.hf.model.layers:
        assert (getattr(layer.mlp.forward, "func", None) is checkpoint) == (strategy == "selective")
        assert getattr(layer.linear_attn.forward, "func", None) is not checkpoint
    hidden = torch.zeros(1, 3, hf_config.hidden_size, dtype=torch.bfloat16)
    with (
        patch("transformers.integrations.flash_rwkv2.load_flash_rwkv2") as load,
        patch.object(model.hf.model, "forward", return_value=SimpleNamespace(last_hidden_state=hidden)),
        patch.object(model.hf, "_project_lm_head", return_value=torch.zeros(1, 3, hf_config.vocab_size)),
    ):
        model(torch.ones(1, 3, dtype=torch.long))
        if strategy != "all":
            load.return_value.tmix_wkv7_checkpoint_interval.assert_called_once_with(32)
            load.return_value.tmix_wkv7_suppress_boundary_save.assert_not_called()


def test_wkv_checkpoint_contexts():
    with patch("transformers.integrations.flash_rwkv2.load_flash_rwkv2") as load:
        flash = load.return_value
        forward, replay = _checkpoint_contexts(64)
        with forward:
            assert not modeling._RECOMPUTING.get()
        with replay:
            assert modeling._RECOMPUTING.get()
        assert not modeling._RECOMPUTING.get()
        assert flash.tmix_wkv7_suppress_boundary_save.call_args_list == [call(True), call(False)]
        assert flash.tmix_wkv7_checkpoint_interval.call_args_list == [call(64), call(64)]
        load.return_value = SimpleNamespace()
        with _checkpoint_contexts(128)[1]:
            assert modeling._RECOMPUTING.get()


def test_bf16_expert_gradients_and_export(hf_config: Rwkv7sConfig) -> None:
    from megatron.bridge.training.model_load_save import temporary_distributed_context

    torch.manual_seed(701)
    bridge = AutoBridge.from_hf_config(hf_config)
    model = RWKV7SModel(replace(_native_bf16_config(hf_config), expert_weight_only=True), None)
    bank = model.hf.model.layers[0].mlp.experts
    optimizer = torch.optim.AdamW(bank.parameters(), lr=0.01)
    ids = torch.tensor([0, 0, 2, 2, 3])
    x = torch.randn(len(ids), hf_config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    with temporary_distributed_context():
        for step in range(3):
            with torch.no_grad():
                exported = dict(bridge.export_hf_weights([model], show_progress=False))
            up, down = (
                exported[f"model.layers.0.mlp.experts.{name}_proj"].detach().clone().requires_grad_()
                for name in ("up", "down")
            )
            # Independent BF16 projections and their full weight gradients, including an empty expert.
            ref_x = x.detach().requires_grad_()
            rows = []
            for i in range(hf_config.num_experts):
                hidden = F.linear(ref_x[ids == i].float(), up[i].float()).bfloat16()
                activated = hidden.float().relu().square().bfloat16()
                rows.append(F.linear(activated.float(), down[i].float()).bfloat16())
            reference = torch.cat(rows)
            actual = checkpoint(bank._run_local, x, ids, use_reentrant=False)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            if step == 0:
                initial = actual.detach()
            else:
                assert not torch.equal(initial, actual)
            if step == 2:
                break
            dx, du, dd = torch.autograd.grad(reference, (ref_x, up, down), dy)
            actual.backward(dy)
            torch.testing.assert_close(x.grad, dx, rtol=0, atol=0)
            torch.testing.assert_close((bank.up_proj.grad, bank.down_proj.grad), (du, dd), rtol=0, atol=0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            x.grad = None
            model.update_router_bias()
            assert not bank._weight_only_cache


@pytest.mark.parametrize(
    ("precision", "use_nora", "alpha"),
    [("bf16", False, 12), ("bf16", True, 10), ("fp8", False, 8), ("fp8", True, 16)],
)
def test_weight_only_expert_update(
    hf_config: Rwkv7sConfig, monkeypatch: pytest.MonkeyPatch, use_nora: bool, precision: str, alpha: int
) -> None:
    from megatron.bridge.training.model_load_save import temporary_distributed_context

    torch.manual_seed(413)
    model = RWKV7SModel(
        replace(_native_bf16_config(hf_config), low_precision_mode=precision, expert_weight_only=True), None
    )
    RWKV7SLoRA(dim=4, expert_dim=8, expert_alpha=alpha, use_nora=use_nora)(model)
    bank = model.hf.model.layers[0].mlp.experts
    _fill_lora_b(bank)
    optimizer = torch.optim.AdamW(bank.parameters(), lr=0.01)
    ids = torch.tensor([0, 0, 2, 3])
    x = torch.randn(ids.numel(), hf_config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    monkeypatch.setattr(modeling, "_sm120", lambda device: True)
    monkeypatch.setattr(modeling, "triton", True)

    def project(rows: torch.Tensor, name: str) -> torch.Tensor:
        weight = getattr(bank, f"{name}_proj")
        adapter = getattr(bank, f"{name}_lora")
        scale = torch.ones(len(weight))
        if precision == "fp8":
            scale = weight.float().abs().amax(dim=(1, 2)) / 448
            weight = (weight.float() / scale[:, None, None]).to(torch.float8_e4m3fn)
        a = adapter.effective_a().bfloat16()
        outputs = []
        for i, w in enumerate(weight):
            xi = rows[ids == i]
            high = xi.bfloat16()
            # The down base consumes high+low, with one FP32 dX through ReLU².
            base = F.linear(xi.float() if name == "down" else high.float(), w.float()) * scale[i]
            if name == "down":
                low = (xi - high).detach().bfloat16()
                split = F.linear(high.float(), w.float()) * scale[i] + F.linear(low.float(), w.float()) * scale[i]
                base = split.detach() + (base - base.detach())
            h = F.linear(xi.bfloat16().float(), a[i].float()).bfloat16()
            residual = F.linear(h.float(), adapter.lora_B[i].float()) * adapter.scaling
            outputs.append(base + residual)
        return torch.cat(outputs)

    up = project(x, "up")
    # Both backward GEMMs consume BF16 dY, while the forward stays FP32.
    up.register_hook(lambda grad: grad.bfloat16().float())
    hidden = up.relu().square()
    expected = project(hidden, "down")
    params = (x, *bank.up_lora.parameters(), *bank.down_lora.parameters())
    dy = torch.randn_like(expected, dtype=torch.bfloat16).float()
    grads = torch.autograd.grad(expected, params, dy)
    with (
        patch.object(modeling, "_quantize_expert_fp8", wraps=modeling._quantize_expert_fp8) as pack,
        patch("megatron.bridge.peft.rwkv7._grouped_lora_wgrad", wraps=_grouped_lora_wgrad) as wgrad,
    ):
        with torch.inference_mode():
            original = bank._run_local(x, ids)
        torch.testing.assert_close(original, expected, rtol=0, atol=0)
        trained = checkpoint(bank._run_local, x, ids, use_reentrant=False)
        torch.testing.assert_close(trained, original, rtol=0, atol=0)
        trained.backward(dy)
        torch.testing.assert_close(tuple(p.grad for p in params), grads, rtol=0, atol=0)
        # Only the four low-rank factors need weight gradients, even during checkpoint replay.
        shapes = [(grad.size(1), inp.size(1)) for (grad, inp, _), _ in wgrad.call_args_list]
        assert sorted(shapes) == sorted(p.shape[1:] for p in params[1:])
        optimizer.step()
        model.update_router_bias()
        with torch.no_grad(), temporary_distributed_context():
            updated = bank._run_local(x, ids)
            assert not torch.equal(original, updated)
            bridge = AutoBridge.from_hf_config(hf_config)
            exported = dict(bridge.export_hf_weights([model], show_progress=False))
            # MCore updates a flat buffer without bumping individual parameter versions.
            saved_b = bank.down_lora.lora_B.clone()
            bank.down_lora.lora_B.data.zero_()
            model.update_router_bias(apply_update=True)
            assert not torch.equal(updated, bank._run_local(x, ids))
            bank.down_lora.disable_adapter_layers()
            disabled = bank._run_local(x, ids)
            bank.down_lora.load_state_dict({"lora_B": saved_b}, strict=False)
            torch.testing.assert_close(bank._run_local(x, ids), disabled, rtol=0, atol=0)
            bank.down_lora.enable_adapter_layers()
            saved_up = bank.up_lora.lora_B.clone()
            bank.up_lora.lora_B.zero_()
            zero_up = bank._run_local(x, ids)
            bank.up_lora.lora_B.copy_(saved_up)
            bank.up_lora.disable_adapter_layers()
            torch.testing.assert_close(bank._run_local(x, ids), zero_up, rtol=0, atol=0)
            bank.up_lora.enable_adapter_layers()
            torch.testing.assert_close(bank._run_local(x, ids), updated, rtol=0, atol=0)
            assert pack.call_count == (2 if precision == "fp8" else 0)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                model.merge_lora()
            for name in ("up_proj", "down_proj"):
                merged = exported[f"model.layers.0.mlp.experts.{name}"]
                torch.testing.assert_close(getattr(bank, name), merged, rtol=0, atol=0)


@pytest.mark.parametrize("train", ["x", "xa", "ab", "b"])
def test_weight_only_grouped_lora_frozen_inputs(train: str) -> None:
    torch.manual_seed(73)
    adapter = _RWKV7SGroupedLoRA(1, in_features=16, out_features=32, dim=8, alpha=12, use_nora=False)
    _fill_lora_b(adapter)
    x = torch.randn(5, 16, dtype=torch.bfloat16, requires_grad="x" in train)
    a = adapter.lora_A.requires_grad_("a" in train)
    b = adapter.lora_B.requires_grad_("b" in train)
    h = F.linear(x.float(), a[0].float()).bfloat16()
    expected = F.linear(h.float(), b[0].float()) * adapter.scaling
    dy = torch.randn_like(expected, dtype=torch.bfloat16)
    params = tuple(p for p in (x, a, b) if p.requires_grad)
    grads = torch.autograd.grad(expected, params, dy)
    actual = adapter._forward_grouped(x, torch.tensor([0, len(x)], dtype=torch.int32), out_dtype=torch.float32)
    saved = [t.shape for t in actual.grad_fn.saved_tensors if t is not None]
    assert (x.shape in saved) == a.requires_grad
    assert (h.shape in saved) == b.requires_grad
    with (
        patch("megatron.bridge.peft.rwkv7._grouped_bf16", wraps=_grouped_bf16) as mm,
        patch("megatron.bridge.peft.rwkv7._grouped_lora_wgrad", wraps=_grouped_lora_wgrad) as wgrad,
    ):
        actual.backward(dy)
    assert mm.call_count == int("x" in train or "a" in train) + int("x" in train)
    assert wgrad.call_count == int("a" in train) + int("b" in train)
    torch.testing.assert_close(tuple(p.grad for p in params), grads, rtol=0, atol=0)


def test_nvfp4_cache_lifecycle(hf_config):
    cfg = replace(
        _native_bf16_config(hf_config),
        low_precision_mode="nvfp4_all",
        use_flashinfer_grouped_experts=True,
        prepack_frozen_weights=True,
    )
    model = RWKV7SModel(cfg, None)
    block = model.hf.model.layers[0]
    dense, experts = block.linear_attn.r_proj, block.mlp.experts
    assert isinstance(dense, _FlashInferNVFP4Linear)
    assert isinstance(experts, _FlashInferNVFP4Experts)
    with (
        patch.object(dense, "refresh_nvfp4_cache", wraps=dense.refresh_nvfp4_cache) as refresh_dense,
        patch.object(experts, "refresh_nvfp4_cache", wraps=experts.refresh_nvfp4_cache) as refresh_experts,
    ):
        RWKV7SLoRA(dim=4, expert_dim=4)(model)
        refresh_dense.assert_called_once()
        refresh_experts.assert_called_once()
        assert not dense.weight.requires_grad and not experts.up_proj.requires_grad
        model.load_state_dict(model.state_dict())
        assert refresh_dense.call_count == refresh_experts.call_count == 2
        _fill_lora_b(model)
        expected = (experts.up_proj.float() + experts.up_lora.delta_weight()).bfloat16()
        _, stats = merge_and_reset_lora_adapters(model, stochastic_rounding=False)
        assert refresh_dense.call_count == 3
        assert refresh_experts.call_args_list[-2:] == [call("up"), call("down")]
        assert stats["dense_delta_rel_l2"] > 0 and stats["expert_delta_max_abs"] > 0
        torch.testing.assert_close(experts.up_proj, expected, rtol=0, atol=0)
        assert not experts.up_lora.lora_B.count_nonzero()
        x = torch.randn(3, dense.in_features, dtype=torch.bfloat16)
        torch.testing.assert_close(dense(x), F.linear(x, dense.weight))


def test_low_precision_config_validation(hf_config):
    cfg = RWKV7SBridge().hf_config_to_model_config(hf_config)
    assert cfg.low_precision_mode == "nvfp4_mixed"
    assert cfg.use_te_projections and cfg.low_precision_edge_layers == 1
    bf16_cfg = RWKV7SModelConfig(
        hf_config=cfg.hf_config, transformer=cfg.transformer, vocab_size=cfg.vocab_size, low_precision_mode="bf16"
    )
    assert bf16_cfg.low_precision_mode == "bf16" and bf16_cfg.use_te_projections
    assert not replace(bf16_cfg, use_te_projections=False).use_te_projections
    assert replace(cfg, use_te_projections=False).use_te_projections
    cfg.low_precision_mode = "invalid"
    with pytest.raises(ValueError, match="low_precision_mode"):
        RWKV7SModel(cfg, pg_collection=None)


@pytest.mark.parametrize(
    ("mode", "use_te", "override", "expected"),
    [
        ("bf16", False, None, False),
        ("bf16", True, None, False),
        ("fp8", True, None, True),
        ("nvfp4_mixed", True, None, True),
        ("fp8", True, False, False),
        ("bf16", False, True, True),
    ],
)
def test_fp8_wire_config_resolution(hf_config, mode, use_te, override, expected):
    cfg = replace(
        _native_bf16_config(hf_config), low_precision_mode=mode, use_te_projections=use_te, ep_all_to_all_fp8=override
    )
    assert cfg.resolved_ep_all_to_all_fp8() is expected
    restored = RWKV7SModelConfig.from_dict(cfg.as_dict())
    assert restored.ep_all_to_all_fp8 is override
    assert restored.resolved_ep_all_to_all_fp8() is expected


def test_ep_optimization_config_resolution(hf_config):
    config = _native_bf16_config(hf_config)
    assert config.ep_overlap_chunks == 1
    assert config.ep_all_to_all_fp8_combine is None
    assert config.resolved_ep_all_to_all_fp8_combine() is False
    for ep_size in (1, 2, 4, 8, 16):
        assert config.resolved_ep_hierarchical_group_size(ep_size) is None

    low_prec = replace(config, low_precision_mode="nvfp4_mixed", use_te_projections=True)
    assert low_prec.resolved_ep_all_to_all_fp8() is True
    assert low_prec.resolved_ep_all_to_all_fp8_combine() is True
    assert replace(low_prec, ep_all_to_all_fp8_combine=False).resolved_ep_all_to_all_fp8_combine() is False

    config = replace(config, ep_all_to_all_fp8_combine=True, ep_hierarchical_group_size=2, ep_overlap_chunks=2)
    restored = RWKV7SModelConfig.from_dict(config.as_dict())
    assert restored.resolved_ep_all_to_all_fp8_combine() is True
    assert restored.resolved_ep_hierarchical_group_size(4) == 2
    assert restored.ep_overlap_chunks == 2
    for ep_size in (1, 2, 3, 5):
        with pytest.raises(ValueError, match="ep_hierarchical_group_size"):
            restored.resolved_ep_hierarchical_group_size(ep_size)


def test_router_bias_update_math(hf_config):
    cfg = _native_bf16_config(hf_config)
    cfg.router_bias_update_rate = 0.01
    model = RWKV7SModel(cfg, Mock()).train()
    gate0 = model.hf.model.layers[0].mlp.gate
    with torch.no_grad():
        gate0.weight.zero_()
        gate0.weight[0, 0] = 5.0
        gate0.weight[1, 0] = 4.0
        gate0.weight[2, 0] = -5.0
        gate0.weight[3, 0] = -6.0
    x = torch.ones((4, hf_config.hidden_size), dtype=torch.bfloat16)

    # Skipped optimizer step clears accumulated counts without mutating bias.
    gate0(x)
    model.update_router_bias(apply_update=False)
    assert model._router_expert_counts[0] is None
    assert gate0.e_score_correction_bias.abs().sum() == 0

    gate0(x)
    torch.testing.assert_close(model._router_expert_counts[0], torch.tensor([4.0, 4.0, 0.0, 0.0]))
    model.update_router_bias()
    torch.testing.assert_close(
        gate0.e_score_correction_bias, torch.tensor([-0.01, -0.01, 0.01, 0.01], dtype=torch.float32)
    )
    assert gate0.e_score_correction_bias.dtype == torch.float32
    assert model._router_expert_counts[0] is None


@pytest.mark.parametrize(
    ("mode", "profile", "export"),
    [
        ("scratch", "pro6000x8", True),
        ("full", "pro6000x8", False),
        ("lora", "generic", False),
        ("nora", "pro6000x8", True),
    ],
)
def test_training_entry_profiles_and_callbacks(hf_config, tmp_path, monkeypatch, mode, profile, export):
    cfg_src = _rwkv7s_34_6b_config(context_length=32768) if profile == "pro6000x8" else hf_config
    entry = Path(__file__).resolve().parents[3] / "examples/models/rwkv7s/train.py"
    config = tmp_path / "config.json"
    cfg_src.to_json_file(config)
    argv = [str(entry), "--config", str(config), "--output", str(tmp_path), "--mock", "--profile", profile]
    if profile == "pro6000x8":
        argv.extend(["--seq-length", "32768"])
    if mode != "scratch":
        argv.extend(["--base", "initial-checkpoint"])
    if mode == "full":
        argv.append("--full-parameter")
    if mode == "lora":
        argv.extend(["--lora-dim", "8"])
    if mode == "nora":
        argv.extend(["--lora-rank", "8"])
        argv.append("--nora")
    if export:
        argv.extend(["--export-hf", str(tmp_path / "hf-export")])

    monkeypatch.syspath_prepend(str(entry.parent))
    monkeypatch.setattr(sys, "argv", argv)
    with (
        patch("megatron.bridge.training.pretrain.pretrain") as pretrain,
        patch("megatron.bridge.training.finetune.finetune") as finetune,
    ):
        runpy.run_path(str(entry), run_name="__main__")
    call = (pretrain if mode == "scratch" else finetune).call_args
    cfg = call.args[0]
    callbacks = call.kwargs["callbacks"] or []
    if profile == "pro6000x8" and mode in {"scratch", "full"}:
        assert any(isinstance(cb, RWKV7SRouterBiasCallback) for cb in callbacks)
        assert cfg.model.expert_model_parallel_size == 8
        assert not cfg.dist.use_megatron_fsdp and not cfg.ddp.use_megatron_fsdp
        assert cfg.model.infctx_chunk_size == 2048 and cfg.model.checkpoint_infctx
    if export:
        assert any(getattr(cb, "output", None) == tmp_path / "hf-export" for cb in callbacks)
    assert cfg.model.bf16 and cfg.model.resolved_hf_config()["wkv_mode"] == "fp32io16"
    assert cfg.model.low_precision_mode == "nvfp4_mixed"
    assert cfg.model.use_te_projections and cfg.model.low_precision_edge_layers == 1
    if mode in {"lora", "nora"}:
        assert isinstance(cfg.peft, RWKV7SLoRA)
        assert cfg.peft.dim == cfg.peft.alpha == 8
        assert cfg.peft.use_nora == (mode == "nora")
    else:
        assert cfg.peft is None


@pytest.mark.parametrize(
    ("options", "expected_mode", "expected_te", "error"),
    [
        ([], "nvfp4_mixed", True, None),
        (["--no-use-te-projections"], "bf16", False, None),
        (["--low-precision-mode", "bf16"], "bf16", False, None),
        (["--low-precision-mode", "bf16", "--use-te-projections"], "bf16", True, None),
        (["--no-use-te-projections", "--low-precision-mode", "fp8"], None, None, "--no-use-te-projections"),
        (["--no-use-te-projections", "--low-precision-mode", "nvfp4_mixed"], None, None, "--no-use-te-projections"),
        (["--base", "checkpoint", "--use-te-projections"], "nvfp4_mixed", True, None),
        (["--base", "checkpoint", "--low-precision-mode", "fp8"], "fp8", True, None),
    ],
)
def test_training_entry_precision(
    hf_config, tmp_path, monkeypatch, capsys, options, expected_mode, expected_te, error
):
    entry = Path(__file__).resolve().parents[3] / "examples/models/rwkv7s/train.py"
    config = tmp_path / "config.json"
    hf_config.to_json_file(config)
    argv = [str(entry), "--config", str(config), "--output", str(tmp_path), "--mock", "--profile", "generic"]
    monkeypatch.setattr(sys, "argv", argv + options)
    with (
        patch("megatron.bridge.training.pretrain.pretrain") as pretrain,
        patch("megatron.bridge.training.finetune.finetune") as finetune,
    ):
        if error is None:
            runpy.run_path(str(entry), run_name="__main__")
            model = (finetune if "--base" in options else pretrain).call_args.args[0].model
            assert model.low_precision_mode == expected_mode
            assert model.use_te_projections is expected_te
            assert model.low_precision_edge_layers == (1 if expected_mode == "nvfp4_mixed" else 0)
        else:
            with pytest.raises(SystemExit) as exit_info:
                runpy.run_path(str(entry), run_name="__main__")
            assert exit_info.value.code == 2
            assert error in capsys.readouterr().err
            pretrain.assert_not_called()


def test_recipe_fsdp_and_te_projection_contracts(hf_config):
    fsdp_cfg = rwkv7s_pretrain_config(hf_config, use_megatron_fsdp=True)
    assert fsdp_cfg.dist.use_megatron_fsdp and fsdp_cfg.ddp.use_megatron_fsdp
    assert fsdp_cfg.optimizer.use_distributed_optimizer and fsdp_cfg.ddp.use_distributed_optimizer

    config_34_6b = _rwkv7s_34_6b_config()
    cfg = rwkv7s_8gpu_pro6000_config(config_34_6b, pretrained_checkpoint="rwkv7s-g1m-34.6b-a3.8b")
    assert cfg.model.expert_model_parallel_size == 8 and cfg.model.use_te_projections
    assert not cfg.dist.use_megatron_fsdp and not cfg.ddp.use_megatron_fsdp
    assert cfg.optimizer.use_distributed_optimizer and cfg.ddp.use_distributed_optimizer
    assert cfg.model.router_bias_update_rate == pytest.approx(1e-3)
    assert rwkv7s_8gpu_pro6000_config(config_34_6b, expert_model_parallel_size=4).model.expert_model_parallel_size == 4
    assert rwkv7s_8gpu_pro6000_config(config_34_6b, expert_model_parallel_size=1).dist.use_megatron_fsdp
    for num_experts in (28, 66):
        config_34_6b.num_experts = num_experts
        assert rwkv7s_8gpu_pro6000_config(config_34_6b).model.expert_model_parallel_size == 1


def test_recipe_precision_defaults(hf_config):
    adapter = RWKV7SLoRA(dim=8, alpha=8)
    for recipe, config in ((rwkv7s_pretrain_config, hf_config), (rwkv7s_8gpu_pro6000_config, _rwkv7s_34_6b_config())):
        model = recipe(config).model
        assert model.low_precision_mode == "nvfp4_mixed"
        assert model.use_te_projections and model.low_precision_edge_layers == 1

        model = recipe(config, low_precision_mode="bf16").model
        assert model.low_precision_mode == "bf16" and not model.use_te_projections
        assert model.low_precision_edge_layers == 0
        no_te = recipe(config, use_te_projections=False).model
        assert no_te.low_precision_mode == "bf16" and not no_te.use_te_projections
        assert no_te.low_precision_edge_layers == 0
        assert recipe(config, low_precision_mode="bf16", use_te_projections=True).model.use_te_projections

        peft_cfg = recipe(config, peft=adapter)
        assert peft_cfg.peft is adapter
        assert peft_cfg.model.low_precision_mode == "nvfp4_mixed"
        assert peft_cfg.model.use_te_projections and peft_cfg.model.low_precision_edge_layers == 1

    peft_cfg = rwkv7s_peft_config(hf_config, pretrained_checkpoint="checkpoint", dim=8, alpha=8)
    assert isinstance(peft_cfg.peft, RWKV7SLoRA)
    assert peft_cfg.model.low_precision_mode == "nvfp4_mixed"
    assert peft_cfg.model.use_te_projections and peft_cfg.model.low_precision_edge_layers == 1


@pytest.mark.parametrize("mode", ["fp8", "nvfp4_mixed"])
def test_recipe_low_precision_wiring(hf_config, mode):
    for recipe, config in ((rwkv7s_pretrain_config, hf_config), (rwkv7s_8gpu_pro6000_config, _rwkv7s_34_6b_config())):
        cfg = recipe(config, low_precision_mode=mode, low_precision_edge_layers=1)
        assert cfg.model.low_precision_mode == mode
        assert cfg.model.use_te_projections and cfg.model.low_precision_edge_layers == 1
        assert RWKV7SModelConfig.from_dict(cfg.model.as_dict()).low_precision_mode == mode
        with pytest.raises(ValueError, match="use_te_projections"):
            recipe(config, low_precision_mode=mode, use_te_projections=False)
        peft = recipe(config, low_precision_mode=mode, peft=RWKV7SLoRA(dim=8, alpha=8))
        assert peft.model.low_precision_mode == mode and peft.model.use_te_projections
