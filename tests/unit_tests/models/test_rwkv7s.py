# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RWKV-7S construction, strict FP32 preservation, conversion, SSO partition, and LoRA contracts."""

import json
import runpy
import sys
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


pytest.importorskip("transformers.models.rwkv7s", reason="Requires transformers-rwkv RWKV-7S")

from megatron.core.transformer.module import Float16Module
from transformers import Rwkv7sConfig, Rwkv7sForCausalLM

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.utils import persistent_buffers
from megatron.bridge.models.rwkv7s import RWKV7SBridge, RWKV7SModel, RWKV7SModelBuilder, RWKV7SModelConfig
from megatron.bridge.models.rwkv7s.modeling_rwkv7s import (
    _checkpoint_contexts,
    _CombineAllToAll,
    _DispatchAllToAll,
    _NativeRwkv7sExperts,
    _pack_fp8_rows,
    _unpack_fp8_rows,
)
from megatron.bridge.peft.rwkv7 import RWKV7SLoRA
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
    cfg = replace(_native_bf16_config(hf_config), use_te_projections=use_te, ep_all_to_all_fp8=True)
    cfg.use_cpu_initialization = True
    cfg.expert_model_parallel_size = 2
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    ep = Mock(spec=torch.distributed.ProcessGroup)
    ep.size.return_value = 2
    ep.rank.return_value = 1
    model = RWKV7SModelBuilder(cfg).build_model(Mock(ep=ep))
    routed_params = {name: param for name, param in model.named_parameters() if ".mlp.experts." in name}
    assert len(routed_params) == hf_config.num_hidden_layers * (4 if use_te else 2)
    assert all(not param.allreduce and rwkv7s_sso_param_group(name) == "sso" for name, param in routed_params.items())
    for layer in model.hf.model.layers:
        experts = layer.mlp.experts
        assert experts.local_num_experts == 2
        assert experts.ep_all_to_all_fp8
        assert getattr(layer.mlp.gate.weight, "allreduce", True)
        assert getattr(layer.mlp.shared_experts.up_proj.weight, "allreduce", True)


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


def _check_fp8_collectives(rank, group):
    # Rank 0 sends two rows to rank 1. The reverse leg has an empty sender.
    send, recv = ([0, 2], [0, 0]) if rank == 0 else ([0, 0], [2, 0])
    rows = (torch.arange(258, dtype=torch.bfloat16).reshape(2, 129) / 256).transpose(0, 1).contiguous().T
    weights = torch.tensor([0.25, 0.75])
    x = rows[: sum(send)].requires_grad_()
    w = weights[: sum(send)].requires_grad_()
    with patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as a2a:
        received, received_weights = _DispatchAllToAll.apply(x, w, send, recv, send, recv, group, True, None)
        (received.float().sum() + received_weights.square().sum()).backward()
    assert [call.args[1].dtype for call in a2a.call_args_list] == [
        torch.float32,
        torch.uint8,
        torch.bfloat16,
        torch.float32,
    ]
    assert a2a.call_args_list[1].args[1].shape == (sum(send), 133)
    torch.testing.assert_close(received, rows[: sum(recv)], rtol=0.07, atol=0.001)
    torch.testing.assert_close(received_weights, weights[: sum(recv)], rtol=0, atol=0)
    torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0, atol=0)
    torch.testing.assert_close(w.grad, 2 * w, rtol=0, atol=0)

    y = received.detach().requires_grad_()
    with patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as a2a:
        returned = _CombineAllToAll.apply(y, recv, send, group, True)
        returned.backward(rows[: sum(send)])
    assert [call.args[1].dtype for call in a2a.call_args_list] == [torch.bfloat16, torch.uint8]
    expected = _unpack_fp8_rows(_pack_fp8_rows(rows), 129, rows.dtype)
    torch.testing.assert_close(returned, expected[: sum(send)], rtol=0, atol=0)
    torch.testing.assert_close(y.grad, expected[: sum(recv)], rtol=0, atol=0)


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
        results = []
        for forward in (reference_forward, parallel_mlp):
            parallel.zero_grad()
            parallel.update_router_bias(apply_update=False)
            inputs = [t.detach().requires_grad_() for t in (hidden, shift, residual)]
            out, state = checkpoint(
                forward,
                *inputs,
                use_reentrant=False,
                context_fn=_checkpoint_contexts,
                input_ids=ids,
                rosa_tokens=ids.flatten(),
                cu_seq_lens_q=cu_seqlens,
            )
            forward_counts = parallel._router_expert_counts[0].clone()
            (out.float().sum() + state.float().sum()).backward()
            torch.testing.assert_close(parallel._router_expert_counts[0], forward_counts, rtol=0, atol=0)
            grads = {name: param.grad.clone() for name, param in trainable.items()}
            assert all(grad.count_nonzero() for grad in grads.values())
            results.append((out, state, [t.grad for t in inputs], grads, forward_counts))
        torch.testing.assert_close(results[0], results[1], rtol=0.016, atol=0.001)


def _rwkv7s_ep_worker(rank, rendezvous, hf_config):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        group = dist.group.WORLD
        _check_expert_parallel_dispatch(rank, group, hf_config)
        _check_fp8_collectives(rank, group)
        _check_ep_feed_forward(group, hf_config)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo for CPU expert parallelism")
def test_expert_parallel_collectives_and_feed_forward(hf_config, tmp_path):
    mp.spawn(_rwkv7s_ep_worker, args=(f"file://{tmp_path / 'ep_rendezvous'}", hf_config), nprocs=2)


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


@pytest.mark.parametrize("use_nora", [False, True])
def test_native_adapter_export(hf_config, tmp_path, use_nora):
    from safetensors.torch import load_file

    bridge = AutoBridge.from_hf_config(hf_config)
    model = RWKV7SModel(_native_bf16_config(hf_config), Mock())
    peft = RWKV7SLoRA(dim=4, alpha=8, use_nora=use_nora)
    peft(model)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name:
                parameter.normal_(std=0.1)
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
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_B." in name:
                parameter.normal_(std=0.1)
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
    with pytest.raises(ValueError, match="low_precision_mode"):
        replace(cfg, low_precision_mode="fp4")
    with pytest.raises(ValueError, match="low_precision_edge_layers"):
        replace(cfg, low_precision_edge_layers=-1)
    with pytest.raises(ValueError, match="ep_all_to_all_fp8"):
        replace(cfg, ep_all_to_all_fp8=1)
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
