# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU RWKV-7S forward/backward parity, T0 TE projections, infctx ROSA, and roundtrip checks."""

import json
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F


pytest.importorskip("transformers.models.rwkv7s", reason="Requires transformers-rwkv RWKV-7S")

from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked
from transformers import Rwkv7sConfig, Rwkv7sForCausalLM
from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sExperts

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.utils import persistent_buffers
from megatron.bridge.models.rwkv7s import RWKV7SBridge, RWKV7SModel, RWKV7SModelConfig
from megatron.bridge.models.rwkv7s.modeling_rwkv7s import _mark_rwkv7s_fp32_tensors, _TERwkv7sExperts
from megatron.bridge.peft.rwkv7 import RWKV7SLoRA
from megatron.bridge.training.losses import masked_next_token_loss


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA and FlashRWKV2")


def _tiny_rwkv7s_config(*, two_round: bool = False) -> Rwkv7sConfig:
    return Rwkv7sConfig(
        hidden_size=128,
        num_hidden_layers=4 if two_round else 2,
        vocab_size=256,
        context_length=64,
        head_size=64,
        loop_layer_index_start=1 if two_round else 0,
        loop_layer_index_end=3 if two_round else 0,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        routed_scaling_factor=2.0,
        norm_topk_prob=True,
        deep_embed_dim=8,
        rosa_dim=16,
        architectures=["Rwkv7sForCausalLM"],
    )


def _native_bf16_config(hf_config: Rwkv7sConfig) -> RWKV7SModelConfig:
    return replace(
        RWKV7SBridge().hf_config_to_model_config(hf_config), low_precision_mode="bf16", use_te_projections=False
    )


def _reference_from_state(config: Rwkv7sConfig, state_dict: dict[str, torch.Tensor]) -> Rwkv7sForCausalLM:
    reference = Rwkv7sForCausalLM(config).cuda()
    _mark_rwkv7s_fp32_tensors(reference)
    convert_module_to_dtype_except_fp32_marked(reference, torch.bfloat16)
    reference.load_state_dict(state_dict)
    return reference


def _perturb_zero_init_weights(model: RWKV7SModel, *, loop_gate_value: float | None = None) -> None:
    with torch.no_grad():
        if loop_gate_value is not None:
            model.hf.model.loop_gate.fill_(loop_gate_value)
        for layer in model.hf.model.layers:
            layer.linear_attn.o_proj.weight.normal_(std=0.02)
            layer.mlp.shared_experts.down_proj.weight.normal_(std=0.02)
            layer.mlp.s2.normal_(std=0.02)
            layer.mlp.rosa_proj.weight.normal_(std=0.02)


@pytest.mark.parametrize("use_nora", [False, True])
def test_rwkv7s_native_adapter_export_after_optimizer_step(tmp_path, use_nora):
    from peft import PeftModel
    from safetensors.torch import load_file

    torch.manual_seed(2026)
    config = _tiny_rwkv7s_config()
    bridge = AutoBridge.from_hf_config(config)
    model = RWKV7SModel(_native_bf16_config(config), pg_collection=None).cuda().train()
    base_state = {name: parameter.detach().clone() for name, parameter in model.hf.state_dict().items()}
    peft = RWKV7SLoRA(dim=8, alpha=16, use_nora=use_nora)
    peft(model)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    tokens = torch.randint(config.vocab_size, (1, 64), device="cuda")
    labels = tokens.roll(-1, dims=1)
    loss = model(tokens, labels=labels).mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in trainable if parameter.grad is not None)
    optimizer.step()
    model.eval()
    with torch.no_grad():
        expected = model(tokens)

    bridge.save_hf_adapter([model], tmp_path, peft, show_progress=False)
    saved = load_file(tmp_path / "adapter_model.safetensors")
    assert len(saved) == 24
    adapter_config = json.loads((tmp_path / "adapter_config.json").read_text())

    restored = _reference_from_state(config, base_state).eval()
    if use_nora:
        RWKV7SLoRA(
            dim=adapter_config["r"],
            alpha=adapter_config["lora_alpha"],
            target_modules=adapter_config["target_modules"],
            use_nora=adapter_config["use_nora"],
        )(restored)
        missing, unexpected = restored.load_state_dict(
            {
                name.removeprefix("base_model.model.").replace(".weight", ".default.weight"): parameter
                for name, parameter in saved.items()
            },
            strict=False,
        )
        assert not unexpected and all("lora_" not in name for name in missing)
    else:
        restored = PeftModel.from_pretrained(restored, tmp_path, autocast_adapter_dtype=False)
    with torch.no_grad():
        actual = restored(tokens, use_cache=False).logits.float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))


@pytest.mark.parametrize(
    ("two_round", "use_nora", "checkpoint_strategy"),
    [
        (False, False, "none"),
        (True, True, "none"),
        (False, True, "layers"),
        (True, False, "tmix"),
    ],
)
def test_rwkv7s_parity_and_lora_step(two_round, use_nora, checkpoint_strategy):
    torch.manual_seed(2026)
    config = _tiny_rwkv7s_config(two_round=two_round)
    cfg = _native_bf16_config(config)
    cfg.checkpoint_layers = checkpoint_strategy == "layers"
    cfg.checkpoint_tmix = checkpoint_strategy == "tmix"
    model = RWKV7SModel(cfg, pg_collection=None).cuda().train()
    _perturb_zero_init_weights(model, loop_gate_value=0.25 if two_round else None)
    reference = _reference_from_state(config, model.hf.state_dict()).train()

    tokens = torch.randint(config.vocab_size, (1, 64), device="cuda")
    labels = tokens.roll(-1, dims=1)
    expected = reference(input_ids=tokens, use_cache=False).logits.float()
    torch.testing.assert_close(model(input_ids=tokens), expected, rtol=0, atol=0)

    peft = RWKV7SLoRA(dim=8, alpha=16, use_nora=use_nora)
    peft.target_modules.append("lm_head")
    peft(model)
    torch.testing.assert_close(model(input_ids=tokens), expected, rtol=0, atol=0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=1e-3)
    peft(reference)
    reference.load_state_dict(model.hf.state_dict())

    frozen_before = {
        name: param.detach().clone() for name, param in model.named_parameters() if not param.requires_grad
    }
    trainable = [param for param in model.parameters() if param.requires_grad]
    adapters_before = [param.detach().clone() for param in trainable]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    labels[:, -1] = -100
    mask = torch.ones_like(labels)
    mask[:, ::2] = 0
    mask[:, -1] = 0

    losses = model(input_ids=tokens, labels=labels, loss_mask=mask)
    reference_logits = reference(input_ids=tokens, use_cache=False).logits.float()
    expected_losses = F.cross_entropy(reference_logits.transpose(1, 2), labels, reduction="none")
    torch.testing.assert_close(losses, expected_losses, rtol=1e-5, atol=1e-5)
    assert losses[0, -1] == 0
    total, count, _ = masked_next_token_loss(mask, losses, check_for_nan_in_loss=False)
    assert count == mask.sum()
    (total / count).backward()
    expected_losses[mask.bool()].mean().backward()
    _assert_gradients_match(reference, model.hf)
    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in trainable)
    assert all(torch.isfinite(param.grad).all() for param in trainable if param.grad is not None)
    optimizer.step()
    assert any(not torch.equal(param, before) for param, before in zip(trainable, adapters_before, strict=True))
    for name, param in model.named_parameters():
        if name in frozen_before:
            torch.testing.assert_close(param, frozen_before[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("checkpoint_chunks", "batch_size", "checkpoint_layers"),
    [
        (False, 1, False),
        (True, 2, False),
        (True, 2, True),
    ],
)
def test_rwkv7s_state_passing_preserves_loss_and_gradients(checkpoint_chunks, batch_size, checkpoint_layers):
    torch.manual_seed(2026)
    config = _tiny_rwkv7s_config()
    cfg = _native_bf16_config(config)
    reference = RWKV7SModel(cfg, pg_collection=None).cuda().train()
    _perturb_zero_init_weights(reference)

    cfg.head_chunk_size = 8
    cfg.infctx_chunk_size = 16
    cfg.checkpoint_infctx = checkpoint_chunks
    cfg.checkpoint_layers = checkpoint_layers
    actual = RWKV7SModel(cfg, pg_collection=None).cuda().train()
    actual.load_state_dict(reference.state_dict())

    # Include repeating token spans across chunk boundaries to exercise cross-chunk ROSA.
    base = torch.randint(0, 16, (batch_size, 16), device="cuda")
    tokens = torch.cat([base, base], dim=1)
    labels = tokens.roll(-1, dims=1)
    labels[:, :: cfg.infctx_chunk_size] = -100

    reference_loss = reference(tokens, labels=labels)
    actual_loss = actual(tokens, labels=labels)
    torch.testing.assert_close(actual_loss, reference_loss, rtol=1e-4, atol=1e-4)
    reference_loss.mean().backward()
    actual_loss.mean().backward()
    _assert_gradients_match(reference, actual)


def test_rwkv7s_te_projections_t0_parity_and_backward():
    pytest.importorskip("transformer_engine.pytorch")
    torch.manual_seed(2026)
    config = _tiny_rwkv7s_config()
    base_cfg = _native_bf16_config(config)
    reference = RWKV7SModel(base_cfg, pg_collection=None).cuda().train()
    _perturb_zero_init_weights(reference)

    te_cfg = replace(base_cfg, use_te_projections=True)
    te_model = RWKV7SModel(te_cfg, pg_collection=None).cuda().train()
    te_model.load_state_dict(reference.state_dict())
    assert not te_model.hf.model._supports_fused_projections(training=True)

    tokens = torch.randint(config.vocab_size, (2, 32), device="cuda")
    labels = tokens.roll(-1, dims=1)
    ref_loss = reference(tokens, labels=labels)
    te_loss = te_model(tokens, labels=labels)
    torch.testing.assert_close(te_loss, ref_loss, rtol=1e-3, atol=1e-3)
    ref_loss.mean().backward()
    te_loss.mean().backward()
    _assert_gradients_match(reference, te_model, rel_tol=0.02, min_cosine=0.999)


def test_rwkv7s_te_experts_bf16_sparse_routing():
    pytest.importorskip("transformer_engine.pytorch")
    torch.manual_seed(2026)
    reference = Rwkv7sExperts(_tiny_rwkv7s_config()).cuda().bfloat16()
    with torch.no_grad():
        for weight in reference.parameters():
            weight.normal_(std=0.06)
    experts = _TERwkv7sExperts(reference, up_precision="bf16", down_precision="bf16", copy_weights=True)
    # Only experts 0 and 2 are used, with different and unaligned row counts.
    indices = torch.tensor([[0, 2], [0, 2], [2, 0], [2, 0], [2, 4]], device="cuda")
    hidden = torch.randn(5, reference.hidden_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weights = torch.rand(5, 2, device="cuda", requires_grad=True)
    te_hidden = hidden.detach().clone().requires_grad_()
    te_weights = weights.detach().clone().requires_grad_()
    expected = reference(hidden, indices, weights)
    actual = experts(te_hidden, indices, te_weights)
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.004)
    grad_output = torch.randn_like(expected)
    expected.backward(grad_output)
    actual.backward(grad_output)
    torch.testing.assert_close(te_hidden.grad, hidden.grad, rtol=0.02, atol=0.006)
    torch.testing.assert_close(te_weights.grad, weights.grad, rtol=0.02, atol=0.006)
    _assert_gradients_match(reference, experts, rel_tol=0.02, min_cosine=0.999)
    for layer in (experts.up_proj, experts.down_proj):
        assert not layer.weight1.grad.count_nonzero()
        assert not layer.weight3.grad.count_nonzero()
    empty_out = experts(te_hidden, torch.full_like(indices, reference.num_experts), te_weights)
    assert not empty_out.count_nonzero()


@pytest.mark.parametrize("mode", ["fp8", "nvfp4_mixed"])
def test_rwkv7s_te_low_precision_optimizer_and_hf_roundtrip(tmp_path, mode):
    te = pytest.importorskip("transformer_engine.pytorch")
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    from megatron.bridge.training.model_load_save import temporary_distributed_context

    if mode == "nvfp4_mixed" and not te.is_nvfp4_available():
        pytest.skip("Requires a GPU with TE NVFP4 support")
    if not te.is_fp8_available():
        pytest.skip("Requires a GPU with TE FP8 support")

    torch.manual_seed(2026)
    config = _tiny_rwkv7s_config(two_round=True)
    bridge = AutoBridge.from_hf_config(config)
    base = RWKV7SModel(_native_bf16_config(config), pg_collection=None).cuda()
    _perturb_zero_init_weights(base, loop_gate_value=0.125)
    with torch.no_grad():
        for layer in base.hf.model.layers:
            layer.mlp.experts.down_proj.normal_(std=0.02)
            layer.mlp.gate.e_score_correction_bias.copy_(torch.tensor([2, 2, 0, 0], device="cuda"))

    cfg = bridge.get_model_config()
    if mode == "fp8":
        cfg.low_precision_mode = mode
    assert cfg.low_precision_mode == mode
    assert cfg.use_te_projections and cfg.low_precision_edge_layers == 1
    cfg.checkpoint_layers = True
    model = RWKV7SModel(cfg, pg_collection=None).cuda().train()
    model.hf.load_state_dict(base.hf.state_dict())
    tokens = torch.randint(config.vocab_size, (1, 19), device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = model(tokens, labels=tokens.roll(-1, dims=1)).mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert not FP8GlobalStateManager.is_fp8_enabled()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.hf.model.embed_tokens.weight.grad.count_nonzero()
    assert model.hf.model.loop_gate.dtype == torch.float32
    for i, layer in enumerate(model.hf.model.layers):
        experts = layer.mlp.experts
        expect_nvfp4 = mode == "nvfp4_mixed" and 0 < i < config.num_hidden_layers - 1
        assert experts.up_proj.fp8_meta["recipe"].nvfp4() == expect_nvfp4
        fp8_projections = (
            layer.linear_attn.r_proj,
            layer.linear_attn.k_proj,
            layer.linear_attn.v_proj,
            layer.linear_attn.o_proj,
            layer.mlp.shared_experts.up_proj,
            layer.mlp.shared_experts.down_proj,
            experts.down_proj,
        )
        assert all(projection.fp8 and not projection.fp8_meta["recipe"].nvfp4() for projection in fp8_projections)
        for param in (
            *(projection.weight for projection in fp8_projections[:-1]),
            experts.up_proj.weight0,
            experts.down_proj.weight0,
            layer.mlp.gate.weight,
        ):
            assert param.grad.count_nonzero()
        assert not experts.up_proj.weight2.grad.count_nonzero()
        assert not experts.down_proj.weight2.grad.count_nonzero()
        assert layer.mlp.gate.weight.dtype == layer.mlp.gate.e_score_correction_bias.dtype == torch.float32

    optimizer.step()
    assert not torch.equal(model.hf.model.embed_tokens.weight, base.hf.model.embed_tokens.weight)
    assert not torch.equal(
        model.hf.model.layers[1].mlp.experts.up_proj.weight0, base.hf.model.layers[1].mlp.experts.up_proj[0]
    )

    with temporary_distributed_context():
        exported = dict(bridge.export_hf_weights([model], show_progress=False))
        base_state = base.hf.state_dict()
        assert exported.keys() == base_state.keys()
        for i, layer in enumerate(model.hf.model.layers):
            for name in ("up_proj", "down_proj"):
                key = f"model.layers.{i}.mlp.experts.{name}"
                grouped = getattr(layer.mlp.experts, name)
                assert exported[key].shape == base_state[key].shape
                assert torch.equal(exported[key], torch.stack(list(grouped.parameters())))
        bridge.save_hf_pretrained([model], tmp_path, show_progress=False)
        reloaded_hf = Rwkv7sForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16).cuda()
        reloaded = reloaded_hf.state_dict()
        assert reloaded.keys() == exported.keys()
        for key, tensor in exported.items():
            torch.testing.assert_close(reloaded[key], tensor, rtol=0, atol=0, msg=key)

        restored_bridge = AutoBridge.from_hf_pretrained(tmp_path)
        cfg.perform_initialization = False
        restored = RWKV7SModel(cfg, pg_collection=None).cuda()
        restored_bridge.load_hf_weights([restored])
        restored_export = dict(restored_bridge.export_hf_weights([restored], show_progress=False))
        assert restored_export.keys() == exported.keys()
        for key, tensor in exported.items():
            torch.testing.assert_close(restored_export[key], tensor, rtol=0, atol=0, msg=key)


def test_rwkv7s_router_bias_update_and_hf_roundtrip(tmp_path):
    from megatron.bridge.training.model_load_save import temporary_distributed_context

    torch.manual_seed(2026)
    config = _tiny_rwkv7s_config(two_round=True)
    bridge = AutoBridge.from_hf_config(config)
    cfg = _native_bf16_config(config)
    cfg.router_bias_update_rate = 1e-2
    model = RWKV7SModel(cfg, pg_collection=None).cuda().train()
    _perturb_zero_init_weights(model, loop_gate_value=0.125)

    tokens = torch.randint(config.vocab_size, (2, 32), device="cuda")
    labels = tokens.roll(-1, dims=1)
    loss = model(tokens, labels=labels).mean()
    loss.backward()
    model.update_router_bias()
    assert any(layer.mlp.gate.e_score_correction_bias.abs().sum() > 0 for layer in model.hf.model.layers)

    model.eval()
    with torch.no_grad():
        expected_logits = model(tokens)

    export_dir = tmp_path / "rwkv7s-export"
    with temporary_distributed_context():
        bridge.save_hf_pretrained([model], export_dir, show_progress=False)

    reloaded_hf = Rwkv7sForCausalLM.from_pretrained(export_dir, dtype=torch.bfloat16).cuda().eval()
    assert reloaded_hf.model.loop_gate.dtype == torch.float32
    for layer in reloaded_hf.model.layers:
        assert layer.mlp.gate.weight.dtype == torch.float32
        assert layer.mlp.gate.e_score_correction_bias.dtype == torch.float32

    expected_state = dict(list(model.hf.named_parameters()) + list(persistent_buffers(model.hf)))
    reloaded_state = dict(list(reloaded_hf.named_parameters()) + list(persistent_buffers(reloaded_hf)))
    assert reloaded_state.keys() == expected_state.keys()
    for name, tensor in expected_state.items():
        assert reloaded_state[name].dtype == tensor.dtype, name
        torch.testing.assert_close(reloaded_state[name], tensor, rtol=0, atol=0)

    with torch.no_grad():
        actual_logits = reloaded_hf(tokens, use_cache=False).logits.float()
    torch.testing.assert_close(actual_logits, expected_logits, rtol=0, atol=0)


def _assert_gradients_match(reference, actual, *, rel_tol: float = 0.01, min_cosine: float = 0.9999):
    actual_params = dict(actual.named_parameters())
    for name, param in reference.named_parameters():
        if name in actual_params:
            actual_grad = actual_params[name].grad
        else:
            projection = actual.get_submodule(name)
            actual_grad = torch.stack([weight.grad for weight in projection.parameters()])
        assert (actual_grad is None) == (param.grad is None), name
        if param.grad is None:
            continue
        expected, result = param.grad.float(), actual_grad.float()
        if not torch.count_nonzero(expected):
            torch.testing.assert_close(result, expected, rtol=0, atol=0, msg=name)
            continue
        relative_error = (result - expected).norm() / expected.norm()
        cosine = torch.nn.functional.cosine_similarity(result.flatten(), expected.flatten(), dim=0)
        assert relative_error < rel_tol, (name, relative_error.item())
        assert cosine >= min_cosine, (name, cosine.item())
