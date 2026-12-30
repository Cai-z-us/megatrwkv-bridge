# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU RWKV-7S forward/backward parity, T0 TE projections, infctx ROSA, and roundtrip checks."""

import json
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


pytest.importorskip("transformers.models.rwkv7s", reason="Requires transformers-rwkv RWKV-7S")

from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked
from transformers import Rwkv7sConfig, Rwkv7sForCausalLM
from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sExperts

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.utils import persistent_buffers
from megatron.bridge.models.rwkv7s import RWKV7SBridge, RWKV7SModel, RWKV7SModelBuilder, RWKV7SModelConfig
from megatron.bridge.models.rwkv7s.modeling_rwkv7s import _mark_rwkv7s_fp32_tensors, _TERwkv7sExperts, _TERwkv7sLinear
from megatron.bridge.peft.rwkv7 import RWKV7SLoRA, _RWKV7LoRALinear
from megatron.bridge.recipes.rwkv7s import rwkv7s_pretrain_config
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

    model.head_metrics_eos_id = 0
    model.head_chunk_size = 16
    losses = model(input_ids=tokens, labels=labels, loss_mask=mask)
    reference_logits = reference(input_ids=tokens, use_cache=False).logits.float()
    expected_losses = F.cross_entropy(reference_logits.transpose(1, 2), labels, reduction="none")
    torch.testing.assert_close(losses, expected_losses, rtol=1e-5, atol=1e-5)
    with torch.no_grad():
        valid_logits = reference_logits[labels != -100]
        log_probs = valid_logits.log_softmax(-1)
        top, prediction = log_probs.max(-1)
        metrics = model.head_metrics
        torch.testing.assert_close(metrics["nll_sum"], expected_losses.sum())
        torch.testing.assert_close(metrics["correct_sum"], (prediction == labels[labels != -100]).sum())
        torch.testing.assert_close(metrics["entropy_sum"], -(log_probs.exp() * log_probs).sum())
        torch.testing.assert_close(metrics["confidence_sum"], top.exp().sum())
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


def test_rwkv7s_head_chunk_lora_gradients() -> None:
    torch.manual_seed(2026)
    config = _tiny_rwkv7s_config()
    model = RWKV7SModel(_native_bf16_config(config), pg_collection=None).cuda().train()
    model.head_chunk_size = 24
    reference = _reference_from_state(config, model.hf.state_dict()).train()
    peft = RWKV7SLoRA(dim=8, alpha=16)
    peft.target_modules.append("lm_head")
    peft(model)
    peft(reference)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=1e-3)
    reference.load_state_dict(model.hf.state_dict())
    tokens = torch.randint(config.vocab_size, (1, 64), device="cuda")
    support = torch.randint(config.vocab_size, (64, 5), device="cuda")

    def select(logits: torch.Tensor, start: int, end: int) -> torch.Tensor:
        return logits.log_softmax(-1).gather(1, support[start:end])

    expected = select(reference(input_ids=tokens, use_cache=False).logits.float()[0], 0, 64)
    torch.autograd.backward(expected.mean())
    with patch.object(model.hf.autodeco, "forward", side_effect=AssertionError("unexpected AutoDeco")):
        actual = model(tokens, head_chunk_fn=select)[0]
        torch.testing.assert_close(actual, expected)
        actual.mean().backward()
    _assert_gradients_match(reference, model.hf)


@pytest.mark.parametrize("use_nora", [False, True])
def test_rwkv7s_merged_head_logprobs_and_gradients(use_nora: bool) -> None:
    from transformers.integrations.flash_rwkv2 import load_flash_rwkv2

    torch.manual_seed(2026)
    config = _tiny_rwkv7s_config()
    config.vocab_size = 65536
    cfg = replace(_native_bf16_config(config), expert_weight_only=True, head_chunk_size=24)
    if use_nora:
        cfg.infctx_chunk_size = 16
        cfg.checkpoint_infctx = True
    model = RWKV7SModel(cfg, None).cuda().train()
    RWKV7SLoRA(dim=8, alpha=16, use_nora=use_nora, target_modules=["lm_head"])(model)
    head = model.hf.lm_head
    a, b = head.lora_A["default"].weight, head.lora_B["default"].weight
    with torch.no_grad():
        b.normal_(std=0.02)

    tokens = torch.arange(64, device="cuda").view(2, 32)
    labels = torch.randint(config.vocab_size, tokens.shape, device="cuda")
    labels[:, ::7] = -100
    hidden = torch.randn(tokens.numel(), config.hidden_size, dtype=torch.bfloat16, device="cuda", requires_grad=True)

    def backbone(input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(last_hidden_state=hidden[input_ids])

    # Match irwkv's compute_token_logprobs on the unchunked merged projection.
    logits = head(hidden)
    targets = labels.flatten()
    maximum, logsum = load_flash_rwkv2().pretrain_head_logprob_stats(logits)
    selected = logits.gather(1, targets.clamp_min(0)[:, None]).squeeze(1)
    expected = ((selected - maximum) - logsum).masked_fill(targets == -100, 0)

    with patch.object(model.hf.model, "forward", side_effect=backbone):
        losses = model(tokens, labels=labels, rosa_ids=tokens)
        torch.testing.assert_close(-losses.flatten(), expected, rtol=0, atol=0)
        dy = torch.randn_like(losses)
        actual_grads = torch.autograd.grad(losses, (hidden, a, b), dy)
    reference = F.cross_entropy(logits, targets, reduction="none")
    expected_grads = torch.autograd.grad(reference, (hidden, a, b), dy.flatten())
    torch.testing.assert_close(actual_grads, expected_grads)
    assert not actual_grads[0][targets == -100].count_nonzero()


def test_rwkv7s_merged_head_ce_large_chunk() -> None:
    from transformers.integrations.flash_rwkv2 import load_flash_rwkv2

    torch.manual_seed(2026)
    rows = 65536  # One more row than CUDA grid.y supports.
    config = _tiny_rwkv7s_config()
    cfg = replace(_native_bf16_config(config), expert_weight_only=True, head_chunk_size=rows)
    model = RWKV7SModel(cfg, None).cuda().train()
    RWKV7SLoRA(dim=8, alpha=16, target_modules=["lm_head"])(model)
    logits = torch.randn(rows, config.vocab_size, device="cuda", dtype=torch.float32, requires_grad=True)
    targets = torch.randint(config.vocab_size, (rows,), device="cuda")
    targets[::7] = -100

    # Give each checkpoint replay private logits and check the gradient before the BF16 projection.
    losses = model._head_loss(logits.unsqueeze(0), targets.unsqueeze(0), project=torch.clone).flatten()
    maximum, logsum = load_flash_rwkv2().pretrain_head_logprob_stats(logits)
    logprobs = (logits.detach() - maximum[:, None]) - logsum[:, None]
    ignored = targets == -100
    selected = logprobs.gather(1, targets.clamp_min(0)[:, None]).squeeze(1)
    torch.testing.assert_close(losses, -selected.masked_fill(ignored, 0), rtol=0, atol=0)

    dy = torch.randn_like(losses)
    (grad,) = torch.autograd.grad(losses, logits, dy)
    is_target = torch.arange(config.vocab_size, device="cuda") == targets[:, None]
    expected = (logprobs.exp() - is_target.float()) * dy[:, None]
    torch.testing.assert_close(grad, expected.masked_fill(ignored[:, None], 0), rtol=0, atol=0)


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
    _require_te_precision(mode)
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    from megatron.bridge.training.model_load_save import temporary_distributed_context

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
    cfg.use_flashinfer_grouped_experts = False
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
        for projection in (experts.up_proj, experts.down_proj):
            assert projection.fp8 and projection.fp8_meta["recipe"].nvfp4() == expect_nvfp4
        fp8_projections = (
            layer.linear_attn.r_proj,
            layer.linear_attn.k_proj,
            layer.linear_attn.v_proj,
            layer.linear_attn.o_proj,
            layer.mlp.shared_experts.up_proj,
            layer.mlp.shared_experts.down_proj,
        )
        assert all(projection.fp8 and not projection.fp8_meta["recipe"].nvfp4() for projection in fp8_projections)
        for param in (
            *(projection.weight for projection in fp8_projections),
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


@pytest.mark.parametrize("mode", ["fp8", "nvfp4_mixed"])
@pytest.mark.parametrize("use_nora", [False, True])
def test_rwkv7s_te_lora_optimizer_and_exports(tmp_path, mode, use_nora):
    from safetensors.torch import load_file

    from megatron.bridge.training.model_load_save import temporary_distributed_context

    _require_te_precision(mode)
    torch.manual_seed(2026)
    hf_config = _tiny_rwkv7s_config(two_round=True)
    bridge = AutoBridge.from_hf_config(hf_config)
    cfg = replace(
        bridge.get_model_config(),
        low_precision_mode=mode,
        checkpoint_layers=True,
        use_flashinfer_grouped_experts=False,
    )
    model = RWKV7SModel(cfg, pg_collection=None).cuda().train()
    _perturb_zero_init_weights(model, loop_gate_value=0.125)
    peft = RWKV7SLoRA(dim=8, alpha=16, use_nora=use_nora)
    peft(model)
    assert not model.hf.model._supports_fused_projections(training=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all(p.dtype == torch.bfloat16 for p in trainable)
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    tokens = torch.randint(hf_config.vocab_size, (1, 19), device="cuda")
    labels = tokens.roll(-1, dims=1)
    for _ in range(2):  # A starts with zero gradient because B is zero-initialized.
        optimizer.zero_grad(set_to_none=True)
        loss = model(tokens, labels=labels).mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        assert all(torch.isfinite(p.grad).all() for p in trainable)
        optimizer.step()
    assert all(p.grad.count_nonzero() for p in trainable)
    for i, layer in enumerate(model.hf.model.layers):
        for projection in (*layer.linear_attn.children(), *layer.mlp.shared_experts.children()):
            if isinstance(projection, _RWKV7LoRALinear):
                base = projection.get_base_layer()
                assert isinstance(base, _TERwkv7sLinear) and base.fp8
                assert not base.fp8_meta["recipe"].nvfp4()
        experts = layer.mlp.experts
        for projection in (experts.up_proj, experts.down_proj):
            assert projection.fp8 and projection.fp8_meta["recipe"].nvfp4() == (mode == "nvfp4_mixed" and i in (1, 2))

    with temporary_distributed_context():
        base = dict(bridge.export_hf_weights([model], cpu=True, merge_adapter_weights=False, show_progress=False))
        merged = dict(bridge.export_hf_weights([model], cpu=True, show_progress=False))
        assert base.keys() == merged.keys()
        adapter_dir = tmp_path / "adapter"
        bridge.save_hf_adapter([model], adapter_dir, peft, show_progress=False)
        saved = load_file(adapter_dir / "adapter_model.safetensors")
        expected_merged = {}
        num_adapters = 0
        for name, module in model.hf.named_modules():
            if isinstance(module, _RWKV7LoRALinear):
                num_adapters += 1
                for factor in ("lora_A", "lora_B"):
                    torch.testing.assert_close(
                        saved[f"base_model.model.{name}.{factor}.weight"],
                        getattr(module, factor)["default"].weight.cpu(),
                        rtol=0,
                        atol=0,
                    )
                key = f"{name}.weight"
                torch.testing.assert_close(base[key], module.weight.cpu(), rtol=0, atol=0)
                assert not torch.equal(base[key], merged[key])
                expected_merged[key] = (module.weight + module.get_delta_weight("default")).detach().cpu()
        assert num_adapters == 6 * hf_config.num_hidden_layers and len(saved) == 2 * num_adapters
        assert json.loads((adapter_dir / "adapter_config.json").read_text()).get("use_nora", False) == use_nora
        model.merge_lora()
        unwrapped = dict(bridge.export_hf_weights([model], cpu=True, show_progress=False))
        for name, weight in unwrapped.items():
            torch.testing.assert_close(weight, expected_merged.get(name, base[name]), rtol=0, atol=0)
        bridge.save_hf_pretrained([model], tmp_path / "merged", show_progress=False)
        reloaded = Rwkv7sForCausalLM.from_pretrained(tmp_path / "merged", dtype=torch.bfloat16)
        for name, weight in reloaded.state_dict().items():
            torch.testing.assert_close(weight, unwrapped[name], rtol=0, atol=0)


def _expert_lora_snapshot(bank: torch.nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    return {
        name: (adapter.effective_a().bfloat16(), adapter.lora_B.to(torch.bfloat16, copy=True), adapter.scaling)
        for name, adapter in (("up", bank.up_lora), ("down", bank.down_lora))
        if adapter is not None
    }


def _reference_weight_only(
    x: torch.Tensor,
    *,
    ids: torch.Tensor,
    routes: torch.Tensor,
    bank: torch.nn.Module,
    lora: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    precision: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Check cuTile base projections or independently evaluate each adapted expert in slot order."""
    from flashinfer import fp4_quantize, grouped_mm_bf16, nvfp4_kv_dequantize
    from flashinfer import fused_moe as moe

    def pack(weight: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if precision == "bf16":
            return (weight,)
        amax = weight.float().abs().amax(dim=(1, 2)).clamp_min(1e-12)
        if precision == "fp8":
            scale = amax / 448
            q = (weight.float() / scale[:, None, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
            return q, scale
        gs = 448 * 6 / amax
        packed, blocks = [], []
        for i, w in enumerate(weight):
            q, sf = fp4_quantize(w, gs[i : i + 1], sf_vec_size=16, is_sf_swizzled_layout=False)
            packed.append(q.view(torch.uint8))
            blocks.append(sf.view(torch.float8_e4m3fn))
        return torch.stack(packed), torch.stack(blocks), gs.reciprocal()

    up, down = bank.up_proj, bank.down_proj
    experts, intermediate, hidden = up.shape
    if lora:

        def project(rows: torch.Tensor, name: str) -> torch.Tensor:
            a, b, scaling = lora[name]
            weight, *scales = pack(getattr(bank, f"{name}_proj"))
            if precision == "nvfp4_mixed":
                blocks = scales.pop(0).view(torch.uint8)
                weight = nvfp4_kv_dequantize(weight.flatten(0, 1), blocks.flatten(0, 1), scales[0].new_ones(1)).view(
                    experts, weight.size(1), -1
                )
            result = rows.new_empty((*ids.shape, weight.size(1)), dtype=torch.float32)
            for e in range(experts):
                index = ids == e
                xi = rows[index]
                if not xi.size(0):
                    continue
                # Keep cuTile's K reduction order for the unrounded base accumulator.
                offsets = torch.tensor([0, xi.size(0)], dtype=torch.int32, device=x.device)
                high = xi.bfloat16()
                w = weight[e : e + 1].bfloat16()
                base = grouped_mm_bf16(high, w, offsets, out_dtype=torch.float32)
                if precision == "fp8":
                    base *= scales[0][e]
                if name == "down":
                    low = (xi - high).bfloat16()
                    tail = grouped_mm_bf16(low, w, offsets, out_dtype=torch.float32)
                    base += tail * scales[0][e] if precision == "fp8" else tail
                if precision == "nvfp4_mixed":
                    base *= scales[0][e]
                h = grouped_mm_bf16(high, a[e : e + 1], offsets, out_dtype=torch.bfloat16)
                delta = grouped_mm_bf16(h, b[e : e + 1], offsets, out_dtype=torch.float32) * scaling
                result[index] = base + delta
            return result

        activated = project(x[:, None].expand(-1, ids.size(1), -1), "up").relu().square()
        outputs = project(activated, "down")
        combined = torch.zeros_like(x, dtype=torch.float32)
        for slot in range(ids.size(1)):
            combined = (combined + outputs[:, slot].double() * routes[:, slot, None]).float()
        return combined, activated.bfloat16()

    if precision == "bf16":
        backend, fmt = moe.CuTileBf16Config(), moe.QuantFormat.BF16
    elif precision == "fp8":
        backend, fmt = moe.CuTileFp8PerTensorBf16Config(), moe.QuantFormat.FP8PerTensor
    else:
        backend, fmt = moe.CuTileNvfp4Bf16Config(), moe.QuantFormat.NVFP4
    config = moe.MoEConfig(
        routing=moe.RoutingConfig(experts, ids.size(1)),
        quant=moe.QuantConfig(weight=fmt, activation=moe.QuantFormat.BF16),
        experts=moe.ExpertConfig(intermediate),
        activation=moe.ReLU2(),
        backend=moe.BackendOptions((backend,)),
    )
    layer = moe.MoELayer(config, device=x.device)
    inputs = moe.MoEActivationPack(x, None, ids.int().contiguous(), routes)
    view = backend.prepare_weights(
        *pack(up),
        *pack(down),
        num_local_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        activation=config.activation,
    )
    runner = layer.runners[0]
    out = layer(inputs, moe.MoEWeightPack({runner.backend_key: view}))
    # At these small batch sizes all three cuTile runners keep activations in token/slot order.
    activated = runner._workspace.activation_out[: ids.numel()]
    return out, activated.view(*ids.shape, intermediate)


def test_rwkv7s_weight_only_projection_batch_boundary() -> None:
    from transformers.integrations.flash_rwkv2 import load_flash_rwkv2
    from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sMLP

    from megatron.bridge.models.rwkv7s.modeling_rwkv7s import _FlashRWKV7SLinear

    # At 449 rows the previous TE backend changed the reduction order for the 34.6B model.
    config = Rwkv7sConfig(hidden_size=4096, shared_expert_intermediate_size=2048)
    with torch.device("cuda"):
        shared = Rwkv7sMLP(config).bfloat16()
        shared.up_proj = _FlashRWKV7SLinear(shared.up_proj)
        shared.down_proj = _FlashRWKV7SLinear(shared.down_proj)
        r_proj = _FlashRWKV7SLinear(torch.nn.Linear(4096, 4096, bias=False, dtype=torch.bfloat16))
        rows = torch.randn(449, config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    flash = load_flash_rwkv2()
    for proj, kernel in (
        (r_proj, flash.pretrain_tmix_projection_bf16),
        (shared, flash.pretrain_cmix_shared_experts_bf16),
    ):
        params = tuple(proj.parameters())
        reference = kernel(rows, *params)
        actual = proj(rows)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        torch.testing.assert_close(proj(rows[:-1]), actual[:-1], rtol=0, atol=0)
        dy = torch.randn_like(actual)
        grads = torch.autograd.grad(actual, (rows, *params), dy)
        torch.testing.assert_close(grads, torch.autograd.grad(reference, (rows, *params), dy), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("mode", "use_nora"),
    [("bf16", None), ("fp8", None), ("fp8", False), ("nvfp4_mixed", None), ("nvfp4_mixed", True)],
)
def test_rwkv7s_expert_weight_only(mode: str, use_nora: bool | None) -> None:
    if torch.cuda.get_device_capability() < (12, 0):
        pytest.skip("Requires SM120+")
    pytest.importorskip("flashinfer")
    torch.manual_seed(2026)
    config = _tiny_rwkv7s_config(two_round=True)
    config.moe_intermediate_size = 128
    bridge = AutoBridge.from_hf_config(config)
    cfg = replace(
        bridge.get_model_config(),
        low_precision_mode=mode,
        expert_weight_only=True,
        use_flashinfer_grouped_experts=True,
        use_te_projections=True,
        ep_all_to_all_fp8=False,
        ep_all_to_all_fp8_combine=False,
    )
    model = RWKV7SModel(cfg, None).cuda().train()
    batch = torch.randn(65, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    batch[17:] *= 128
    x = batch[:17].requires_grad_()
    if use_nora is not None:
        RWKV7SLoRA(dim=8, expert_dim=8, expert_alpha=10 if use_nora else 12, use_nora=use_nora)(model)
        with torch.no_grad():
            for block in model.hf.model.layers:
                for adapter in (block.mlp.experts.up_lora, block.mlp.experts.down_lora):
                    adapter.lora_B.normal_(std=0.02)

    # Exercise both top-k orders, including the case where sorting by expert reverses the slots.
    selected = (0, 2) if use_nora is None else (2, 0)
    ids = torch.tensor(selected, device="cuda").expand(batch.size(0), -1)
    weights = torch.rand(ids.shape, device="cuda")
    for i in [0, 1] if mode == "nvfp4_mixed" else [1]:
        bank = model.hf.model.layers[i].mlp.experts
        routes = weights[: x.size(0)].requires_grad_()
        actual = checkpoint(bank, x, ids[: x.size(0)], routes, use_reentrant=False)
        with torch.no_grad():
            lora = _expert_lora_snapshot(bank)
            expected, hidden = _reference_weight_only(
                batch,
                ids=ids,
                routes=weights,
                bank=bank,
                lora=lora,
                precision="fp8" if i == 0 else mode,
            )
            torch.testing.assert_close(bank(batch, ids, weights), expected, rtol=0, atol=0)
            torch.testing.assert_close(actual, expected[: x.size(0)], rtol=0, atol=0)
            down_grad = torch.zeros_like(bank.down_proj if use_nora is None else bank.down_lora.lora_B)
            for j, expert in enumerate(selected):
                rows = hidden[: x.size(0), j]
                dy = routes[:, j].bfloat16()
                if lora:
                    a, _, scaling = lora["down"]
                    rows = F.linear(rows, a[expert])
                    down_grad[expert] = (dy.float() @ rows.float()) * scaling
                else:
                    down_grad[expert] = dy @ rows
        x.grad = None
        actual.float().sum().backward()
        target = bank.down_proj if use_nora is None else bank.down_lora.lora_B
        torch.testing.assert_close(target.grad, down_grad, rtol=0, atol=0)
        for p in (x, routes, *bank.parameters()):
            if p.requires_grad:
                assert p.grad.isfinite().all() and p.grad.count_nonzero()
            else:
                assert p.grad is None


@pytest.mark.parametrize("mode", ["bf16", "nvfp4_mixed"])
def test_rwkv7s_weight_only_inference_after_optimizer_step(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Check inference with merged dense projections and separate expert adapters."""
    from transformers.integrations.flash_rwkv2 import load_flash_rwkv2

    from megatron.bridge.training.model_load_save import temporary_distributed_context

    if torch.cuda.get_device_capability() < (12, 0):
        pytest.skip("Requires SM120+")
    pytest.importorskip("flashinfer")
    torch.manual_seed(2026)
    config = _tiny_rwkv7s_config()
    config.num_hidden_layers = 3
    config.num_experts = 8
    config.num_experts_per_tok = 4
    config.moe_intermediate_size = 128
    bridge = AutoBridge.from_hf_config(config)
    cfg = replace(
        bridge.get_model_config(),
        expert_weight_only=True,
        low_precision_mode=mode,
        checkpoint_layers=True,
        router_bias_update_rate=1e-3,
    )
    model = RWKV7SModel(cfg, None).cuda().train()
    _perturb_zero_init_weights(model)
    peft = RWKV7SLoRA(dim=8, alpha=16, expert_dim=8, expert_alpha=16, use_nora=True, train_router=True)
    if mode == "bf16":
        peft.target_modules.append("lm_head")
        model.head_chunk_size = 24
    peft(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    tokens = torch.randint(config.vocab_size, (1, 48), device="cuda")
    # The first step moves B away from zero, the second exercises A and NoRA normalization.
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        model(tokens, labels=tokens.roll(-1, dims=1)).mean().backward()
        optimizer.step()
        model.update_router_bias()
    assert all(p.grad.isfinite().all() and p.grad.count_nonzero() for p in trainable)

    routes: list[tuple[torch.Tensor, torch.Tensor]] = []

    def capture_routes(
        _module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], outputs: tuple[torch.Tensor, ...]
    ) -> None:
        routes.append((outputs[2], outputs[1]))

    for layer in model.hf.model.layers:
        layer.mlp.gate.register_forward_hook(capture_routes)
    actual = model(tokens)
    assert len(routes) == config.num_hidden_layers

    def infer_mlp(hidden, feed_forward_shift, *, residual, input_ids, rosa_tokens, layer_idx, **kwargs):
        assert feed_forward_shift is None
        # The HF dense expert path rounds the routed output before its epilogue.
        # Exercise the packed inference epilogue with independently computed FP32 slots.
        mlp = reference.model.layers[layer_idx].mlp
        ops = load_flash_rwkv2()
        rows = ops.pretrain_cmix_tokenshift_bf16(hidden.contiguous(), mlp.x_k).flatten(0, 1)
        _, weights, ids = mlp.gate(rows)
        torch.testing.assert_close((ids, weights), routes[layer_idx], rtol=0, atol=0)
        routed, _ = _reference_weight_only(
            rows,
            ids=ids,
            routes=weights,
            bank=mlp.experts,
            lora=adapters[layer_idx],
            precision="fp8" if mode == "nvfp4_mixed" and layer_idx != 1 else mode,
        )
        shared = ops.pretrain_cmix_shared_experts_bf16(
            rows, mlp.shared_experts.up_proj.weight, mlp.shared_experts.down_proj.weight
        )
        out = ops.infer_cmix_deepembed_rosa_forward_varlen(
            routed,
            shared,
            normed=hidden.flatten(0, 1),
            input_ids=input_ids.flatten(),
            s_emb=mlp.s_emb.weight,
            s1=mlp.s1,
            s2=mlp.s2,
            s0=mlp.s0,
            rosa_tokens=rosa_tokens.flatten(),
            rosa_emb=mlp.rosa_emb.weight,
            rosa_proj=mlp.rosa_proj.weight,
            residual=residual.flatten(0, 1),
        )
        return out.view_as(hidden), None

    with torch.no_grad(), temporary_distributed_context():
        exported = dict(bridge.export_hf_weights([model], show_progress=False))
        # Keep dense projections merged and load the expert bases from the unmerged export.
        for key, weight in bridge.export_hf_weights([model], merge_adapter_weights=False, show_progress=False):
            if ".mlp.experts." in key:
                exported[key] = weight
        adapters = [_expert_lora_snapshot(layer.mlp.experts) for layer in model.hf.model.layers]
        reference = _reference_from_state(config, exported)
        reference.train(False)
        for i, layer in enumerate(reference.model.layers):
            monkeypatch.setattr(layer.mlp, "forward", partial(infer_mlp, layer_idx=i))
        cu = torch.tensor([0, tokens.size(1)], dtype=torch.int32, device=tokens.device)
        expected = reference(tokens, cu_seq_lens_q=cu, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    del actual
    routes.clear()
    with torch.no_grad():
        model.cpu().to(tokens.device)
        torch.testing.assert_close(model(tokens), expected, rtol=0, atol=0)


def test_rwkv7s_lora_weight_grad_retains_rank_remainder() -> None:
    from megatron.bridge.peft.rwkv7 import _grouped_lora_wgrad

    # Identical high parts cancel. Both rank expansion and activation
    # compression must carry the signed BF16 remainder through dW.
    ptr = torch.tensor([0, 2, 2, 4], device="cuda", dtype=torch.int32)
    sign = torch.tensor([1, -1, -1, 1], device="cuda")[:, None]
    for n, k in ((128, 16), (16, 128)):
        dy = sign.expand(4, n).bfloat16()
        x = (1 + sign * 2**-12).expand(4, k)
        dw = _grouped_lora_wgrad(dy, x, ptr, scale=2.0)
        assert torch.equal(dw[0], torch.full_like(dw[0], 2**-10))
        assert dw[1].count_nonzero() == 0
        assert torch.equal(dw[2], dw[0])


@pytest.mark.parametrize(
    "lr, use_nora, hidden",
    [(1e-4, False, 128), (1.2e-5, False, 128), (1e-6, False, 128), (1e-6, True, 128), (1e-6, False, 512)],
)
def test_rwkv7s_native_nvfp4_lora_cache_and_gradients(
    monkeypatch: pytest.MonkeyPatch, lr: float, use_nora: bool, hidden: int
) -> None:
    from flashrwkv2 import cmix_grouped_nvfp4_layout, cmix_grouped_nvfp4_mm

    from megatron.bridge.models.rwkv7s.modeling_rwkv7s import _expert_offsets, _packed_weight
    from megatron.bridge.peft.rwkv7 import _grouped_lora_dgrad

    if torch.cuda.get_device_capability() < (12, 0):
        pytest.skip("Requires SM120+")
    pytest.importorskip("flashinfer")
    torch.manual_seed(2026)
    config = _tiny_rwkv7s_config(two_round=True)
    config.hidden_size = hidden
    config.moe_intermediate_size = 128
    cfg = replace(
        RWKV7SBridge().hf_config_to_model_config(config),
        native_nvfp4_lora=True,
        checkpoint_layers=True,
    )
    model = RWKV7SModel(cfg, None).cuda().train()
    _perturb_zero_init_weights(model, loop_gate_value=0.125)
    bank = model.hf.model.layers[1].mlp.experts
    with torch.no_grad():
        bank.down_proj.normal_(std=0.02)
    RWKV7SLoRA(dim=8, expert_dim=8, use_nora=use_nora)(model)
    for layer in model.hf.model.layers:
        for adapter in (layer.mlp.experts.up_lora, layer.mlp.experts.down_lora):
            assert adapter.lora_A.dtype == adapter.lora_B.dtype == torch.float32
    packed = bank.up_fp4
    model.invalidate_updated_weights()
    assert bank.up_fp4 is packed
    model.invalidate_updated_weights(release_frozen=True)
    assert bank.up_fp4 is bank.up_t_fp4 is bank.down_fp4 is bank.down_t_fp4 is None
    # Exercise both sides of the 16 rows per expert dispatch threshold.
    counts = (19, 0, 36 if hidden == 512 else 37, 9)
    ids = torch.arange(4, device="cuda").repeat_interleave(torch.tensor(counts, device="cuda"))
    x = torch.randn(sum(counts), config.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    layout = cmix_grouped_nvfp4_layout(ids, _expert_offsets(ids, 4))
    dy = torch.tensor([1.0, -1.0], device=x.device).repeat(len(ids), 1)
    w = torch.tensor([1 + 2**-12, 1 - 2**-12], device=x.device).view(1, 2, 1).repeat(4, 1, 8)
    assert torch.all(_grouped_lora_dgrad(dy, w, layout) == 2**-11)
    with torch.inference_mode():
        baseline = bank._run_local(x, ids)
        assert bank._run_local(x[:0], ids[:0]).shape == x[:0].shape
    factors = [*bank.up_lora.parameters(), *bank.down_lora.parameters()]
    empty_grads = torch.autograd.grad(bank._run_local(x[:0], ids[:0]).sum(), factors)
    assert all(not g.count_nonzero() for g in empty_grads)
    assert torch.equal(packed, bank.up_fp4)
    assert not torch.is_inference(bank.down_t_fp4)
    monkeypatch.setattr(torch.backends.cuda.matmul, "fp32_precision", "ieee")
    from flashinfer import nvfp4_kv_dequantize

    # Hold the input and the frozen W4A4 up projection fixed. Evaluate the
    # induced change through ReLU² and the decoded down bank in FP32.
    ptr = _expert_offsets(ids, bank.local_num_experts)
    up = cmix_grouped_nvfp4_mm(x.detach(), _packed_weight(bank, "up"), *cmix_grouped_nvfp4_layout(ids, ptr))

    def decoded(name: str) -> torch.Tensor:
        weight = getattr(bank, f"{name}_proj")
        codes, scales, alpha = bank._weight_only_pack(name, weight)
        unpacked = nvfp4_kv_dequantize(codes.flatten(0, 1), scales, alpha.new_ones(1))
        return unpacked.view_as(weight).float() * alpha.view(-1, 1, 1)

    def project(rows: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.cat([part @ w.float().T for part, w in zip(rows.split(counts), weights, strict=True)])

    def delta(rows: torch.Tensor, adapter: torch.nn.Module) -> torch.Tensor:
        return project(project(rows, adapter.effective_a()), adapter.lora_B) * adapter.scaling

    up_weight, down = decoded("up"), decoded("down")

    def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
        return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()

    opt = torch.optim.AdamW(factors, lr=lr, weight_decay=0.0)
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        out = bank._run_local(x, ids)
        assert out.dtype == torch.float32
        assert torch.equal(out[:1], bank._run_local(x[:1], ids[:1]))
        ref_x = x.detach().float().requires_grad_()
        # The straight-through derivative uses the original decoded bank.
        ref_up = up + project(ref_x - ref_x.detach(), up_weight)
        # Evaluate the subtraction independently in double precision.
        activated = (ref_up.double() + delta(ref_x, bank.up_lora)).relu().square()
        change = (activated - up.double().relu().square()).float()
        expected = project(change, down) + delta(activated.float(), bank.down_lora)
        if step:
            assert cosine(out - baseline, expected) > 0.99999
        grad = torch.randn_like(out)
        factors = (bank.up_lora.lora_B, bank.down_lora.lora_B)
        if step:
            factors += (bank.up_lora.lora_A, bank.down_lora.lora_A)
        ref_dx, *target = torch.autograd.grad(expected, (ref_x, *factors), grad)
        x.grad = None
        out.backward(grad)
        for factor, want in zip(factors, target, strict=True):
            assert not factor.grad[1].count_nonzero()
            for expert in (0, 2, 3):
                assert cosine(factor.grad[expert], want[expert]) > 0.95
        assert cosine(x.grad, ref_dx) > 0.95
        assert x.grad.isfinite().all() and x.grad.count_nonzero()
        for adapter in (bank.up_lora, bank.down_lora):
            assert adapter.lora_B.grad.isfinite().all() and adapter.lora_B.grad.count_nonzero()
            if step:
                assert adapter.lora_A.grad.isfinite().all() and adapter.lora_A.grad.count_nonzero()
        before = bank.up_lora.lora_A.detach().clone()
        opt.step()
        if step:
            changed = bank.up_lora.lora_A != before
            assert not changed[1].any()
            active = bank.up_lora.lora_A.grad != 0
            assert (active & changed & (bank.up_lora.lora_A.bfloat16() == before.bfloat16())).any()

    for disabled, active in ((bank.up_lora, bank.down_lora), (bank.down_lora, bank.up_lora)):
        opt.zero_grad(set_to_none=True)
        x.grad = None
        disabled.disable_adapter_layers()
        out = bank._run_local(x, ids)
        out.backward(grad)
        assert x.grad.isfinite().all() and x.grad.count_nonzero()
        assert disabled.lora_A.grad is disabled.lora_B.grad is None
        assert active.lora_A.grad.count_nonzero() and active.lora_B.grad.count_nonzero()
        with torch.no_grad():
            disabled.enable_adapter_layers()
            saved = disabled.lora_B.clone()
            disabled.lora_B.zero_()
        zero = bank._run_local(x, ids)
        assert torch.equal(out, zero)
        dx, da, db, inactive_da, inactive_db = torch.autograd.grad(
            zero, (x, active.lora_A, active.lora_B, disabled.lora_A, disabled.lora_B), grad
        )
        assert torch.equal(dx, x.grad)
        assert torch.equal(da, active.lora_A.grad)
        assert torch.equal(db, active.lora_B.grad)
        assert not inactive_da.count_nonzero() and inactive_db.count_nonzero()
        with torch.no_grad():
            disabled.lora_B.copy_(saved)


def test_rwkv7s_flashinfer_mixed_expert_lora() -> None:
    if torch.cuda.get_device_capability() < (12, 0):
        pytest.skip("Requires SM120+")
    pytest.importorskip("flashinfer")
    _require_te_precision("fp8")
    torch.manual_seed(2026)
    config = _tiny_rwkv7s_config(two_round=True)
    config.moe_intermediate_size = 128
    cfg = replace(
        RWKV7SBridge().hf_config_to_model_config(config),
        use_flashinfer_grouped_experts=True,
        prepack_frozen_weights=True,
        checkpoint_layers=True,
    )
    model = RWKV7SModel(cfg, None).cuda().train()
    _perturb_zero_init_weights(model, loop_gate_value=0.125)
    banks = [layer.mlp.experts for layer in model.hf.model.layers]
    with torch.no_grad():
        for bank in banks:
            bank.down_proj.normal_(std=0.02)
    tokens = torch.randint(config.vocab_size, (1, 19), device="cuda")
    labels = tokens.roll(-1, dims=1)
    losses = model(tokens, labels=labels)
    losses.mean().backward()
    for bank in banks:
        for weight in (bank.up_proj, bank.down_proj):
            assert weight.grad.isfinite().all() and weight.grad.count_nonzero()
    model.zero_grad(set_to_none=True)
    RWKV7SLoRA(dim=8, expert_dim=8, use_nora=True)(model)
    cached = model(tokens, labels=labels)
    torch.testing.assert_close(cached, losses)
    cached.mean().backward()
    for i, bank in enumerate(banks):
        for name in ("up", "down"):
            assert getattr(bank, f"{name}_proj").grad is None
            grad = getattr(bank, f"{name}_lora").lora_B.grad
            assert grad.isfinite().all() and grad.count_nonzero()
            assert getattr(bank, f"{name}_fp8" if i in (0, 3) else f"{name}_fp4") is not None

    # The Megatron refit path copies into masters in-place before refreshing module caches.
    with torch.no_grad():
        for bank in banks:
            bank.down_proj.zero_()
    model.refresh_cache()
    for bank in banks:
        rows = torch.ones(1, config.hidden_size, device="cuda", dtype=torch.bfloat16)
        assert not bank._run_local(rows, torch.zeros(1, device="cuda", dtype=torch.long)).count_nonzero()


def _require_te_precision(mode: str) -> None:
    te = pytest.importorskip("transformer_engine.pytorch")
    if mode == "nvfp4_mixed" and not te.is_nvfp4_available():
        pytest.skip("Requires a GPU with TE NVFP4 support")
    if not te.is_fp8_available():
        pytest.skip("Requires a GPU with TE FP8 support")


@pytest.mark.parametrize("mode", ["bf16", "fp8", "nvfp4_mixed"])
def test_rwkv7s_expert_parallel(tmp_path, mode):
    if mode != "bf16":
        _require_te_precision(mode)
    single_gpu = torch.cuda.device_count() == 1
    backend = "gloo" if single_gpu else "nccl"
    if not dist.is_backend_available(backend):
        pytest.skip(f"Distributed backend {backend} is unavailable")
    mp.spawn(_expert_parallel_worker, args=(tmp_path, mode, backend), nprocs=2)


def _expert_parallel_worker(rank, tmp_path, mode, backend):
    from megatron.core import dist_checkpointing, mpu
    from megatron.core.process_groups_config import ProcessGroupCollection

    torch.cuda.set_device(rank if backend == "nccl" else 0)
    dist.init_process_group(
        backend,
        init_method=f"file://{tmp_path / 'rendezvous'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        mpu.initialize_model_parallel(expert_model_parallel_size=2)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        torch.manual_seed(2026)
        hf_config = _tiny_rwkv7s_config(two_round=True)
        reference = RWKV7SModel(_native_bf16_config(hf_config), pg_collection=None).cuda()
        _perturb_zero_init_weights(reference, loop_gate_value=0.125)
        if rank == 0:
            reference.hf.save_pretrained(tmp_path / "source")
        dist.barrier()
        bridge = AutoBridge.from_hf_pretrained(tmp_path / "source")
        cfg = rwkv7s_pretrain_config(
            hf_config,
            low_precision_mode=mode,
            expert_model_parallel_size=2,
            router_bias_update_rate=0.01,
        )
        cfg.model.checkpoint_layers = True
        cfg.model.use_flashinfer_grouped_experts = False
        cfg.model.perform_initialization = False
        model = RWKV7SModelBuilder(cfg.model).build_model(pg).train()
        bridge.load_hf_weights([model])
        expected = reference.hf.state_dict()
        exported = dict(bridge.export_hf_weights([model], show_progress=False))
        assert exported.keys() == expected.keys()
        for name, weight in exported.items():
            torch.testing.assert_close(weight, expected[name], rtol=0, atol=0)

        if mode == "bf16":
            _assert_bf16_expert_parallel_parity(reference, model, rank)
        else:
            _step_te_expert_parallel(model, cfg, rank, pg)

        state = model.sharded_state_dict()
        for name, shard in state.items():
            assert shard.replica_id == (0, 0, 0 if ".mlp.experts." in name else rank)
            if ".mlp.experts." in name:
                if mode == "bf16":
                    assert shard.global_shape[0] == 4 and shard.global_offset[0] == 2 * rank
                else:
                    prefix, _, idx = name.rpartition(".weight")
                    assert shard.key == f"{prefix}.weight{2 * rank + int(idx)}"
        checkpoint_dir = tmp_path / "checkpoint"
        if rank == 0:
            checkpoint_dir.mkdir()
        dist.barrier()
        dist_checkpointing.save(state, checkpoint_dir)
        expected = dict(bridge.export_hf_weights([model], show_progress=False))
        AutoBridge.from_hf_config(hf_config).save_hf_pretrained([model], tmp_path / "exported", show_progress=False)
        restored_bridge = AutoBridge.from_hf_pretrained(tmp_path / "exported")
        restored_bridge.load_hf_weights([model])
        restored = dict(restored_bridge.export_hf_weights([model], show_progress=False))
        for name, weight in restored.items():
            torch.testing.assert_close(weight, expected[name], rtol=0, atol=0)

        if mode != "bf16":
            _step_packed_ep_adapter(model, bridge, rank)

        mpu.destroy_model_parallel()
        mpu.initialize_model_parallel(expert_model_parallel_size=1)
        cfg.model.expert_model_parallel_size = 1
        replica = RWKV7SModelBuilder(cfg.model).build_model(ProcessGroupCollection.use_mpu_process_groups())
        replica.load_state_dict(dist_checkpointing.load(replica.sharded_state_dict(), checkpoint_dir))
        reshared = dict(bridge.export_hf_weights([replica], show_progress=False))
        assert reshared.keys() == expected.keys()
        for name, weight in reshared.items():
            torch.testing.assert_close(weight, expected[name], rtol=0, atol=0)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


def _assert_bf16_expert_parallel_parity(reference, model, rank):
    tokens = torch.randint(model.hf.config.vocab_size, (1, 19 + 4 * rank), device="cuda")
    with torch.no_grad():
        # Each destination rounds its pre-combined contribution to BF16 before returning it.
        torch.testing.assert_close(model(tokens), reference(tokens), rtol=0.02, atol=0.05)

    full = reference.hf.model.layers[0].mlp.experts
    local = model.hf.model.layers[0].mlp.experts
    # Use binary fractions so reductions over different GEMM batch sizes are exact in BF16.
    with torch.no_grad():
        for i in range(full.num_experts):
            full.up_proj[i].fill_((i + 1) / 64)
        full.down_proj.fill_(1 / 128)
        for local_param, full_param in zip(local.parameters(), full.parameters()):
            local_param.copy_(full_param.chunk(2)[rank])

    for scenario in ("cross_rank", "empty_receive", "empty_send", "all_empty"):
        full.zero_grad()
        local.zero_grad()
        count = 3 + 2 * rank
        routes = [2, 0] if scenario == "cross_rank" else [0, 1]
        if scenario == "all_empty" or (scenario == "empty_send" and rank == 1):
            count = 0
        if scenario == "empty_send":
            routes = [2, 3]
        ids = torch.tensor(routes, device="cuda").expand(count, -1)
        x = torch.zeros((count, full.hidden_dim), device="cuda", dtype=torch.bfloat16)
        x[:, 0] = 1
        x.requires_grad_()
        weights = torch.full((count, 2), 0.5, device="cuda", requires_grad=True)
        x_local = x.detach().clone().requires_grad_()
        w_local = weights.detach().clone().requires_grad_()
        expected = full(x, ids, weights)
        actual = checkpoint(local, x_local, ids, w_local, use_reentrant=False)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if count:
            expected.sum().backward()
        actual.sum().backward()
        for actual_grad, reference_input in ((x_local.grad, x), (w_local.grad, weights)):
            expected_grad = reference_input.grad if count else torch.zeros_like(reference_input)
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
        for local_param, full_param in zip(local.parameters(), full.parameters()):
            grad = full_param.grad if count else torch.zeros_like(full_param)
            dist.all_reduce(grad)
            torch.testing.assert_close(local_param.grad, grad.chunk(2)[rank], rtol=0, atol=0)


def _step_te_expert_parallel(model, cfg, rank, pg):
    from megatron.core.distributed import DistributedDataParallel
    from megatron.core.optimizer import get_megatron_optimizer

    with torch.no_grad():
        for i, layer in enumerate(model.hf.model.layers):
            # Both ranks train expert weights. In the last layer only EP rank zero receives rows.
            scores = [2, 0, 2, 0] if i < len(model.hf.model.layers) - 1 else [2, 2, 0, 0]
            layer.mlp.gate.e_score_correction_bias.copy_(torch.tensor(scores, device="cuda"))
    cfg.ddp.overlap_param_gather = False
    cfg.optimizer.finalize()
    wrapped = DistributedDataParallel(model.config, cfg.ddp, model, pg_collection=pg)
    optimizer = get_megatron_optimizer(cfg.optimizer, [wrapped], use_gloo_process_groups=False, pg_collection=pg)
    assert wrapped.expert_parallel_buffers
    tokens = torch.randint(model.hf.config.vocab_size, (1, 19 + 4 * rank), device="cuda")
    local_up = model.hf.model.layers[1].mlp.experts.up_proj.weight0
    before = local_up.detach().clone()
    loss = wrapped(tokens, labels=tokens.roll(-1, dims=1)).mean()
    assert torch.isfinite(loss)
    forward_counts = [counts.clone() for counts in model._router_expert_counts]
    loss.backward()
    assert all(torch.equal(a, b) for a, b in zip(forward_counts, model._router_expert_counts))
    wrapped.finish_grad_sync()
    assert torch.isfinite(local_up.main_grad).all() and local_up.main_grad.count_nonzero()
    # Gloo's coalesced all_gather_into_tensor accesses CUDA buffers from the CPU.
    # Its list-based CUDA all-gather supports the single-GPU two-process test.
    gather_context = (
        patch("megatron.core.distributed.param_and_grad_buffer.dist_all_gather_func", _gloo_cuda_all_gather)
        if dist.get_backend(pg.dp) == "gloo"
        else nullcontext()
    )
    with gather_context:
        assert optimizer.step()[0]
    assert not torch.equal(local_up, before)
    expected_biases = []
    for layer, counts in zip(model.hf.model.layers, forward_counts):
        dist.all_reduce(counts, group=pg.dp)
        bias = layer.mlp.gate.e_score_correction_bias
        expected_biases.append(bias + 0.01 * (counts.mean() - counts).sign())
    model.update_router_bias()
    for layer, expected in zip(model.hf.model.layers, expected_biases):
        torch.testing.assert_close(layer.mlp.gate.e_score_correction_bias, expected, rtol=0, atol=0)


def _gloo_cuda_all_gather(output, input, *, group, async_op=False):
    shards = list(output.chunk(dist.get_world_size(group)))
    return dist.all_gather(shards, input.clone(), group=group, async_op=async_op)


def _step_packed_ep_adapter(model, bridge, rank):
    from megatron.core.packed_seq_params import PackedSeqParams

    model.zero_grad(set_to_none=True)
    RWKV7SLoRA(dim=8, alpha=16, use_nora=True)(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    lengths = [0, 9, 19 + 4 * rank]
    packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=torch.tensor(lengths, device="cuda", dtype=torch.int32))
    tokens = torch.randint(model.hf.config.vocab_size, (1, lengths[-1]), device="cuda")
    logits = model(tokens, packed_seq_params=packed)
    assert logits.shape == (*tokens.shape, model.hf.config.vocab_size)
    loss = F.cross_entropy(logits.flatten(0, 1), tokens.roll(-1, dims=1).flatten())
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in trainable)
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    assert model.hf.model.layers[0].linear_attn.v_proj.lora_B["default"].weight.grad.count_nonzero()
    optimizer.step()
    merged = dict(bridge.export_hf_weights([model], show_progress=False))
    assert merged["model.layers.1.mlp.experts.up_proj"].shape[0] == model.hf.config.num_experts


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
