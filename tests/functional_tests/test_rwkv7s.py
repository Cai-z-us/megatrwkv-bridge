# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU RWKV-7S forward/backward parity, T0 TE projections, infctx ROSA, and roundtrip checks."""

import json

import pytest
import torch
import torch.nn.functional as F


pytest.importorskip("transformers.models.rwkv7s", reason="Requires transformers-rwkv RWKV-7S")

from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked
from transformers import Rwkv7sConfig, Rwkv7sForCausalLM

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.utils import persistent_buffers
from megatron.bridge.models.rwkv7s import RWKV7SBridge, RWKV7SModel
from megatron.bridge.models.rwkv7s.modeling_rwkv7s import _mark_rwkv7s_fp32_tensors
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
        mtp_depth=2,
        mtp_loss_scaling_factor=0.0,
        architectures=["Rwkv7sForCausalLM"],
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
    model = RWKV7SModel(bridge.get_model_config(), pg_collection=None).cuda().train()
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
    cfg = RWKV7SBridge().hf_config_to_model_config(config)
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
    cfg = RWKV7SBridge().hf_config_to_model_config(config)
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
    base_cfg = RWKV7SBridge().hf_config_to_model_config(config)
    reference = RWKV7SModel(base_cfg, pg_collection=None).cuda().train()
    _perturb_zero_init_weights(reference)

    te_cfg = RWKV7SBridge().hf_config_to_model_config(config)
    te_cfg.use_te_projections = True
    te_model = RWKV7SModel(te_cfg, pg_collection=None).cuda().train()
    missing, unexpected = te_model.load_state_dict(reference.state_dict(), strict=False)
    assert not unexpected
    assert all(name.endswith("_extra_state") for name in missing)
    assert not te_model.hf.model._supports_fused_projections(training=True)

    tokens = torch.randint(config.vocab_size, (2, 32), device="cuda")
    labels = tokens.roll(-1, dims=1)
    ref_loss = reference(tokens, labels=labels)
    te_loss = te_model(tokens, labels=labels)
    torch.testing.assert_close(te_loss, ref_loss, rtol=1e-3, atol=1e-3)
    ref_loss.mean().backward()
    te_loss.mean().backward()
    _assert_gradients_match(reference, te_model, rel_tol=0.02, min_cosine=0.999)


def test_rwkv7s_router_bias_update_and_hf_roundtrip(tmp_path):
    from megatron.bridge.training.model_load_save import temporary_distributed_context

    torch.manual_seed(2026)
    config = _tiny_rwkv7s_config(two_round=True)
    bridge = AutoBridge.from_hf_config(config)
    cfg = bridge.get_model_config()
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
    for (name, param), (other_name, other) in zip(
        reference.named_parameters(), actual.named_parameters(), strict=True
    ):
        assert name == other_name
        assert (other.grad is None) == (param.grad is None), name
        if param.grad is None:
            continue
        expected, result = param.grad.float(), other.grad.float()
        if not torch.count_nonzero(expected):
            torch.testing.assert_close(result, expected, rtol=0, atol=0, msg=name)
            continue
        relative_error = (result - expected).norm() / expected.norm()
        cosine = torch.nn.functional.cosine_similarity(result.flatten(), expected.flatten(), dim=0)
        assert relative_error < rel_tol, (name, relative_error.item())
        assert cosine >= min_cosine, (name, cosine.item())
