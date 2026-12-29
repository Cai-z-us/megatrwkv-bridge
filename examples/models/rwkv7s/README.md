# RWKV-7S sparse MoE pretraining, continued pretraining, LoRA and NoRA

RWKV-7S reuses `transformers-rwkv` (`Rwkv7sForCausalLM`) and `FlashRWKV2`
operators (including `pretrain_tmix_wkv_prepare_from_kv_bf16`,
`pretrain_cmix_tokenshift_bf16`, `pretrain_cmix_deepembed_rosa_bf16`, and
`pretrain_head_ce_bf16`) through Megatron Bridge's `AutoBridge`, `ModelConfig`,
`ModelBuilder`, training loop, PEFT, and distributed checkpoint interfaces.

## Runtime

Use this project's uv-managed environment and pinned Megatron-LM submodule.
RWKV-7S training uses
[FlashRWKV2 0.2.0a12](https://github.com/rwkv-rs/FlashRWKV2/commit/52ec0dd5ab3a279a2dae0de1ea35efa374001395)
and
[transformers-rwkv 5.24.1](https://github.com/rwkv-rs/transformers-rwkv/commit/1e417085b34bf4134523170e0865b51938f25c7c).
Use a CUDA PyTorch build in the range `>=2.11,<2.15`. Install FlashRWKV2
explicitly because the Transformers `rwkv` extra pins a different revision.
Transformers installs the matching [tokenizers-rwkv](https://github.com/rwkv-rs/tokenizers-rwkv).

```bash
timeout 300s uv --no-config pip install --python .venv/bin/python \
  'FlashRWKV2 @ git+https://github.com/rwkv-rs/FlashRWKV2.git@52ec0dd5ab3a279a2dae0de1ea35efa374001395' \
  'transformers @ git+https://github.com/rwkv-rs/transformers-rwkv.git@1e417085b34bf4134523170e0865b51938f25c7c'
```

Run the examples with `uv run --no-sync` to retain the installed RWKV runtime.
The HF config must specify `model_type="rwkv7s"` and
`architecture_version="rwkv7s"`.

## Precision and strict FP32 tensors

- Model weights and activations use BF16 (`wkv_mode="fp32io16"`).
- `model.loop_gate`, `model.layers.*.mlp.gate.weight`, and persistent buffer
  `model.layers.*.mlp.gate.e_score_correction_bias` are explicitly marked with
  `mark_keep_in_fp32` so they stay in FP32 even under `Float16Module`.
- Full-parameter, LoRA, and NoRA training default to `nvfp4_mixed`.
  Both routed expert projections use NVFP4 in interior layers and FP8 in
  the first and last `low_precision_edge_layers` layers. Transformer Engine
  and FlashInfer follow the same layer policy. TimeMix r/k/v/o and shared
  expert projections use FP8 throughout.
- LoRA and NoRA keep the base projections and routed experts frozen and train
  the adapters in BF16. Pass `--low-precision-mode fp8` for FP8 base projections
  throughout, or `--low-precision-mode bf16` for native BF16 projections.
  Pass `--low-precision-mode bf16 --use-te-projections` for TE with BF16 compute.

### Weight-only routed experts for Unified RL

Set `RWKV7SModelConfig.expert_weight_only=True` for Unified RL. Use
`low_precision_mode="bf16"` for unquantized BF16 experts, `"fp8"` for
W8A16 throughout or `"nvfp4_mixed"` for W4A16 in interior layers and W8A16
at the edges.
This setting selects FlashInfer grouped experts and disables FP8
expert-parallel communication. FlashRWKV2 projects TimeMix R/K/V/O and
the shared experts in BF16. The router returns FP32 weights in the same
slot order as packed inference. The LM head produces FP32 logits for
both full and chunked readout.

Bridge merges LoRA and NoRA deltas in FP32 and rounds once to BF16 for
both training and HF export. Only W8A16 and W4A16 experts then undergo
quantization. A full, unadapted BF16 expert bank uses its master weights
directly. Microbatches and checkpoint replay reuse the merged projections
and packed expert codes.

When LoRA or NoRA targets `lm_head`, the GPU token loss uses FlashRWKV2's
`pretrain_head_logprob_stats` and computes log probabilities as
`(selected - maximum) - logsum`, matching irwkv. All readout and state-passing
chunks in a forward pass share FP32 factors. Their gradients accumulate in
FP32 before a single conversion to the parameter dtype.
The input gradient reuses one FP32 copy of the merged head during backward.

Estimated execution cache size per rank for the 32-layer 34.6B model
with adapters on all six dense projections and both routed projections

| Mode | EP4 | EP8 |
| --- | ---: | ---: |
| `nvfp4_mixed` | 9.1 GiB | 7.1 GiB |
| `bf16` | 19 GiB | 12 GiB |

Both projections take BF16 inputs, accumulate in FP32, apply any per-expert
scale in FP32 and round to BF16. ReLU² runs in FP32 on the rounded up
projection and returns BF16 input to the down projection. EP dispatch
sends one input row per token and destination rank. Each rank returns
one BF16 down projection per route. The token owner combines them in
top-k slot order using FP32 fused multiply-add and rounds once to BF16.

When using Megatron's distributed optimizer, register
`RWKV7SRouterBiasCallback` even at a zero router bias update rate. Custom
training loops can call `model.update_router_bias(apply_update=step_succeeded)`
after each step. This invalidates changed execution weights when the
optimizer writes flat buffers. With `overlap_param_gather`, a cache miss
waits for the participating MCore buckets before merging or packing.

`model.cpu()`, `model.to(...)` and `model.load_state_dict(...)` discard
execution caches. The next forward rebuilds each entry on demand.
Call `model.refresh_cache()` before offloading raw parameter buffers
directly, or after refitting weights or replacing adapter buffers in place.

## Fused head metrics

Set `model.head_metrics_eos_id` to the EOS token ID before a labeled forward
to collect sums over `labels != -100`. The model uses an extra no-grad head
projection in chunks and keeps the original fused loss for backward.
Each forward replaces `model.head_metrics`. The dictionary contains
`nll_sum`, `correct_sum`, `entropy_sum` (in nats), `confidence_sum` (top-1
probability), `tokens_sum`, `eos_correct_sum` and `eos_tokens_sum` as scalar
tensors on the model device. Sum across data-parallel ranks before dividing
by the respective token counts. Set `head_metrics_eos_id` back to `None`
to disable collection.

## Chunked vocabulary readout

With no labels, the model skips AutoDeco and returns FP32 logits by default.
For a smaller readout, pass `model(tokens, head_chunk_fn=readout)`. The
callback `readout(logits, start, end)` receives FP32 logits of shape
`[end - start, vocab_size]` with offsets into the flattened batch. Return
a compact tensor with one row per token, such as
`logits.log_softmax(-1).gather(1, ids[start:end])` for flattened token IDs
of shape `[batch * time, k]`. The model restores the batch and time axes.

The readout and metrics paths use `head_chunk_size` rows per chunk, or
128 when it is zero. Backward recomputes the projection and readout.
Keep the callback free of side effects. The model copies each compact
result so a returned view can release the vocabulary projection.

## Smoke test and training

Single-GPU smoke test:

```bash
timeout 600s uv run --no-sync python -m torch.distributed.run --nproc_per_node=1 \
  examples/models/rwkv7s/train.py --profile generic \
  --config examples/models/rwkv7s/tiny-config.json \
  --low-precision-mode bf16 --mock --output runs/rwkv7s-smoke --steps 10
```

Continued pretraining from a converted RWKV-7S checkpoint (e.g. `34.6b-a3.8b`,
34.57B A3.76B, 32 layers, 224 experts, top-4, DeepEmbed 16, ROSA 128) on
8× RTX PRO 6000 uses EP=8 by default for this expert bank, with 28 routed
experts per rank, Megatron DDP, and the distributed optimizer. The command
also enables aux-loss-free router bias updates.

```bash
timeout 24h uv run --no-sync python -m torch.distributed.run --standalone --nproc_per_node=8 \
  examples/models/rwkv7s/train.py --profile pro6000x8 \
  --config HF_CHECKPOINT_DIRECTORY/config.json \
  --base HF_CHECKPOINT_DIRECTORY --full-parameter \
  --data DATA_PREFIX --seq-length 4096 \
  --router-bias-update-rate 1e-3 \
  --output runs/rwkv7s-g1m-34.6b-a3.8b --steps 10000 \
  --export-hf runs/rwkv7s-g1m-34.6b-a3.8b-hf
```

## Optimizer partition (SSO vs AdamW)

Use `megatron.bridge.recipes.rwkv7s.rwkv7s_sso_param_group` to partition
parameters according to the `dense2sparse-rwkv` SSO contract:

- **SSO**: `shared_experts.{up_proj,down_proj}.weight`,
  `experts.{up_proj,down_proj}` (per-expert matrix retraction), TimeMix
  `r_proj/k_proj/v_proj/o_proj.weight`, and `DeepEmbed.s1`.
- **AdamW**: `embed_tokens`, `lm_head`, `s_emb`, `rosa_emb`, TimeMix low-rank
  controls (`w1/w2`, `a1/a2`, `v1/v2`, `g1/g2`), norms, token shifts, 1D
  controls, FP32 `mlp.gate.weight` and `loop_gate`, `s2`, `s0`, `rosa_proj`,
  `autodeco.*`, and LoRA adapters.

## Direct HF conversion

```python
from megatron.bridge import AutoBridge

bridge = AutoBridge.from_hf_pretrained("HF_CHECKPOINT_DIRECTORY")
config = bridge.get_model_config()
config.low_precision_mode = "bf16"
config.use_te_projections = False
config.perform_initialization = False
models = bridge.get_model(config, wrap_with_ddp=False, mixed_precision_wrapper=None)
bridge.save_hf_pretrained(models, "HF_EXPORT_DIRECTORY")
```

## Tests

The parity tests use FlashInfer's native cuTile BF16, W4A16 and W8A16
runners on SM12x and require a working `tileiras` compiler.
`test_rwkv7s_weight_only_inference_after_optimizer_step` runs two AdamW
updates in BF16 and mixed NVFP4 modes, reloads the merged HF export and
compares router slots, weights and logits before and after CPU offload.
The BF16 case also trains a chunked NoRA `lm_head` and runs the exported
experts through `CuTileBf16Config` with `ReLU2`.

```bash
timeout 300s uv run --no-sync python -m pytest tests/unit_tests/models/test_rwkv7s.py -q
timeout 600s uv run --no-sync python -m pytest tests/functional_tests/test_rwkv7s.py -q
```
