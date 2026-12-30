# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bridge-managed LoRA using the layer API consumed by FlashRWKV2."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache, partial
from itertools import accumulate
from typing import Any, Self, cast
from zlib import crc32

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.utils import ensure_params_ready, get_pg_rank, get_pg_size, unwrap_model
from peft.tuners.lora.config import LoraConfig
from peft.tuners.lora.layer import Linear
from torch import nn

from megatron.bridge.peft.base import PEFT
from megatron.bridge.peft.module_matcher import ModuleMatcher
from megatron.bridge.utils.import_utils import safe_import_from


TELinear, HAVE_TE_LINEAR = safe_import_from("transformer_engine.pytorch", "Linear")
TEGroupedLinear, HAVE_TE_GROUPED_LINEAR = safe_import_from("transformer_engine.pytorch", "GroupedLinear")

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _nora_normalize_grouped_kernel(
        a: tl.tensor,
        grad: tl.tensor,
        out: tl.tensor,
        R: tl.constexpr,
        H: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ) -> None:
        e = tl.program_id(1)
        r = tl.arange(0, BLOCK_R)[:, None]
        h = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)[None, :]
        offsets = (e * R + r) * H + h
        valid = (r < R) & (h < H)
        x = tl.load(a + offsets, valid, 0).to(tl.float32)
        norm = tl.sqrt(tl.sum(x * x, axis=0))
        inv = 1.0 / (norm + 1e-6)
        y = x * inv[None, :]
        if grad is not None:
            dy = tl.load(grad + offsets, valid, 0).to(tl.float32)
            projection = tl.sum(y * dy, axis=0) / tl.where(norm > 0, norm, 1.0)
            y = dy * inv[None, :] - y * projection[None, :]
        tl.store(out + offsets, y, valid)

    @triton.jit
    def _grouped_lora_wgrad_kernel(
        grad_out: tl.tensor,
        inp: tl.tensor,
        m_indptr: tl.tensor,
        out_wgrad: tl.tensor,
        N: tl.constexpr,
        K: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        BM: tl.constexpr,
        SCALE: tl.constexpr,
    ) -> None:
        e = tl.program_id(2)
        start = tl.load(m_indptr + e)
        end = tl.load(m_indptr + e + 1)
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        k = tl.program_id(1) * BK + tl.arange(0, BK)
        acc = tl.zeros((BN, BK), dtype=tl.float32)
        for i in range(start, end, BM):
            m = i + tl.arange(0, BM)
            dy = tl.load(grad_out + m[:, None] * N + n[None, :], (m[:, None] < end) & (n[None, :] < N), 0)
            x = tl.load(inp + m[:, None] * K + k[None, :], (m[:, None] < end) & (k[None, :] < K), 0)
            if dy.dtype == tl.float32:
                acc = tl.dot(tl.trans(dy), x.to(tl.float32), acc, input_precision="tf32x3")
            elif x.dtype == tl.float32 and dy.dtype == tl.bfloat16:
                high = x.to(tl.bfloat16)
                low = (x - high.to(tl.float32)).to(tl.bfloat16)
                acc = tl.dot(tl.trans(dy), high, acc)
                acc = tl.dot(tl.trans(dy), low, acc)
            else:
                acc = tl.dot(tl.trans(dy), x, acc, input_precision="ieee")
        tl.store(out_wgrad + (e * N + n[:, None]) * K + k[None, :], acc * SCALE, (n[:, None] < N) & (k[None, :] < K))

    @triton.jit  # type: ignore[untyped-decorator]  # Triton has no type stubs.
    def _grouped_lora_dgrad_kernel(
        grad,
        weight,
        slots,
        groups,
        count,
        out,
        rows,
        K: tl.constexpr,
        N: tl.constexpr,
        SCALE: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ) -> None:
        block = tl.program_id(0)
        if block * 16 >= tl.load(count):
            return
        e = tl.load(groups + block)
        m = tl.load(slots + block * 16 + tl.arange(0, 16))
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        acc = tl.zeros((16, BN), tl.float32)
        for start in range(0, K, BK):
            k = start + tl.arange(0, BK)
            x = tl.load(grad + m[:, None] * K + k[None, :], (m[:, None] < rows) & (k[None, :] < K), 0)
            w = tl.load(weight + (e * K + k[:, None]) * N + n[None, :], (k[:, None] < K) & (n[None, :] < N), 0)
            acc = tl.dot(x.to(tl.float32), w, acc, input_precision="tf32x3")
        tl.store(out + m[:, None] * N + n[None, :], acc * SCALE, (m[:, None] < rows) & (n[None, :] < N))


def _grouped_lora_dgrad(
    dy: torch.Tensor,
    weight: torch.Tensor,
    layout: tuple[torch.Tensor, ...],
    *,
    scale: float = 1.0,
) -> torch.Tensor:
    """Multiply by the FP32 factors in their original layout without a rounded transpose."""
    rows, k = dy.shape
    n = weight.size(2)
    out = dy.new_empty((rows, n), dtype=torch.float32)
    if rows:
        padded, _, _, slots, groups = layout
        bn = 16 if n <= 16 else 128
        bk = 16 if k <= 16 else 64
        _grouped_lora_dgrad_kernel[(groups.numel(), triton.cdiv(n, bn))](
            dy, weight, slots, groups, padded[-1:], out, rows, k, n, scale, bn, bk, num_warps=1 if bn == 16 else 4
        )
    return out


def _nora_grouped(a: torch.Tensor, grad: torch.Tensor | None = None) -> torch.Tensor:
    experts, rank, width = a.shape
    out = torch.empty_like(a)
    _nora_normalize_grouped_kernel[(triton.cdiv(width, 64), experts)](
        a, grad, out, rank, width, triton.next_power_of_2(rank), 64
    )
    return out


class _GroupedNoRA(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, a: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(a)
        return _nora_grouped(a)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:
        return _nora_grouped(ctx.saved_tensors[0], grad.contiguous())


def _grouped_lora_wgrad(
    grad_out: torch.Tensor,
    inp: torch.Tensor,
    m_indptr: torch.Tensor,
    *,
    scale: float = 1.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    out_dtype = out_dtype or grad_out.dtype
    experts, n, k = m_indptr.numel() - 1, grad_out.size(1), inp.size(1)
    if not inp.size(0):
        return grad_out.new_zeros((experts, n, k), dtype=out_dtype)
    if inp.device.type == "cpu":
        offsets = m_indptr.tolist()
        with torch.autocast("cpu", enabled=False):
            return torch.stack(
                [
                    ((grad_out[start:end].float().T @ inp[start:end].float()) * scale).to(out_dtype)
                    for start, end in zip(offsets, offsets[1:])
                ]
            )
    grad = grad_out.new_empty((experts, n, k), dtype=out_dtype)
    bn, bk = (16 if n <= 16 else 32), (16 if k <= 16 else 64)
    _grouped_lora_wgrad_kernel[(triton.cdiv(n, bn), triton.cdiv(k, bk), experts)](
        grad_out.contiguous(), inp.contiguous(), m_indptr, grad, n, k, bn, bk, 32, scale
    )
    return grad


def _grouped_bf16(
    x: torch.Tensor, weight: torch.Tensor, m_indptr: torch.Tensor, *, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    from megatron.bridge.models.rwkv7s.rwkv7s_config import _flashinfer_op

    if not x.size(0):
        return x.new_empty((0, weight.size(1)), dtype=out_dtype)
    if x.device.type == "cpu":
        offsets = m_indptr.tolist()
        with torch.autocast("cpu", enabled=False):
            return torch.cat(
                [
                    F.linear(x[start:end].float(), w.float()).to(out_dtype)
                    for start, end, w in zip(offsets, offsets[1:], weight)
                    if start != end
                ]
            )
    # cuDNN caches a plan per row count. EP dispatch changes that count at every
    # layer. Bucket the allocation and leave all real expert offsets untouched.
    # cuDNN assigns the zero tail to the last expert. Slice it off before any
    # projection, loss or weight gradient can consume it.
    rows = x.size(0)
    bucket = min(2048, 1 << (rows - 1).bit_length())
    if padding := -rows % bucket:
        x = F.pad(x, (0, 0, 0, padding))
    out: torch.Tensor = _flashinfer_op("grouped_mm_bf16")(
        x.contiguous(), weight.contiguous(), m_indptr, out_dtype=out_dtype, backend="cudnn"
    )
    return out[:rows]


class _SM120GroupedLoRAFunction(torch.autograd.Function):
    """Use cuDNN ragged forward/dgrad and a single Triton grid for each factor's gradient."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        a_eff: torch.Tensor,
        b: torch.Tensor,
        m_indptr: torch.Tensor,
        scaling: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        h = _grouped_bf16(x, a_eff, m_indptr)
        need_x, need_a, need_b = ctx.needs_input_grad[:3]
        ctx.save_for_backward(
            x if need_a else None,
            h if need_b else None,
            a_eff if need_x else None,
            b if need_x or need_a else None,
            m_indptr,
        )
        ctx.scaling = scaling
        return _grouped_bf16(h, b, m_indptr, out_dtype=out_dtype).mul_(scaling)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x, h, a, b, indptr = ctx.saved_tensors
        scale = ctx.scaling
        # The BF16 path scales dY directly. For FP32 residuals only powers of two
        # can move through the BF16 cast without rounding the significand.
        if scale != 1.0 and (grad_out.dtype == torch.bfloat16 or math.frexp(scale)[0] == 0.5):
            grad_out = grad_out * scale
            scale = 1.0
        dy = grad_out.bfloat16().contiguous()
        dx = da = None
        if b is not None:
            if scale == 1.0:
                dh = _grouped_bf16(dy, b.mT, indptr)
            else:
                dh = _grouped_bf16(dy, b.mT, indptr, out_dtype=torch.float32).mul_(scale).bfloat16()
            if a is not None:
                dx = _grouped_bf16(dh, a.mT, indptr)
            if x is not None:
                da = _grouped_lora_wgrad(dh, x, indptr)
        db = _grouped_lora_wgrad(dy, h, indptr, scale=scale) if h is not None else None
        return dx, da, db, None, None, None


_WeightVersions = tuple[tuple[int, int], ...]


def _weight_versions(*tensors: torch.Tensor) -> _WeightVersions:
    """Track storage replacement and in-place optimizer updates without synchronizing the GPU."""
    return tuple((tensor.data_ptr(), tensor._version) for tensor in tensors)


def _normalize_nora_a(weight: torch.Tensor) -> torch.Tensor:
    """Column-normalize each NoRA A matrix in FP32 to match FlashRWKV2's fused kernel."""
    a = weight.float()
    return a / (a.norm(dim=-2, keepdim=True) + 1e-6)


def _lora_delta_weight(a: torch.Tensor, b: torch.Tensor, *, use_nora: bool, scaling: float) -> torch.Tensor:
    a_eff = _normalize_nora_a(a) if use_nora else a.float()
    delta = b.float() @ a_eff
    return delta if scaling == 1.0 else delta.mul_(scaling)


@torch.no_grad()
def _merge_expert_weights(
    weight: torch.Tensor, a: torch.Tensor, b: torch.Tensor, *, use_nora: bool, scaling: float
) -> torch.Tensor:
    # Match per-expert merge_into rounding when exporting BF16 weights.
    with torch.autocast(weight.device.type, enabled=False):
        merged = torch.empty_like(weight)
        for i, (ai, bi) in enumerate(zip(a.unbind(), b.unbind(), strict=True)):
            delta = _lora_delta_weight(ai, bi, use_nora=use_nora, scaling=scaling)
            merged[i] = delta.add_(weight[i])
            del delta
        return merged


class _MergedLoRAFactors(torch.autograd.Function):
    """Attach low-rank factor gradients without forming a dense weight gradient."""

    @staticmethod
    def forward(
        ctx: Any,
        output: torch.Tensor,
        x: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        scale: float,
        weight: torch.Tensor | None,
        cast_weight: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> torch.Tensor:
        if output.dtype != torch.float32:
            a, b = a.to(x.dtype), b.to(x.dtype)
        ctx.save_for_backward(x, a, b, weight)
        ctx.scale = scale
        ctx.cast_weight = cast_weight
        return output

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x, a, b, weight = ctx.saved_tensors
        x = x.reshape(-1, x.size(-1))
        dy = grad.reshape(-1, grad.size(-1))
        if ctx.scale != 1.0:
            dy = dy * ctx.scale
        if dy.dtype == torch.float32:
            with torch.autocast(dy.device.type, enabled=False):
                # The merged weight already includes the adapter scale. Only dA and dB use scaled dy.
                dx = None
                if weight is not None:
                    dx = (grad @ ctx.cast_weight(weight)).to(x.dtype)
                x = x.float()
                return grad, dx, (dy @ b).T @ x, dy.T @ (x @ a.T), None, None, None
        return grad, None, (dy @ b).T @ x, dy.T @ (x @ a.T), None, None, None


class _RWKV7LoRALinear(Linear):
    """Expose Bridge's adapter enable/disable API on a HF PEFT layer."""

    use_nora: dict[str, bool]
    _merge_on_forward: bool = False
    _merged_weight_cache: tuple[_WeightVersions, torch.Tensor] | None = None

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        # This execution copy is not a buffer and must not pin the old device.
        self._merged_weight_cache = None
        super()._apply(fn, recurse=recurse)  # type: ignore[no-untyped-call]  # PyTorch's Module._apply is untyped.
        return self

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._merged_weight_cache = None
        super()._load_from_state_dict(*args, **kwargs)

    @property
    def _adapter_enabled(self) -> bool:
        return not self.disable_adapters

    @property
    def _use_merged_weight(self) -> bool:
        return self._merge_on_forward and self._adapter_enabled and not self.merged

    def enable_adapter_layers(self) -> None:
        """Enable the adapter in fused RWKV projections."""
        self.enable_adapters(True)

    def disable_adapter_layers(self) -> None:
        """Disable the adapter in fused RWKV projections."""
        self.enable_adapters(False)

    def delta_weight(self, adapter: str = "default") -> torch.Tensor:
        """Keep the delta in FP32 for a single rounding step when merging a master."""
        a = cast(nn.Parameter, self.lora_A[adapter].weight)
        b = cast(nn.Parameter, self.lora_B[adapter].weight)
        # Direct reads bypass the owning linear modules' DDP forward pre-hooks.
        ensure_params_ready((self.base_layer.weight, a, b))
        with torch.autocast(a.device.type, enabled=False):
            return _lora_delta_weight(a, b, use_nora=self.use_nora[adapter], scaling=self.scaling[adapter])

    def get_delta_weight(self, adapter: str) -> torch.Tensor:
        """Return the base-dtype delta expected by PEFT's merge and unmerge."""
        if not getattr(self, "use_nora", {}).get(adapter, False):
            ensure_params_ready((self.base_layer.weight, self.lora_A[adapter].weight, self.lora_B[adapter].weight))
            return super().get_delta_weight(adapter)
        return self.delta_weight(adapter).to(self.get_base_layer().weight.dtype)

    def _merged_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        weight = cast(nn.Parameter, self.base_layer.weight)
        a = cast(torch.Tensor, self.lora_A["default"].weight)
        b = cast(torch.Tensor, self.lora_B["default"].weight)
        if self._merged_weight_cache is None or self._merged_weight_cache[0] != _weight_versions(weight, a, b):
            self._merged_weight_cache = None
            # Reuse one rounded copy across microbatches, including activation replay.
            with torch.inference_mode(False), torch.no_grad():
                merged = self.delta_weight().add_(weight).to(weight.dtype)
            # The gather callback can replace storage or bump a factor's version.
            self._merged_weight_cache = _weight_versions(weight, a, b), merged
        if torch.is_grad_enabled():
            if self.use_nora["default"]:
                a = _normalize_nora_a(a)
            if self.base_layer.output_fp32:
                a, b = a.float(), b.float()
        merged = self._merged_weight_cache[1]
        if self.base_layer.output_fp32 and merged.device.type == "cpu":
            # The CPU reference uses FP32 linear. Convert once for all chunks.
            merged = merged.float()
        return merged, a, b

    def _project_merged(
        self,
        x: torch.Tensor,
        weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        cast_weight: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        weight, a, b = weights
        input_weight = weight if cast_weight is not None and x.requires_grad else None
        output: torch.Tensor = self.base_layer(x.detach() if input_weight is not None else x, weight=weight)
        if torch.is_grad_enabled():
            output = _MergedLoRAFactors.apply(output, x, a, b, self.scaling["default"], input_weight, cast_weight)
        return output

    def _merged_head_projection(self) -> Callable[[torch.Tensor], torch.Tensor]:
        # Share FP32 factor nodes across all readout and state checkpoints. FlashRWKV2's
        # single-projection backward would otherwise cast the whole vocabulary per chunk.
        weights = self._merged_weights()
        if not torch.is_grad_enabled():
            return partial(self._project_merged, weights=weights)

        @cache
        def cast_weight(weight: torch.Tensor) -> torch.Tensor:
            # autograd.grad may request only dX and prune the factor branch.
            torch.autograd.Variable._execution_engine.queue_callback(cast_weight.cache_clear)
            return weight.float()

        b = weights[2]
        if b.grad_fn is not None:
            # Once dB has accumulated, release the FP32 copy even if the loss stays alive.
            b.grad_fn.register_prehook(lambda grads: cast_weight.cache_clear())
        return partial(self._project_merged, weights=weights, cast_weight=cast_weight)

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Use normalized A for direct module calls as well as fused execution."""
        if self._use_merged_weight:
            return self._project_merged(x, self._merged_weights())
        if not getattr(self, "use_nora", {}).get("default", False) or self.disable_adapters or self.merged:
            return super().forward(x, *args, **kwargs)
        ensure_params_ready((self.lora_A["default"].weight, self.lora_B["default"].weight))
        a = _normalize_nora_a(self.lora_A["default"].weight).to(x.dtype)
        b = self.lora_B["default"].weight.to(x.dtype)
        return self.base_layer(x) + F.linear(F.linear(x, a), b) * self.scaling["default"]


def _adapter_generator(device: torch.device, seed: int, *, param_idx: int, ep_rank: int) -> torch.Generator:
    # Key streams by logical parameter and EP shard, independent of DP rank.
    stream_seed = seed + 0x9E3779B97F4A7C15 * param_idx + ep_rank
    return torch.Generator(device=device).manual_seed(stream_seed % (1 << 64))


class _ContiguousGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx: object, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx: object, grad: torch.Tensor) -> torch.Tensor:
        return grad.contiguous()


class _RWKV7SGroupedLoRA(nn.Module):
    """Low-rank updates for every local expert in a packed projection."""

    def __init__(
        self,
        local_num_experts: int,
        *,
        in_features: int,
        out_features: int,
        dim: int,
        alpha: int,
        use_nora: bool,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
        base_seed: int | None = None,
        ep_rank: int = 0,
    ) -> None:
        super().__init__()
        self.local_num_experts = local_num_experts
        self.in_features = in_features
        self.out_features = out_features
        self.dim = dim
        self.alpha = alpha
        self.scaling = float(alpha) / float(dim)
        self.use_nora = use_nora
        self._adapter_enabled = True
        self.lora_A = nn.Parameter(torch.empty(local_num_experts, dim, in_features, dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.empty(local_num_experts, out_features, dim, dtype=dtype, device=device))
        generator = (
            _adapter_generator(self.lora_A.device, base_seed, param_idx=0, ep_rank=ep_rank)
            if base_seed is not None and self.lora_A.device.type != "meta"
            else None
        )
        self.reset_parameters(generator)

    def enable_adapter_layers(self) -> None:
        """Enable the routed expert updates."""
        self._adapter_enabled = True

    def disable_adapter_layers(self) -> None:
        """Disable the routed expert updates."""
        self._adapter_enabled = False

    def effective_a(self) -> torch.Tensor:
        """Return the FP32 A bank with optional per-expert column normalization."""
        return _normalize_nora_a(self.lora_A) if self.use_nora else self.lora_A.float()

    def _forward_grouped(self, x: torch.Tensor, m_indptr: torch.Tensor, *, out_dtype: torch.dtype) -> torch.Tensor:
        a = self.lora_A
        if self.use_nora and x.size(0):
            a = _GroupedNoRA.apply(a) if x.is_cuda else _normalize_nora_a(a)
        out: torch.Tensor = _SM120GroupedLoRAFunction.apply(
            x, a.to(x.dtype), self.lora_B.to(x.dtype), m_indptr, self.scaling, out_dtype
        )
        return out

    def forward(
        self,
        x: torch.Tensor,
        *,
        splits: Sequence[int] | None = None,
        offsets: torch.Tensor | None = None,
        m_indptr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the updates to expert-sorted rows given counts or start/end offsets."""
        if not self._adapter_enabled:
            return x.new_zeros((x.size(0), self.out_features))
        if m_indptr is None:
            m_indptr = offsets
        sm120 = x.is_cuda and torch.cuda.get_device_capability(x.device) >= (12, 0)
        if x.is_cuda:
            if m_indptr is None:
                assert splits is not None
                m_indptr = torch.tensor(list(accumulate(splits, initial=0)), dtype=torch.int32, device=x.device)
            m_indptr = m_indptr.to(dtype=torch.int32, device=x.device).contiguous()
            if sm120 and triton is not None and x.dtype == torch.bfloat16:
                from megatron.bridge.models.rwkv7s.rwkv7s_config import _flashinfer_op

                if _flashinfer_op("grouped_mm_bf16") is not None:
                    return self._forward_grouped(x, m_indptr, out_dtype=x.dtype)
        if x.size(0) == 0:
            zero = (self.lora_A.sum() + self.lora_B.sum()) * 0 + x.sum()
            return x.new_zeros((0, self.out_features)) + zero.to(x.dtype)

        a = self.effective_a().to(x.dtype)
        b = self.lora_B.to(x.dtype)
        if x.is_cuda and not sm120 and hasattr(torch, "_grouped_mm"):
            assert m_indptr is not None
            offs = m_indptr[1:]
            # Grouped GEMM requires 16-byte row strides, including in backward.
            alignment = 16 // x.element_size()
            in_pad, rank_pad, out_pad = (
                -width % alignment for width in (self.in_features, self.dim, self.out_features)
            )
            x = F.pad(x, (0, in_pad)) if in_pad else x.contiguous()
            if in_pad or rank_pad:
                a = F.pad(a, (0, in_pad, 0, rank_pad))
            if rank_pad or out_pad:
                b = F.pad(b, (0, rank_pad, 0, out_pad))
            h = _ContiguousGrad.apply(torch._grouped_mm(x, a.transpose(1, 2), offs=offs))
            out = _ContiguousGrad.apply(torch._grouped_mm(h, b.transpose(1, 2), offs=offs))
            return out[:, : self.out_features] * self.scaling

        if splits is not None:
            boundaries = list(accumulate(splits, initial=0))
        else:
            assert m_indptr is not None
            boundaries = m_indptr.tolist()
        return torch.cat(
            [
                F.linear(F.linear(x[start:end], a[i]), b[i]) * self.scaling
                for i, (start, end) in enumerate(zip(boundaries, boundaries[1:]))
                if start != end
            ]
        )

    def delta_weight(self, expert_idx: int | None = None) -> torch.Tensor:
        """Materialize the FP32 delta for one expert or the entire local bank."""
        if expert_idx is None:
            return torch.bmm(self.lora_B.float(), self.effective_a()) * self.scaling
        return _lora_delta_weight(
            self.lora_A[expert_idx], self.lora_B[expert_idx], use_nora=self.use_nora, scaling=self.scaling
        )

    def merge_into(self, experts: nn.Module, name: str, merge: Callable[[torch.Tensor, torch.Tensor], object]) -> None:
        """Apply each local delta, delegating ownership and repacking to sharded experts."""
        projection = getattr(experts, f"{name}_proj")
        weights = (projection,) if isinstance(projection, torch.Tensor) else projection.parameters()
        ensure_params_ready((self.lora_A, self.lora_B, *weights))
        with torch.autocast(self.lora_A.device.type, enabled=False):
            merge_lora = getattr(experts, "merge_lora_and_refresh", None)
            if merge_lora is not None:
                merge_lora(name, self, merge)
                return
            for i in range(self.local_num_experts):
                merge(_expert_weight(projection, i), self.delta_weight(i))

    def sample_delta(self, offsets_1d: torch.Tensor) -> torch.Tensor:
        """Evaluate flattened delta coordinates for each expert using only the factors."""
        offsets_1d = offsets_1d.to(device=self.lora_A.device, dtype=torch.long)
        rows, cols = offsets_1d // self.in_features, offsets_1d % self.in_features
        b = self.lora_B[:, rows, :].float()
        a = self.effective_a()[:, :, cols].transpose(1, 2)
        return (b * a).sum(dim=-1) * self.scaling

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Resample each A matrix and zero the B bank."""
        for i in range(self.local_num_experts):
            nn.init.kaiming_uniform_(self.lora_A[i], a=math.sqrt(5), generator=generator)
        nn.init.zeros_(self.lora_B)


def _expert_weight(projection: nn.Module | torch.Tensor, expert_idx: int) -> torch.Tensor:
    return (
        projection[expert_idx] if isinstance(projection, torch.Tensor) else getattr(projection, f"weight{expert_idx}")
    )


def stochastic_round_to_bf16(tensor: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Stochastically round FP32 values to adjacent BF16 values, saturating finite overflow."""
    fp32 = tensor.float().contiguous()
    bits = fp32.view(torch.int32)
    magnitude = bits & 0x7FFFFFFF
    noise = torch.randint(1 << 16, bits.shape, dtype=torch.int32, device=bits.device, generator=generator)
    max_finite_bf16 = 0x7F7F0000
    rounded = (magnitude.clamp_max(max_finite_bf16) + noise).clamp_max_(max_finite_bf16)
    # A discarded tail of r bits rounds away from zero with probability r / 2**16
    # on either side of zero. Preserve the sign and keep every NaN encoding a NaN.
    inf = 0x7F800000
    magnitude = torch.where(magnitude < inf, rounded, magnitude)
    high_bits = (magnitude >> 16) | ((bits >> 16) & 0x8000)
    nan_without_payload = (magnitude > inf) & (magnitude < inf + (1 << 16))
    high_bits = high_bits | (nan_without_payload.to(torch.int32) << 6)
    return high_bits.to(torch.int16).view(torch.bfloat16)


@torch.no_grad()
def merge_and_reset_lora_adapters(
    model: nn.Module | list[nn.Module], *, stochastic_rounding: bool = True, seed: int = 0
) -> tuple[list[nn.Parameter], dict[str, float]]:
    """Merge RWKV adapters in place and return the reset factors and delta statistics.

    The caller can use the returned parameters to clear optimizer state for the
    freshly initialized adapters. Expert weights are merged one matrix at a time.
    """
    reset_params: list[nn.Parameter] = []
    stats = {"num_dense_merged": 0.0, "num_expert_modules_merged": 0.0}
    norms: dict[str, dict[tuple[torch.device, dist.ProcessGroup | None], torch.Tensor]] = {"dense": {}, "expert": {}}

    def merge(
        weight: torch.Tensor,
        delta: torch.Tensor,
        kind: str,
        gen: torch.Generator,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        base = weight.float()
        delta_l2 = torch.linalg.vector_norm(delta)
        base_l2 = torch.linalg.vector_norm(base)
        max_abs = torch.maximum(delta.amax(), -delta.amin())
        values = norms[kind]
        key = (weight.device, group)
        if key in values:
            running = values[key]
            running[0].add_(delta_l2.square())
            running[1].add_(base_l2.square())
            running[2].copy_(torch.maximum(running[2], max_abs))
        else:
            values[key] = torch.stack((delta_l2.square(), base_l2.square(), max_abs))
        merged = base + delta
        weight.copy_(
            stochastic_round_to_bf16(merged, gen) if stochastic_rounding and weight.dtype == torch.bfloat16 else merged
        )

    param_idx = 0
    for chunk in unwrap_model(model if isinstance(model, list) else [model]):
        for module in chunk.modules():
            if isinstance(module, _RWKV7LoRALinear):
                module._merged_weight_cache = None
                base_layer = module.get_base_layer()
                weight = cast(nn.Parameter, base_layer.weight)
                gen = _adapter_generator(weight.device, seed, param_idx=param_idx, ep_rank=0)
                a = cast(nn.Parameter, module.lora_A["default"].weight)
                b = cast(nn.Parameter, module.lora_B["default"].weight)
                if "default" in module.merged_adapters:
                    module.merged_adapters.remove("default")
                else:
                    delta = module.delta_weight()
                    merge_delta = getattr(base_layer, "merge_delta_and_refresh", None)
                    if merge_delta is not None:
                        group = getattr(base_layer, "master_group", None)
                        merge_delta(delta, partial(merge, kind="dense", gen=gen, group=group))
                    else:
                        merge(weight, delta, "dense", gen)
                    stats["num_dense_merged"] += 1
                nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=gen)
                nn.init.zeros_(b)
                reset_params.extend((a, b))
                param_idx += 1
                continue

            merged_experts = False
            for name in ("up", "down"):
                lora = getattr(module, f"{name}_lora", None)
                if not isinstance(lora, _RWKV7SGroupedLoRA):
                    continue
                ep_rank = get_pg_rank(getattr(module, "ep_group", None))
                gen = _adapter_generator(lora.lora_A.device, seed, param_idx=param_idx, ep_rank=ep_rank)
                group = getattr(module, "master_group", None)
                lora.merge_into(module, name, partial(merge, kind="expert", gen=gen, group=group))
                lora.reset_parameters(generator=gen)
                reset_params.extend((lora.lora_A, lora.lora_B))
                param_idx += 1
                merged_experts = True
            stats["num_expert_modules_merged"] += float(merged_experts)

    for kind, devices in norms.items():
        delta_sq = base_sq = max_abs = 0.0
        for (_, group), values in devices.items():
            if group is not None:
                dist.all_reduce(values[:2], group=group)
                dist.all_reduce(values[2:], op=dist.ReduceOp.MAX, group=group)
            d, w, m = values.tolist()
            delta_sq += d
            base_sq += w
            max_abs = max(max_abs, m)
        stats[f"{kind}_delta_rel_l2"] = math.sqrt(delta_sq) / max(math.sqrt(base_sq), 1e-12)
        stats[f"{kind}_delta_max_abs"] = max_abs
    return reset_params, stats


@dataclass
class RWKV7LoRA(PEFT, ModuleMatcher):
    """LoRA for fused TimeMix and ChannelMix projections.

    Uses the existing PEFT dependency's LoraLayer contract so FlashRWKV2 sees
    the base weight, A, B, and scaling independently. Dropout is zero because
    the fused training API does not implement LoRA dropout.
    """

    target_modules: list[str] = field(default_factory=lambda: ["r_proj", "k_proj", "v_proj", "o_proj", "key", "value"])
    dim: int = 32
    alpha: int = 32
    use_nora: bool = False

    def transform(self, module: nn.Module, name: str | None = None, prefix: str | None = None) -> nn.Module:
        """Replace selected bias-free projections with FlashRWKV2-compatible LoRA."""
        if isinstance(module, _RWKV7LoRALinear) or self.match(module, name, prefix) is None:
            return module
        if isinstance(module, nn.Linear):
            has_bias = module.bias is not None
        elif HAVE_TE_LINEAR and isinstance(module, TELinear):
            has_bias = module.use_bias
        elif HAVE_TE_GROUPED_LINEAR and isinstance(module, TEGroupedLinear):
            return module  # Routed experts use the same projection names as shared experts.
        else:
            raise ValueError("RWKV7LoRA targets must be nn.Linear or Transformer Engine Linear projections.")
        if has_bias:
            raise ValueError("RWKV7LoRA targets must be bias-free projections.")
        module.requires_grad_(False)
        result = _RWKV7LoRALinear(
            module,
            adapter_name="default",
            config=LoraConfig(r=self.dim, lora_alpha=self.alpha, lora_dropout=0.0, init_lora_weights=True),
            r=self.dim,
            lora_alpha=self.alpha,
        )
        result.use_nora = {"default": self.use_nora}
        return result

    def merge_and_reset_lora_adapters(
        self, model: nn.Module | list[nn.Module], *, stochastic_rounding: bool = True, seed: int = 0
    ) -> tuple[list[nn.Parameter], dict[str, float]]:
        """Apply a ReLoRA step and return the reset factors and delta statistics."""
        return merge_and_reset_lora_adapters(model, stochastic_rounding=stochastic_rounding, seed=seed)


@dataclass
class RWKV7SLoRA(RWKV7LoRA):
    """LoRA/NoRA for RWKV-7S with optional routed expert and router training.

    Targets TimeMix ``r_proj/k_proj/v_proj/o_proj`` and
    ``shared_experts.{up_proj,down_proj}`` with native or Transformer Engine base projections.
    """

    target_modules: list[str] = field(
        default_factory=lambda: ["r_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]
    )
    expert_dim: int = 0
    expert_alpha: int | None = None
    train_router: bool = False

    def __post_init__(self) -> None:
        if self.expert_dim < 0:
            raise ValueError("expert_dim must be nonnegative.")
        if self.expert_dim > 0 and self.expert_alpha is not None and self.expert_alpha <= 0:
            raise ValueError("expert_alpha must be positive when expert adapters are enabled.")

    def transform(self, module: nn.Module, name: str | None = None, prefix: str | None = None) -> nn.Module:
        """Add grouped expert adapters and optionally train the FP32 router weight."""
        from megatron.bridge.models.rwkv7s.modeling_rwkv7s import (
            _FlashInferNVFP4Experts,
            _FlashInferNVFP4Linear,
            _FlashRWKV7SLinear,
            _NativeRwkv7sExperts,
            _Rwkv7sEPExperts,
        )

        if isinstance(module, (_FlashInferNVFP4Linear, _FlashInferNVFP4Experts)) and module.prepack_frozen_weights:
            module.requires_grad_(False)
            module.refresh_nvfp4_cache()
        if (
            self.train_router
            and name == "gate"
            and hasattr(module, "e_score_correction_bias")
            and hasattr(module, "weight")
        ):
            module.weight.requires_grad_(True)
            return module
        if self.expert_dim > 0 and name == "experts":
            from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sExperts

            if isinstance(module, Rwkv7sExperts):
                module = _NativeRwkv7sExperts(module, None, ep_all_to_all_fp8=False)
            if isinstance(module, _Rwkv7sEPExperts):
                ep_size = get_pg_size(module.ep_group)
                ep_rank = get_pg_rank(module.ep_group)
                for projection in ("up", "down"):
                    adapter_name = f"{projection}_lora"
                    adapter = getattr(module, adapter_name)
                    base_proj = getattr(module, f"{projection}_proj")
                    base_proj.requires_grad_(False)
                    if adapter is None:
                        weight = _expert_weight(base_proj, 0)
                        path = f"{prefix}.{name}.{projection}"
                        adapter = _RWKV7SGroupedLoRA(
                            module.local_num_experts,
                            in_features=weight.size(1),
                            out_features=weight.size(0),
                            dim=self.expert_dim,
                            alpha=self.expert_alpha if self.expert_alpha is not None else self.expert_dim,
                            use_nora=self.use_nora,
                            device=weight.device,
                            dtype=torch.float32
                            if module.native_nvfp4_lora or module.native_nvfp4_edge
                            else weight.dtype,
                            base_seed=torch.initial_seed() + crc32(path.encode()),
                            ep_rank=ep_rank,
                        )
                        setattr(module, adapter_name, adapter)
                    for param in adapter.parameters():
                        if module.native_nvfp4_lora or module.native_nvfp4_edge:
                            mark_keep_in_fp32(param)
                        param.requires_grad_(True)
                        if ep_size > 1:
                            param.allreduce = False
                return module
        result = super().transform(module, name, prefix)
        if isinstance(result, _RWKV7LoRALinear):
            if name == "lm_head" and isinstance(module, nn.Linear) and getattr(module, "_rwkv7s_weight_only", False):
                result.base_layer = _FlashRWKV7SLinear(module, output_fp32=True)
            result._merge_on_forward = isinstance(result.base_layer, _FlashRWKV7SLinear)
        return result
