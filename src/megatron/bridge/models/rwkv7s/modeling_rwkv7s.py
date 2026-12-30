# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Megatron training interface around the canonical HF RWKV-7S computation."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from functools import cache, partial
from itertools import accumulate
from types import MethodType
from typing import TYPE_CHECKING, Any, Self, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import mpu
from megatron.core.dist_checkpointing.mapping import ShardedStateDict, ShardedTensor
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import (
    convert_module_to_dtype_except_fp32_marked,
    mark_keep_in_fp32,
)
from megatron.core.utils import ensure_params_ready, get_pg_rank, get_pg_size, make_sharded_tensor_for_checkpoint
from torch.utils.checkpoint import checkpoint

from megatron.bridge.models.rwkv7.modeling_rwkv7 import _RWKV7ReplicaBase
from megatron.bridge.models.rwkv7s.rwkv7s_config import RWKV7SLowPrecisionMode, RWKV7SModelConfig, _flashinfer_op
from megatron.bridge.utils.common_utils import extract_expert_number_from_param


if TYPE_CHECKING:
    from transformer_engine.common.recipe import Recipe
    from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sExperts, Rwkv7sFeedForward

    from megatron.bridge.peft.rwkv7 import _RWKV7SGroupedLoRA, _WeightVersions

try:
    from transformer_engine.pytorch import Linear as _TELinearBase
except ImportError:
    _TELinearBase = torch.nn.Module

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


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
    if precision in ("nvfp4_mixed", "nvfp4_all"):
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


class _FlashRWKV7SLinear(torch.nn.Linear):
    """Use the same BF16 projection and accumulation order as RWKV-7S decoding."""

    def __init__(self, linear: torch.nn.Linear, *, output_fp32: bool = False) -> None:
        super().__init__(linear.in_features, linear.out_features, bias=False, device="meta", dtype=linear.weight.dtype)
        self.weight = linear.weight
        self.output_fp32 = output_fp32

    @torch.no_grad()
    def merge_delta_and_refresh(self, delta: torch.Tensor, merge: _MergeWeight) -> None:
        """Add the FP32 adapter delta before rounding the master back to BF16."""
        merge(self.weight, delta)

    def forward(self, x: torch.Tensor, *, weight: torch.Tensor | None = None) -> torch.Tensor:
        """Project with the master or a merged adapter weight."""
        from transformers.integrations.flash_rwkv2 import load_flash_rwkv2

        weight = self.weight if weight is None else weight
        if x.device.type == "cpu":
            if self.output_fp32:
                with torch.autocast("cpu", enabled=False):
                    return F.linear(x.float(), weight.float())
            return F.linear(x, weight)
        flash = load_flash_rwkv2()
        project = flash.pretrain_head_linear_bf16 if self.output_fp32 else flash.pretrain_tmix_projection_bf16
        output: torch.Tensor = project(x, weight)
        return output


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


_RECOMPUTING = ContextVar("rwkv7s_checkpoint_recomputing", default=False)


@contextmanager
def _recompute_context() -> Iterator[None]:
    token = _RECOMPUTING.set(True)
    try:
        yield
    finally:
        _RECOMPUTING.reset(token)


@contextmanager
def _wkv_context(interval: int, *, suppress: bool | None = None) -> Iterator[None]:
    from transformers.integrations.flash_rwkv2 import load_flash_rwkv2

    flash_rwkv2 = load_flash_rwkv2()
    boundary = getattr(flash_rwkv2, "tmix_wkv7_suppress_boundary_save", None)
    checkpoint_interval = getattr(flash_rwkv2, "tmix_wkv7_checkpoint_interval", None)
    with (
        boundary(suppress) if suppress is not None and boundary else nullcontext(),
        checkpoint_interval(interval) if interval != 16 and checkpoint_interval else nullcontext(),
        _recompute_context() if suppress is False else nullcontext(),
    ):
        yield


def _checkpoint_contexts(
    wkv_checkpoint_interval: int = 16,
) -> tuple[AbstractContextManager[None], AbstractContextManager[None]]:
    return _wkv_context(wkv_checkpoint_interval, suppress=True), _wkv_context(wkv_checkpoint_interval, suppress=False)


_FP8_WIRE_DTYPE = torch.float8_e4m3fn
_FP8_WIRE_MAX = torch.finfo(_FP8_WIRE_DTYPE).max
_FP8_SCALE_MIN = 1e-30


if triton is not None:

    @triton.jit
    def _relu_squared_grad(dy, activated, out, size, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        y = tl.load(activated + i, i < size, 0.0)
        grad = tl.load(dy + i, i < size, 0.0)
        tl.store(out + i, grad * (2.0 * tl.sqrt(y)), i < size)

    @triton.jit  # type: ignore[untyped-decorator]  # Triton has no type stubs.
    def _head_ce_backward(
        logits: tl.tensor,
        targets: tl.tensor,
        maximum: tl.tensor,
        logsum: tl.tensor,
        grad: tl.tensor,
        WIDTH: tl.constexpr,
        GRAD_R: tl.constexpr,
        BLOCK: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        tiles = tl.cdiv(WIDTH, BLOCK)
        row = (pid // tiles).to(tl.int64)
        col = (pid % tiles) * BLOCK + tl.arange(0, BLOCK)
        target = tl.load(targets + row)
        ptr = logits + row * WIDTH + col
        x = tl.load(ptr, col < WIDTH, 0.0)
        prob = tl.extra.cuda.libdevice.exp((x - tl.load(maximum + row)) - tl.load(logsum + row))
        dx = tl.load(grad + row * GRAD_R) * (prob - (col == target).to(tl.float32))
        tl.store(ptr, tl.where(target == -100, 0.0, dx), col < WIDTH)

    @triton.jit
    def _scatter_grouped_scales(
        sf: tl.tensor, sf_rows: tl.tensor, out: tl.tensor, rows: tl.tensor, WIDTH: tl.constexpr, BLOCK: tl.constexpr
    ) -> None:
        # CUTLASS layout [M // 128, K // 64, 32, 4, 4] for blocks of 16 values.
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = idx // WIDTH
        col = idx % WIDTH
        valid = row < rows
        m = tl.load(sf_rows + row, valid, 0)
        offset = (m // 128) * (128 * WIDTH) + (col // 4) * 512 + (m % 32) * 16 + (m % 128 // 32) * 4 + col % 4
        tl.store(out + offset, tl.load(sf + idx, valid, 0), valid)

    @triton.jit
    def _pack_fp8_blocks(rows, values, scales, WIDTH: tl.constexpr, STRIDE_R: tl.constexpr, STRIDE_H: tl.constexpr):
        pid = tl.program_id(0)
        row = (pid // (WIDTH // 128)).to(tl.int64)
        block = pid % (WIDTH // 128)
        columns = 128 * block + tl.arange(0, 128)
        elems = tl.load(rows + row * STRIDE_R + columns * STRIDE_H).to(tl.float32)
        scale = tl.maximum(tl.div_rn(tl.max(tl.abs(elems), axis=0), 448.0), 1e-30)
        normalized = elems * tl.div_rn(1.0, scale)
        # Force the direct FP32 conversion. Triton's SM89 cast can round
        # via FP16, which changes FP8 codes near quantization boundaries.
        quantized = tl.inline_asm_elementwise(
            "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;",
            constraints="=h,f,f",
            args=[normalized],
            dtype=tl.float8e4nv,
            is_pure=True,
            pack=2,
        )
        tl.store(values + row * (WIDTH + 4 * (WIDTH // 128)) + columns, quantized)
        tl.store(scales + row * (WIDTH // 4 + WIDTH // 128) + block, scale)

    @triton.jit
    def _unpack_fp8_blocks(values, scales, rows, WIDTH: tl.constexpr, STRIDE_R: tl.constexpr):
        pid = tl.program_id(0)
        row = (pid // (WIDTH // 128)).to(tl.int64)
        block = pid % (WIDTH // 128)
        columns = 128 * block + tl.arange(0, 128)
        elems = tl.load(values + row * STRIDE_R + columns).to(tl.float32)
        scale = tl.load(scales + row * (STRIDE_R // 4) + block)
        tl.store(rows + row * WIDTH + columns, elems * scale)

    @triton.jit
    def _weighted_precombine_forward(
        local_out: tl.tensor,
        route_weights: tl.tensor,
        order: tl.tensor,
        offsets: tl.tensor,
        combined: tl.tensor,
        WIDTH: tl.constexpr,
        OUT_R: tl.constexpr,
        OUT_H: tl.constexpr,
        WEIGHT_R: tl.constexpr,
        FUSE_WEIGHTS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ) -> None:
        row = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        start = tl.load(offsets + row)
        end = tl.load(offsets + row + 1)
        acc = tl.zeros((BLOCK_H,), tl.float32)
        for i in range(start, end):
            route = tl.load(order + i)
            out = tl.load(local_out + route * OUT_R + h * OUT_H, h < WIDTH, 0).to(tl.float32)
            if route_weights is None:
                acc += out
            else:
                weight = tl.load(route_weights + route * WEIGHT_R).to(tl.float32)
                acc = tl.fma(out, weight, acc) if FUSE_WEIGHTS else acc + out * weight
        tl.store(combined + row * WIDTH + h, acc, h < WIDTH)

    @triton.jit
    def _weighted_precombine_backward(
        grad_combined,
        local_out,
        route_weights,
        recv_indices,
        grad_local,
        grad_weights,
        WIDTH: tl.constexpr,
        GRAD_R: tl.constexpr,
        GRAD_H: tl.constexpr,
        OUT_R: tl.constexpr,
        OUT_H: tl.constexpr,
        WEIGHT_R: tl.constexpr,
        INDEX_R: tl.constexpr,
        NEED_LOCAL: tl.constexpr,
        NEED_WEIGHT: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        route = tl.program_id(0).to(tl.int64)
        row = tl.load(recv_indices + route * INDEX_R).to(tl.int64)
        columns = tl.arange(0, BLOCK_H)
        if NEED_LOCAL:
            weight = tl.load(route_weights + route * WEIGHT_R).to(tl.float32)
        if NEED_WEIGHT:
            dot = tl.full((BLOCK_H,), 0.0, tl.float32)
        for tile in range(tl.cdiv(WIDTH, BLOCK_H)):
            h = tile * BLOCK_H + columns
            grad = tl.load(grad_combined + row * GRAD_R + h * GRAD_H, h < WIDTH, 0).to(tl.float32)
            if NEED_LOCAL:
                tl.store(grad_local + route * WIDTH + h, grad * weight, h < WIDTH)
            if NEED_WEIGHT:
                out = tl.load(local_out + route * OUT_R + h * OUT_H, h < WIDTH, 0).to(tl.float32)
                dot += grad * out
        if NEED_WEIGHT:
            tl.store(grad_weights + route, tl.sum(dot, axis=0))


class _MergedHeadCrossEntropy(torch.autograd.Function):
    """Use FlashRWKV2's inference reduction without changing the merged projection's backward."""

    @staticmethod
    def forward(
        ctx: Any, logits: torch.Tensor, targets: torch.Tensor, maximum: torch.Tensor, logsum: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(logits, targets, maximum, logsum)
        ignored = targets == -100
        selected = logits.gather(1, targets.masked_fill(ignored, 0)[:, None]).squeeze(1)
        return selected.sub_(maximum).sub_(logsum).neg_().masked_fill_(ignored, 0.0)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        # _head_readout checkpoints this chunk. Its freshly replayed logits are
        # private to the loss, so reuse their storage for the FP32 gradient.
        logits, targets, maximum, logsum = ctx.saved_tensors
        rows, width = logits.shape
        block = 1024
        _head_ce_backward[(rows * triton.cdiv(width, block),)](
            logits, targets, maximum, logsum, grad, width, grad.stride(0), block
        )
        return logits, None, None, None


@cache
def _has_triton_fp8(device: torch.device) -> bool:
    # Triton's NVIDIA backend supports the E4M3FN conversion starting at SM89.
    return triton is not None and torch.cuda.get_device_capability(device) >= (8, 9)


def _pack_fp8_rows(rows: torch.Tensor) -> torch.Tensor:
    num_rows, width = rows.shape
    block_size = width if width % 128 else 128
    num_blocks = width // block_size
    if num_rows == 0:
        return rows.new_empty((0, width + 4 * num_blocks), dtype=torch.uint8)
    if rows.is_cuda and width % 128 == 0 and rows.dtype in (torch.bfloat16, torch.float32):
        if _has_triton_fp8(rows.device):
            packed = rows.new_empty((num_rows, width + 4 * num_blocks), dtype=torch.uint8)
            values = packed[:, :width].view(_FP8_WIRE_DTYPE)
            scales = packed[:, width:].view(torch.float32)
            _pack_fp8_blocks[(num_rows * num_blocks,)](rows, values, scales, width, *rows.stride(), num_warps=4)
            return packed
    work_dtype = rows.dtype if rows.dtype in (torch.bfloat16, torch.float32) else torch.float32
    blocks = rows.reshape(num_rows, num_blocks, block_size).to(work_dtype)
    scales = (blocks.abs().amax(dim=-1).float() / _FP8_WIRE_MAX).clamp_min_(_FP8_SCALE_MIN)
    inv_scales = (1.0 / scales).to(work_dtype).unsqueeze(-1)
    values = (blocks * inv_scales).to(_FP8_WIRE_DTYPE).reshape(num_rows, width)
    return torch.cat((values.view(torch.uint8), scales.view(torch.uint8)), dim=1)


def _unpack_fp8_rows(packed: torch.Tensor, width: int, dtype: torch.dtype) -> torch.Tensor:
    if packed.size(0) == 0:
        return packed.new_empty((0, width), dtype=dtype)
    scale_bytes = packed[:, width:]
    if packed.is_cuda and packed.is_contiguous() and width % 128 == 0 and dtype in (torch.bfloat16, torch.float32):
        if _has_triton_fp8(packed.device):
            rows = packed.new_empty((packed.size(0), width), dtype=dtype)
            values = packed[:, :width].view(_FP8_WIRE_DTYPE)
            _unpack_fp8_blocks[(packed.size(0) * (width // 128),)](
                values, scale_bytes.view(torch.float32), rows, width, packed.stride(0), num_warps=4
            )
            return rows
    if width % 4:
        # A dtype view requires aligned row strides and storage offset.
        scale_bytes = scale_bytes.clone(memory_format=torch.contiguous_format)
    work_dtype = dtype if dtype in (torch.bfloat16, torch.float32) else torch.float32
    scales = scale_bytes.view(torch.float32).to(work_dtype)
    values = packed[:, :width].view(_FP8_WIRE_DTYPE).to(work_dtype).reshape(packed.size(0), scales.size(1), -1)
    return (values * scales.unsqueeze(-1)).reshape(packed.size(0), width).to(dtype)


@cache
def _ep_comm_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)  # type: ignore[no-untyped-call]  # PyTorch's Stream constructor is untyped.


def _all_to_all_single(
    recv: torch.Tensor,
    send: torch.Tensor,
    recv_splits: list[int],
    send_splits: list[int],
    group: dist.ProcessGroup,
    comm_stream: torch.cuda.Stream | None = None,
) -> None:
    if comm_stream is None:
        dist.all_to_all_single(recv, send, recv_splits, send_splits, group=group)
        return
    compute_stream = torch.cuda.current_stream(send.device)
    comm_stream.wait_stream(compute_stream)
    send.record_stream(comm_stream)
    recv.record_stream(comm_stream)
    with torch.cuda.stream(comm_stream):
        # Keep all allocations on compute_stream so PyTorch does not maintain
        # a separate caching allocator pool for comm_stream.
        work = cast(
            dist.Work, dist.all_to_all_single(recv, send, recv_splits, send_splits, group=group, async_op=True)
        )
        work.block_current_stream()


def _all_to_all_rows(
    rows: torch.Tensor,
    recv_splits: list[int],
    send_splits: list[int],
    group: dist.ProcessGroup,
    *,
    fp8: bool,
    comm_stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    with torch.no_grad():
        send = _pack_fp8_rows(rows) if fp8 else rows.contiguous()
        recv = send.new_empty(sum(recv_splits), send.size(1))
        _all_to_all_single(recv, send, recv_splits, send_splits, group, comm_stream)
        if comm_stream is not None:
            return recv
        return _unpack_fp8_rows(recv, rows.size(1), rows.dtype) if fp8 else recv


def _exchange_dispatch(
    rows: torch.Tensor,
    weights: torch.Tensor | None,
    send_unique_splits: list[int],
    recv_unique_splits: list[int],
    send_route_splits: list[int],
    recv_route_splits: list[int],
    group: dist.ProcessGroup,
    *,
    fp8: bool,
    comm_stream: torch.cuda.Stream | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    recv_weights = None
    if weights is not None:
        weights = weights.contiguous()
        recv_weights = weights.new_empty(sum(recv_route_splits))
        _all_to_all_single(recv_weights, weights, recv_route_splits, send_route_splits, group, comm_stream)
    recv_rows = _all_to_all_rows(rows, recv_unique_splits, send_unique_splits, group, fp8=fp8, comm_stream=comm_stream)
    return recv_rows, recv_weights


class _DispatchAllToAll(torch.autograd.Function):
    """Exchange route weights and rows together in autograd to fix collective ordering on empty ranks."""

    @staticmethod
    def forward(
        ctx: Any,
        rows: torch.Tensor,
        weights: torch.Tensor | None,
        send_unique_splits: list[int],
        recv_unique_splits: list[int],
        send_route_splits: list[int],
        recv_route_splits: list[int],
        group: dist.ProcessGroup,
        fp8: bool,
        fp8_combine: bool = False,
        pre_dispatched: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        ctx.group = group
        ctx.fp8 = fp8
        ctx.fp8_combine = fp8_combine
        ctx.send_unique_splits, ctx.recv_unique_splits = send_unique_splits, recv_unique_splits
        ctx.send_route_splits, ctx.recv_route_splits = send_route_splits, recv_route_splits
        if pre_dispatched is not None:
            recv_rows, recv_weights = pre_dispatched
            weights_view = recv_weights.view_as(recv_weights) if recv_weights is not None else None
            return recv_rows.view_as(recv_rows), weights_view
        return _exchange_dispatch(
            rows, weights, send_unique_splits, recv_unique_splits, send_route_splits, recv_route_splits, group, fp8=fp8
        )

    @staticmethod
    def backward(
        ctx: Any, grad_rows: torch.Tensor | None, grad_weights: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        rows: torch.Tensor | None = None
        if ctx.needs_input_grad[0] and grad_rows is not None:
            send_rows = grad_rows.to(torch.bfloat16) if ctx.fp8 and not ctx.fp8_combine else grad_rows
            rows = _all_to_all_rows(
                send_rows, ctx.send_unique_splits, ctx.recv_unique_splits, ctx.group, fp8=ctx.fp8_combine
            ).to(grad_rows.dtype)
        weights: torch.Tensor | None = None
        if ctx.needs_input_grad[1] and grad_weights is not None:
            weights = grad_weights.new_empty(sum(ctx.send_route_splits))
            dist.all_to_all_single(
                weights, grad_weights.contiguous(), ctx.send_route_splits, ctx.recv_route_splits, group=ctx.group
            )
        return rows, weights, None, None, None, None, None, None, None, None


def _reduce_routes(
    rows: torch.Tensor,
    weights: torch.Tensor | None,
    order: torch.Tensor,
    offsets: torch.Tensor,
    *,
    fuse_weights: bool = False,
) -> torch.Tensor:
    num_unique, width = offsets.numel() - 1, rows.size(1)
    combined = rows.new_empty((num_unique, width))
    _weighted_precombine_forward[(num_unique, triton.cdiv(width, 256))](
        rows,
        weights,
        order,
        offsets,
        combined,
        width,
        *rows.stride(),
        weights.stride(0) if weights is not None else 0,
        fuse_weights,
        256,
        enable_fp_fusion=False,
    )
    return combined


class _GatherRoutes(torch.autograd.Function):
    """Reuse the combine order for dgrad instead of scattering with BF16 atomics."""

    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, indices: torch.Tensor, order: torch.Tensor, offsets: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(order, offsets)
        return x.index_select(0, indices)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        return _reduce_routes(grad, None, *ctx.saved_tensors), None, None, None


def _route_layout(indices: torch.Tensor, num_unique: int) -> tuple[torch.Tensor, torch.Tensor]:
    sorted_indices, order = indices.sort(stable=True)
    return order, _expert_offsets(sorted_indices, num_unique)


def _gather_routes(
    x: torch.Tensor, indices: torch.Tensor, layout: tuple[torch.Tensor, torch.Tensor] | None = None
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    if triton is None or not x.is_cuda or not x.size(0):
        return x.index_select(0, indices), layout
    layout = layout or _route_layout(indices, x.size(0))
    return _GatherRoutes.apply(x, indices, *layout), layout


class _WeightedPreCombine(torch.autograd.Function):
    """Reduce each token in stable route order, rounding only the final FP32 sum."""

    @staticmethod
    def forward(
        ctx: Any,
        local_out: torch.Tensor,
        route_weights: torch.Tensor,
        recv_indices: torch.Tensor,
        num_unique: int,
        layout: tuple[torch.Tensor, torch.Tensor] | None = None,
        fuse_weights: bool = False,
    ) -> torch.Tensor:
        ctx.save_for_backward(local_out, route_weights, recv_indices)
        width = local_out.size(1)
        if not num_unique:
            return local_out.new_empty((0, width))
        if triton is not None and local_out.is_cuda:
            order, offsets = layout or _route_layout(recv_indices, num_unique)
            return _reduce_routes(local_out, route_weights, order, offsets, fuse_weights=fuse_weights)
        combined = local_out.new_zeros((num_unique, width), dtype=torch.float32)
        if fuse_weights:
            # Keep the product exact until each FP32 addition, as in cuTile's FMA.
            assert layout is not None
            order, offsets = layout
            for slot in range(int(offsets.diff().max())):
                positions = offsets[:-1] + slot
                valid = positions < offsets[1:]
                routes = order[positions[valid]]
                combined[valid] = (combined[valid] + local_out[routes].double() * route_weights[routes, None]).float()
        else:
            combined.index_add_(0, recv_indices, local_out.float() * route_weights.float().unsqueeze(-1))
        return combined.to(local_out.dtype)

    @staticmethod
    def backward(ctx: Any, grad_combined: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        local_out, route_weights, recv_indices = ctx.saved_tensors
        need_local, need_weights = ctx.needs_input_grad[:2]
        num_routes, width = local_out.shape
        if triton is not None and local_out.is_cuda and num_routes:
            grad_local = local_out.new_empty(local_out.shape) if need_local else None
            grad_weights = route_weights.new_empty(route_weights.shape) if need_weights else None
            _weighted_precombine_backward[(num_routes,)](
                grad_combined,
                local_out,
                route_weights,
                recv_indices,
                grad_local,
                grad_weights,
                width,
                *grad_combined.stride(),
                *local_out.stride(),
                route_weights.stride(0),
                recv_indices.stride(0),
                need_local,
                need_weights,
                256,
                enable_fp_fusion=False,
            )
        else:
            grad = grad_combined.index_select(0, recv_indices).float()
            grad_local = (grad * route_weights.float()[:, None]).to(local_out.dtype) if need_local else None
            grad_weights = (grad * local_out.float()).sum(-1).to(route_weights.dtype) if need_weights else None
        return grad_local, grad_weights, None, None, None, None


class _CombineAllToAll(torch.autograd.Function):
    """Exchange pre-combined rows with independent forward and backward wire precision."""

    @staticmethod
    def forward(
        ctx: Any,
        rows: torch.Tensor,
        send_splits: list[int],
        recv_splits: list[int],
        group: dist.ProcessGroup,
        fp8: bool,
        fp8_combine: bool = False,
        bf16_grad: bool = False,
        pre_combined: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ctx.group = group
        ctx.fp8 = fp8
        ctx.send_splits, ctx.recv_splits = send_splits, recv_splits
        ctx.bf16_grad = bf16_grad
        if pre_combined is not None:
            return pre_combined.view_as(pre_combined)
        send = rows.to(torch.bfloat16) if fp8 and not fp8_combine else rows
        return _all_to_all_rows(send, recv_splits, send_splits, group, fp8=fp8_combine).to(rows.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        # The token owner has already formed the FP32 router gradient.
        # Both weight-only backward GEMMs consume BF16 dY. Round it once
        # before the reverse exchange instead of sending FP32 over PCIe.
        send = grad_output.bfloat16() if ctx.bf16_grad else grad_output
        grad_rows = _all_to_all_rows(send, ctx.send_splits, ctx.recv_splits, ctx.group, fp8=ctx.fp8)
        return grad_rows, None, None, None, None, None, None, None


def _topk_routes(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    num_experts: int,
    *,
    local: bool = False,
    expert_weight_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    # Packed inference consumes token-major slots. Other backends use HF's top-k-position-major order.
    if not expert_weight_only:
        top_k_index, top_k_weights = top_k_index.T, top_k_weights.T
    expert_ids, order = top_k_index.reshape(-1).sort(stable=True)
    # HF uses num_experts as a sentinel for a masked route.
    if not local:
        num_routes = torch.searchsorted(expert_ids, num_experts).item()
        expert_ids, order = expert_ids[:num_routes], order[:num_routes]
    weights = top_k_weights.reshape(-1).index_select(0, order)
    num_tokens = hidden_states.size(0)
    if expert_weight_only:
        top_k = top_k_index.size(1)
        token_indices = order // top_k
        slots = order.argsort()
        if local:
            offsets = torch.arange(num_tokens + 1, device=order.device, dtype=torch.int32) * top_k
        else:
            offsets = _expert_offsets(token_indices.index_select(0, slots), num_tokens)
        return expert_ids, token_indices, weights, (slots, offsets)
    return expert_ids, order.remainder(max(num_tokens, 1)), weights, None


class _EPDispatch:
    """Prepare a deduplicated row exchange for routes already sorted by expert ID."""

    def __init__(
        self,
        hidden_states: torch.Tensor,
        expert_ids: torch.Tensor,
        token_indices: torch.Tensor,
        weights: torch.Tensor | None,
        slot_layout: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        experts_per_peer: int,
        group: dist.ProcessGroup,
        fp8: bool,
        fp8_combine: bool,
    ) -> None:
        self.hidden_states = hidden_states
        self.weights = weights
        self.slot_layout = slot_layout
        self.token_indices = token_indices
        # Weight-only experts send unweighted routes back through every EP level.
        # Only the token owner has the original slot order and the FP32 router weights.
        self.return_routes = slot_layout is not None or weights is None
        self.group = group
        self.fp8 = fp8
        self.fp8_combine = fp8_combine
        peers = torch.arange(group.size() + 1, device=expert_ids.device, dtype=expert_ids.dtype)
        route_offsets = torch.searchsorted(expert_ids, experts_per_peer * peers)
        num_tokens = max(hidden_states.size(0), 1)
        target_peers = expert_ids // experts_per_peer
        unique_keys, route_to_unique = torch.unique(
            target_peers * num_tokens + token_indices, sorted=True, return_inverse=True
        )
        unique_offsets = torch.searchsorted(unique_keys, num_tokens * peers)
        self.unique_tokens = unique_keys.remainder(num_tokens)
        send_counts = torch.stack((route_offsets.diff(), unique_offsets.diff()), dim=1)
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=group)
        (self.send_route_splits, self.send_unique_splits), (self.recv_route_splits, self.recv_unique_splits) = (
            torch.stack((send_counts.T, recv_counts.T)).tolist()
        )

        # Encode each route's peer-local expert and unique-row slot in one int64.
        slots = route_to_unique - unique_offsets.index_select(0, target_peers)
        metadata = slots * experts_per_peer + expert_ids.remainder(experts_per_peer)
        recv_routes = metadata.new_empty(sum(self.recv_route_splits))
        dist.all_to_all_single(recv_routes, metadata, self.recv_route_splits, self.send_route_splits, group=group)
        recv_unique_counts = recv_counts[:, 1].contiguous()
        source_offsets = torch.repeat_interleave(
            recv_unique_counts.cumsum(0) - recv_unique_counts,
            recv_counts[:, 0].contiguous(),
            output_size=recv_routes.numel(),
        )
        self.recv_expert_ids, self.local_order = recv_routes.remainder(experts_per_peer).sort(stable=True)
        self.recv_indices = (recv_routes // experts_per_peer + source_offsets).index_select(0, self.local_order)

    def start_dispatch(
        self, comm_stream: torch.cuda.Stream | None
    ) -> Callable[[], tuple[torch.Tensor, torch.Tensor | None]]:
        rows = self.hidden_states.index_select(0, self.unique_tokens)
        args = (
            rows,
            None if self.return_routes else self.weights,
            self.send_unique_splits,
            self.recv_unique_splits,
            self.send_route_splits,
            self.recv_route_splits,
            self.group,
        )
        if comm_stream is None:
            received = _DispatchAllToAll.apply(*args, self.fp8, self.fp8_combine)
            return lambda: received

        with torch.no_grad():
            recv_rows, recv_weights = _exchange_dispatch(*args, fp8=self.fp8, comm_stream=comm_stream)

        def finish() -> tuple[torch.Tensor, torch.Tensor | None]:
            torch.cuda.current_stream(rows.device).wait_stream(comm_stream)
            decoded = _unpack_fp8_rows(recv_rows, rows.size(1), rows.dtype) if self.fp8 else recv_rows
            result: tuple[torch.Tensor, torch.Tensor | None] = _DispatchAllToAll.apply(
                *args, self.fp8, self.fp8_combine, (decoded, recv_weights)
            )
            return result

        return finish

    def run_local(
        self,
        dispatched: tuple[torch.Tensor, torch.Tensor | None],
        run_local: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        received, weights = dispatched
        routed, layout = _gather_routes(received, self.recv_indices)
        local_out = run_local(routed, self.recv_expert_ids)
        if weights is None:
            return local_out
        combined: torch.Tensor = _WeightedPreCombine.apply(
            local_out, weights.index_select(0, self.local_order), self.recv_indices, received.size(0), layout
        )
        return combined

    def start_combine(
        self, combined: torch.Tensor, comm_stream: torch.cuda.Stream | None
    ) -> Callable[[], torch.Tensor]:
        if self.return_routes:
            # Undo the stable expert sort to restore each sender's route order.
            combined = torch.empty_like(combined).index_copy_(0, self.local_order, combined)
            send_splits, recv_splits = self.recv_route_splits, self.send_route_splits
        else:
            send_splits, recv_splits = self.recv_unique_splits, self.send_unique_splits
        args = (combined, send_splits, recv_splits, self.group, self.fp8, self.fp8_combine, self.return_routes)
        if comm_stream is None:
            returned = _CombineAllToAll.apply(*args)
            return lambda: self._accumulate(returned)

        with torch.no_grad():
            send = combined.to(torch.bfloat16) if self.fp8 and not self.fp8_combine else combined
            recv = _all_to_all_rows(
                send,
                recv_splits,
                send_splits,
                self.group,
                fp8=self.fp8_combine,
                comm_stream=comm_stream,
            )

        def finish() -> torch.Tensor:
            torch.cuda.current_stream(combined.device).wait_stream(comm_stream)
            decoded = (
                _unpack_fp8_rows(recv, combined.size(1), combined.dtype)
                if self.fp8_combine
                else recv.to(combined.dtype)
            )
            return self._accumulate(_CombineAllToAll.apply(*args, decoded))

        return finish

    def _accumulate(self, returned: torch.Tensor) -> torch.Tensor:
        if self.weights is None:
            return returned
        if self.slot_layout is not None:
            combined: torch.Tensor = _WeightedPreCombine.apply(
                returned, self.weights, self.token_indices, self.hidden_states.size(0), self.slot_layout, True
            )
            return combined
        output = torch.zeros_like(self.hidden_states, dtype=self.weights.dtype)
        return output.index_add_(0, self.unique_tokens, returned.to(output.dtype)).to(self.hidden_states.dtype)


def _dispatch_experts(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    local_num_experts: int,
    ep_group: dist.ProcessGroup | None,
    run_local: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    expert_weight_only: bool = False,
    fp8: bool = False,
    fp8_combine: bool = False,
    intra_group: dist.ProcessGroup | None = None,
    inter_group: dist.ProcessGroup | None = None,
    run_shared: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Dispatch unique token rows per EP rank or subgroup and combine their contributions."""
    ep_size = get_pg_size(ep_group)
    routes = _topk_routes(
        hidden_states,
        top_k_index,
        top_k_weights,
        local_num_experts * ep_size,
        local=ep_size == 1,
        expert_weight_only=expert_weight_only,
    )
    if ep_size == 1:
        expert_ids, token_indices, weights, layout = routes
        routed, layout = _gather_routes(hidden_states, token_indices, layout)
        # Keep a fixed route count. Zero the sorted sentinel tail before quantization
        # so even a completely masked token cannot affect the activation scale.
        masked = expert_ids == local_num_experts
        routed.masked_fill_(masked[:, None], 0)
        weights = weights.masked_fill(masked, 0)
        rows = run_local(routed, expert_ids.clamp_max_(local_num_experts - 1))
        combined: torch.Tensor = _WeightedPreCombine.apply(
            rows, weights, token_indices, hidden_states.size(0), layout, expert_weight_only
        )
        if run_shared is not None:
            run_shared()
        return combined if expert_weight_only else combined.to(hidden_states.dtype)

    assert ep_group is not None
    dispatch = _EPDispatch(
        hidden_states,
        *routes,
        experts_per_peer=local_num_experts * get_pg_size(intra_group),
        group=inter_group if inter_group is not None else ep_group,
        fp8=fp8,
        fp8_combine=fp8_combine,
    )
    comm_stream = None
    if run_shared is not None and hidden_states.is_cuda and dist.get_backend(dispatch.group) == "nccl":
        comm_stream = _ep_comm_stream(hidden_states.device)
    finish_dispatch = dispatch.start_dispatch(comm_stream)
    if run_shared is not None:
        run_shared()
    dispatched = finish_dispatch()
    if intra_group is None:
        combined = dispatch.run_local(dispatched, run_local)
    else:
        received, received_weights = dispatched
        # The inter-group receiver owns the second deduplicated exchange.
        intra_dispatch = _EPDispatch(
            received,
            dispatch.recv_expert_ids,
            dispatch.recv_indices,
            received_weights.index_select(0, dispatch.local_order) if received_weights is not None else None,
            experts_per_peer=local_num_experts,
            group=intra_group,
            fp8=fp8,
            fp8_combine=fp8_combine,
        )
        intra_received = intra_dispatch.start_dispatch(None)()
        intra_combined = intra_dispatch.run_local(intra_received, run_local)
        combined = intra_dispatch.start_combine(intra_combined, None)()
    return dispatch.start_combine(combined, None)()


@cache
def _ep_subgroups(ep_group: dist.ProcessGroup, subgroup_size: int) -> tuple[dist.ProcessGroup, dist.ProcessGroup]:
    ranks = dist.get_process_group_ranks(ep_group)
    backend = dist.get_backend(ep_group)
    # All EP members visit the same partition order. Local synchronization
    # lets other, disjoint EP replicas create their own subgroups independently.
    intra = [
        dist.new_group(ranks[i : i + subgroup_size], backend=backend, use_local_synchronization=True)
        for i in range(0, len(ranks), subgroup_size)
    ]
    inter = [
        dist.new_group(ranks[i::subgroup_size], backend=backend, use_local_synchronization=True)
        for i in range(subgroup_size)
    ]
    rank = ep_group.rank()
    return intra[rank // subgroup_size], inter[rank % subgroup_size]


def _expert_offsets(expert_ids: torch.Tensor, local_num_experts: int) -> torch.Tensor:
    return torch.searchsorted(
        expert_ids,
        torch.arange(local_num_experts + 1, device=expert_ids.device, dtype=expert_ids.dtype),
        out_int32=True,
    )


class _Rwkv7sEPExperts(torch.nn.Module):
    """Share the EP transport between native and TE expert projections."""

    local_num_experts: int
    expert_weight_only: bool = False
    native_nvfp4_lora: bool = False

    @property
    def aligned_experts(self) -> bool:
        return self.expert_weight_only or self.native_nvfp4_lora

    def __init__(
        self,
        ep_group: dist.ProcessGroup | None,
        *,
        ep_all_to_all_fp8: bool,
        ep_all_to_all_fp8_combine: bool,
        intra_group: dist.ProcessGroup | None,
        inter_group: dist.ProcessGroup | None,
        ep_overlap_chunks: int,
    ) -> None:
        super().__init__()
        self.ep_group = ep_group
        self.ep_all_to_all_fp8 = ep_all_to_all_fp8
        self.ep_all_to_all_fp8_combine = ep_all_to_all_fp8_combine
        self.intra_group = intra_group
        self.inter_group = inter_group
        self.ep_overlap_chunks = ep_overlap_chunks
        self.up_lora: _RWKV7SGroupedLoRA | None = None
        self.down_lora: _RWKV7SGroupedLoRA | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        *,
        run_shared: Callable[[], None] | None = None,
        run_shared_chunk: Callable[[torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        """Run routed expert MLPs and combine on the token rank."""
        if run_shared_chunk is not None:
            return self._forward_chunks(hidden_states, top_k_index, top_k_weights, run_shared_chunk)
        return _dispatch_experts(
            hidden_states,
            top_k_index,
            top_k_weights,
            local_num_experts=self.local_num_experts,
            ep_group=self.ep_group,
            run_local=self._run_local,
            expert_weight_only=self.aligned_experts,
            fp8=self.ep_all_to_all_fp8,
            fp8_combine=self.ep_all_to_all_fp8_combine,
            intra_group=self.intra_group,
            inter_group=self.inter_group,
            run_shared=run_shared,
        )

    @abstractmethod
    def _run_local(self, rows: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor: ...

    def use_chunked_dispatch(self, flat: torch.Tensor) -> bool:
        """Agree on the collective schedule even if EP ranks have different token counts."""
        if self.ep_overlap_chunks == 1 or self.intra_group is not None or get_pg_size(self.ep_group) == 1:
            return False
        if flat.is_cuda and dist.get_backend(self.ep_group) != "nccl":
            return False
        enough_rows = flat.new_tensor(flat.size(0) >= 2 * self.ep_overlap_chunks, dtype=torch.int32)
        dist.all_reduce(enough_rows, op=dist.ReduceOp.MIN, group=self.ep_group)
        return bool(enough_rows.item())

    def _forward_chunks(
        self,
        flat: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        run_shared: Callable[[torch.Tensor], None],
    ) -> torch.Tensor:
        """Pipeline a flat EP exchange for each token chunk."""
        group = self.ep_group
        assert group is not None
        chunks = flat.tensor_split(self.ep_overlap_chunks)
        indices = top_k_index.tensor_split(self.ep_overlap_chunks)
        weights = top_k_weights.tensor_split(self.ep_overlap_chunks)
        # Prepare all split sizes before the pipeline. Reading the counts back
        # from the GPU in flight would stall the compute stream.
        plans = [
            _EPDispatch(
                rows,
                *_topk_routes(
                    rows, ids, w, self.local_num_experts * group.size(), expert_weight_only=self.aligned_experts
                ),
                experts_per_peer=self.local_num_experts,
                group=group,
                fp8=self.ep_all_to_all_fp8,
                fp8_combine=self.ep_all_to_all_fp8_combine,
            )
            for rows, ids, w in zip(chunks, indices, weights, strict=True)
        ]
        comm_stream = _ep_comm_stream(flat.device) if flat.is_cuda else None
        finish_dispatch = plans[0].start_dispatch(comm_stream)
        run_shared(chunks[0])
        dispatched = finish_dispatch()
        routed: list[torch.Tensor] = []
        finish_combine: Callable[[], torch.Tensor] | None = None
        for i, plan in enumerate(plans):
            has_next = i + 1 < len(plans)
            if has_next:
                finish_dispatch = plans[i + 1].start_dispatch(comm_stream)
            combined = plan.run_local(dispatched, self._run_local)
            if has_next:
                run_shared(chunks[i + 1])
                dispatched = finish_dispatch()
            if finish_combine is not None:
                routed.append(finish_combine())
            finish_combine = plan.start_combine(combined, comm_stream)
        assert finish_combine is not None
        routed.append(finish_combine())
        return torch.cat(routed)


class _NativeRwkv7sExperts(_Rwkv7sEPExperts):
    """Apply the native BF16 expert matrices received by this EP rank."""

    def __init__(
        self,
        experts: Rwkv7sExperts,
        ep_group: dist.ProcessGroup | None,
        *,
        ep_all_to_all_fp8: bool,
        ep_all_to_all_fp8_combine: bool = False,
        intra_group: dist.ProcessGroup | None = None,
        inter_group: dist.ProcessGroup | None = None,
        ep_overlap_chunks: int = 1,
    ) -> None:
        super().__init__(
            ep_group,
            ep_all_to_all_fp8=ep_all_to_all_fp8,
            ep_all_to_all_fp8_combine=ep_all_to_all_fp8_combine,
            intra_group=intra_group,
            inter_group=inter_group,
            ep_overlap_chunks=ep_overlap_chunks,
        )
        self.up_proj = experts.up_proj
        self.down_proj = experts.down_proj
        self.local_num_experts = self.up_proj.size(0)

    def _run_local(self, rows: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        group = getattr(self, "master_group", None)
        up_proj = _gather_master_rows(self.up_proj, group)
        down_proj = _gather_master_rows(self.down_proj, group)
        offsets = _expert_offsets(expert_ids, self.local_num_experts)
        boundaries = offsets.tolist()
        slices = [(i, start, end) for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])) if start != end]
        # Preserve the gradient edge to the dispatch and both parameters on empty ranks.
        if not slices:
            slices = [(0, 0, 0)]
        if self.up_lora is None and self.down_lora is None:
            return torch.cat(
                [
                    F.linear(F.linear(rows[start:end], up_proj[i]).relu().square(), down_proj[i])
                    for i, start, end in slices
                ]
            )

        up = torch.cat([F.linear(rows[start:end], up_proj[i]) for i, start, end in slices])
        if self.up_lora is not None:
            up = up + self.up_lora(rows, offsets=offsets)
        activated = up.relu().square()
        down = torch.cat([F.linear(activated[start:end], down_proj[i]) for i, start, end in slices])
        if self.down_lora is not None:
            down = down + self.down_lora(activated, offsets=offsets)
        return down


_NVFP4 = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
_MergeWeight = Callable[[torch.Tensor, torch.Tensor], object]


def _sm120(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device) >= (12, 0)


def _can_pack(weight: torch.Tensor, *, out_features: int | None = None) -> bool:
    return (
        _sm120(weight.device)
        and weight.dtype == torch.bfloat16
        and (out_features or weight.size(-2)) % 128 == 0
        and weight.size(-1) % 128 == 0
        and _flashinfer_op("fp4_quantize") is not None
    )


def _matrix_amax(x: torch.Tensor) -> torch.Tensor:
    # Reduce all activation rows together, or one matrix per expert in a weight bank.
    low, high = torch.aminmax(x.flatten(1), dim=1) if x.ndim == 3 else torch.aminmax(x)
    return torch.maximum(-low, high).float().clamp_min_(1e-12).view(-1)


def _quantize_nvfp4_activations(x: torch.Tensor, *, swizzled: bool = True) -> _NVFP4:
    x = x.contiguous()
    alpha = _matrix_amax(x) / (448 * 6)
    fp4, sf = _flashinfer_op("fp4_quantize")(x, alpha.reciprocal(), sf_vec_size=16, is_sf_swizzled_layout=swizzled)
    return fp4.view(torch.uint8), sf.view(torch.uint8), alpha


def _nvfp4_mm(x: torch.Tensor, weight: _NVFP4) -> torch.Tensor:
    w, sf, alpha = weight
    a, a_sf, a_alpha = _quantize_nvfp4_activations(x.reshape(-1, x.size(-1)))
    out: torch.Tensor = _flashinfer_op("mm_fp4")(
        a, w.T, a_sf, sf.T, alpha=a_alpha * alpha, out_dtype=torch.bfloat16, block_size=16, backend="auto"
    )
    return out.view(*x.shape[:-1], w.size(0))


class _PrepackedNVFP4LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: _NVFP4, wt: _NVFP4) -> torch.Tensor:
        ctx.save_for_backward(*wt)
        return _nvfp4_mm(x, w)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        return _nvfp4_mm(dy, ctx.saved_tensors), None, None


def _local_master_rows(rows: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    return rows if group is None else rows.chunk(group.size())[group.rank()]


def _gather_master_rows(rows: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    if group is None:
        return rows
    if rows.requires_grad and torch.is_grad_enabled():
        from torch.distributed.nn.functional import all_gather

        return torch.cat(all_gather(rows, group=group))
    result = rows.new_empty((group.size() * rows.size(0), *rows.shape[1:]))
    dist.all_gather_into_tensor(result, rows.contiguous(), group=group)
    return result


def _load_master_shard(
    module: _FlashInferNVFP4Linear | _FlashInferNVFP4Experts,
    state_dict: dict[str, torch.Tensor],
    prefix: str,
    local_metadata: dict[str, Any],
    *args: Any,
) -> None:
    group = module.master_group
    assert group is not None
    for name in module.master_names:
        key = prefix + name
        if key in state_dict and state_dict[key].shape != getattr(module, name).shape:
            shard = _local_master_rows(state_dict[key], group)
            state_dict[key] = shard.clone() if local_metadata.get("assign_to_params_buffers") else shard


def _refresh_after_load(module: _FlashInferNVFP4Linear | _FlashInferNVFP4Experts, incompatible_keys: Any) -> None:
    module.refresh_nvfp4_cache()


def _init_frozen_master(
    module: _FlashInferNVFP4Linear | _FlashInferNVFP4Experts,
    names: tuple[str, ...],
    buffers: tuple[str, ...],
    *,
    prepack_frozen_weights: bool,
    shard_frozen_bf16_master: bool,
    dp_group: dist.ProcessGroup | None,
) -> None:
    module.prepack_frozen_weights = prepack_frozen_weights
    module.master_names = names
    module.master_group = None
    if shard_frozen_bf16_master and dp_group is not None and dp_group.size() > 1:
        module.master_group = dp_group
        for name in names:
            weight = getattr(module, name)
            if weight.size(0) % dp_group.size():
                raise ValueError(f"Cannot shard {name} with {weight.size(0)} rows over {dp_group.size()} DP ranks.")
            # Clone to release the full backing storage, including for an EP-local view.
            shard = _local_master_rows(weight.detach(), dp_group).clone()
            setattr(module, name, torch.nn.Parameter(shard, requires_grad=False))
        module.register_load_state_dict_pre_hook(_load_master_shard)
    for prefix in buffers:
        for suffix in ("fp4", "sf", "alpha"):
            module.register_buffer(f"{prefix}_{suffix}", None, persistent=False)
    module.register_load_state_dict_post_hook(_refresh_after_load)


def _store_nvfp4(module: torch.nn.Module, prefix: str, packed: _NVFP4) -> None:
    fp4, sf, alpha = packed
    setattr(module, f"{prefix}_fp4", fp4)
    setattr(module, f"{prefix}_sf", sf)
    setattr(module, f"{prefix}_alpha", mark_keep_in_fp32(alpha))


def _packed_weight(module: torch.nn.Module, prefix: str) -> _NVFP4:
    return getattr(module, f"{prefix}_fp4"), getattr(module, f"{prefix}_sf"), getattr(module, f"{prefix}_alpha")


class _FlashInferNVFP4Linear(torch.nn.Linear):
    """Bias-free linear with a BF16 master and transient forward and dgrad packs."""

    master_group: dist.ProcessGroup | None
    master_names: tuple[str, ...]
    prepack_frozen_weights: bool

    def __init__(
        self,
        linear: torch.nn.Linear,
        *,
        prepack_frozen_weights: bool = True,
        shard_frozen_bf16_master: bool = False,
        dp_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__(linear.in_features, linear.out_features, bias=False, device="meta", dtype=linear.weight.dtype)
        self.weight = linear.weight
        _init_frozen_master(
            self,
            ("weight",),
            ("w", "wt"),
            prepack_frozen_weights=prepack_frozen_weights,
            shard_frozen_bf16_master=shard_frozen_bf16_master,
            dp_group=dp_group,
        )

    @torch.no_grad()
    def refresh_nvfp4_cache(self) -> None:
        """Repack the frozen master after loading weights or merging an adapter."""
        if not self.prepack_frozen_weights or self.weight.requires_grad:
            return
        if _can_pack(self.weight, out_features=self.out_features):
            weight = _gather_master_rows(self.weight, self.master_group)
            _store_nvfp4(self, "w", _quantize_nvfp4_activations(weight))
            _store_nvfp4(self, "wt", _quantize_nvfp4_activations(weight.T))

    @torch.no_grad()
    def merge_delta_and_refresh(self, delta: torch.Tensor, merge: _MergeWeight) -> None:
        """Apply the local rows of a ReLoRA delta, then regenerate both execution copies."""
        merge(self.weight, _local_master_rows(delta, self.master_group))
        self.refresh_nvfp4_cache()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Use the original BF16 operation for trainable or unsupported weights."""
        if (
            not self.weight.requires_grad
            and self.prepack_frozen_weights
            and x.numel()
            and x.dtype == torch.bfloat16
            and _sm120(x.device)
            and _flashinfer_op("mm_fp4") is not None
        ):
            if self.w_fp4 is None:
                self.refresh_nvfp4_cache()
            if self.w_fp4 is not None:
                out: torch.Tensor = _PrepackedNVFP4LinearFn.apply(
                    x, _packed_weight(self, "w"), _packed_weight(self, "wt")
                )
                return out
        return F.linear(x, _gather_master_rows(self.weight, self.master_group))


def _grouped_layout(ids: torch.Tensor, indptr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Round each segment separately. SM12x CUTLASS offsets each group's swizzled
    # scale storage at floor((padded_start + 127 * expert) / 128) * 128.
    counts = (indptr.diff() + 3) & -4
    padded = torch.cat((indptr[:1], counts.cumsum(0, dtype=torch.int32)))
    rows = torch.arange(ids.numel(), dtype=torch.int32, device=ids.device)
    local = rows - indptr.index_select(0, ids)
    starts = padded.index_select(0, ids)
    sf_starts = (starts + ids.int() * 127) & -128
    return padded, (starts + local).long(), sf_starts + local


def _pack_expert_weights(weight: torch.Tensor, group: dist.ProcessGroup | None) -> _NVFP4:
    e, n, k = weight.shape
    quantize = _flashinfer_op("scaled_fp4_grouped_quantize")
    if quantize is not None:
        weight = weight.contiguous()
        # Keep the operation order identical to irwkv at E4M3 rounding boundaries.
        gs = (448.0 * 6.0) / _matrix_amax(weight)
        alpha = gs.reciprocal()
        lengths = torch.full((e,), n, dtype=torch.int32, device=weight.device)
        q, sf = quantize(weight, lengths, gs)
        # Undo the masked GEMM views to expose the underlying [E,N,K/2] and
        # [E,N/128,K/64,32,4,4] CUTLASS storage without copying either bank.
        q = q.permute(2, 0, 1).view(torch.uint8)
        sf = sf.permute(5, 2, 4, 0, 1, 3).view(torch.uint8)
    else:
        # N and K are multiples of 128, so flattening preserves each expert's 128x4 tiles.
        q, sf, alpha = _quantize_nvfp4_activations(weight.reshape(-1, k))
        alpha = alpha.expand(e).contiguous()
    return (
        _gather_master_rows(q.view(e, n, k // 2), group),
        _gather_master_rows(sf.view(e, n, k // 16), group),
        _gather_master_rows(alpha, group),
    )


def _grouped_nvfp4_mm(
    x: torch.Tensor, weight: _NVFP4, padded: torch.Tensor, rows: torch.Tensor, sf_rows: torch.Tensor
) -> torch.Tensor:
    w, w_sf, w_alpha = weight
    if not x.size(0):
        return x.new_empty((0, w.size(1)))
    q, sf, alpha = _quantize_nvfp4_activations(x, swizzled=False)
    # Fixed upper bounds avoid a device-to-host read of padded[-1].
    capacity = (x.size(0) + 3 * w.size(0) + 3) & -4
    sf_capacity = (capacity + 127 * w.size(0) + 127) & -128
    a = q.new_zeros((capacity, q.size(1)))
    a.index_copy_(0, rows, q)
    a_sf = sf.new_zeros((sf_capacity, sf.size(1)))
    _scatter_grouped_scales[(triton.cdiv(sf.numel(), 256),)](sf, sf_rows, a_sf, x.size(0), sf.size(1), 256)
    out: torch.Tensor = _flashinfer_op("group_gemm_nvfp4_nt_groupwise")(
        a,
        w,
        a_sf,
        w_sf,
        padded,
        alpha=alpha * w_alpha,
        tile_m=128,
        tile_n=128,
        tile_k=128,
        swap_ab=True,
        out_dtype=torch.bfloat16,
    )
    return out.index_select(0, rows)


class _PerTokenNVFP4GroupedFn(torch.autograd.Function):
    """Share the native projections and rank expansion with inference."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: _NVFP4,
        transpose: _NVFP4,
        layout: tuple[torch.Tensor, ...],
        indptr: torch.Tensor,
        base_up: torch.Tensor | None,
        a: torch.Tensor | None,
        b: torch.Tensor | None,
        scaling: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from flashrwkv2 import (
            cmix_grouped_nvfp4_down,
            cmix_grouped_nvfp4_mm,
            cmix_routed_lora_expand,
            cmix_routed_lora_h,
        )

        padded, _, _, slots, groups = layout
        routing = slots, groups, padded[-1:]
        block = slots.numel() // groups.numel() if groups.numel() else 16
        h = cmix_routed_lora_h(x, a, *routing, block_size=block, top_k=1) if a is not None else None
        if base_up is None:
            frozen = cmix_grouped_nvfp4_mm(x, weight, *layout)
            ctx.mark_non_differentiable(frozen)
            if b is None:
                y = frozen.relu().square()
            else:
                y = cmix_routed_lora_expand(
                    h, b, frozen, *routing, block_size=block, scaling=scaling, relu_squared=True
                )
        else:
            frozen = None
            y = cmix_grouped_nvfp4_down(x, base_up, weight, layout, h, b, scaling)
        ctx.save_for_backward(x, y if base_up is None else None, h, a, b, indptr, *transpose, *layout)
        ctx.scaling = scaling
        ctx.set_materialize_grads(False)
        return y, frozen

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor, _frozen: None) -> tuple[torch.Tensor | None, ...]:
        from flashrwkv2 import cmix_grouped_nvfp4_mm

        from megatron.bridge.peft.rwkv7 import _grouped_bf16, _grouped_lora_wgrad

        x, activated, h, a, b, indptr, w, sf, alpha, *layout = ctx.saved_tensors
        if activated is not None and activated.numel():
            # sqrt(ReLU(z)^2) recovers ReLU(z) without saving another activation.
            grad = torch.empty_like(activated, dtype=torch.bfloat16)
            _relu_squared_grad[(triton.cdiv(grad.numel(), 1024),)](
                dy.contiguous(), activated, grad, grad.numel(), 1024
            )
        else:
            grad = dy.bfloat16().contiguous()
        dx = da = db = adapter = None
        if b is not None:
            if ctx.needs_input_grad[0] or ctx.needs_input_grad[6]:
                dh = _grouped_bf16(grad, b.mT, indptr, out_dtype=torch.float32)
                if ctx.scaling != 1.0:
                    dh.mul_(ctx.scaling)
                dh = dh.bfloat16()
                if ctx.needs_input_grad[6]:
                    da = _grouped_lora_wgrad(dh, x, indptr)
                if ctx.needs_input_grad[0]:
                    adapter = _grouped_bf16(dh, a.mT, indptr, out_dtype=x.dtype)
            if ctx.needs_input_grad[7]:
                db = _grouped_lora_wgrad(grad, h, indptr, scale=ctx.scaling)
        if ctx.needs_input_grad[0]:
            dx = cmix_grouped_nvfp4_mm(grad, (w, sf, alpha), *layout, out_dtype=x.dtype, adapter=adapter)
        return dx, None, None, None, None, None, da, db, None


class _PrepackedNVFP4GroupedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w: _NVFP4 | torch.Tensor,
        wt: _NVFP4 | None,
        indptr: torch.Tensor,
        padded: torch.Tensor,
        rows: torch.Tensor,
        sf_rows: torch.Tensor,
    ) -> torch.Tensor:
        ctx.prepacked = wt is not None
        if isinstance(w, torch.Tensor):
            ctx.save_for_backward(x if w.requires_grad else None, w, indptr, padded, rows, sf_rows)
            w = _pack_expert_weights(w, None)
        else:
            assert wt is not None
            ctx.save_for_backward(*wt, padded, rows, sf_rows)
        return _grouped_nvfp4_mm(x, w, padded, rows, sf_rows)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        saved = ctx.saved_tensors
        dw = None
        if ctx.prepacked:
            wt = saved[:3]
        else:
            from megatron.bridge.peft.rwkv7 import _grouped_lora_wgrad

            x, weight, indptr = saved[:3]
            wt = _pack_expert_weights(weight.mT, None)
            if x is not None:
                dw = _grouped_lora_wgrad(dy, x, indptr)
        dx = _grouped_nvfp4_mm(dy, wt, *saved[3:])
        return dx, dw, None, None, None, None, None


_WeightOnlyPack = tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]


def _pack_weight_only_experts(weight: torch.Tensor, precision: RWKV7SLowPrecisionMode) -> _WeightOnlyPack:
    """Pack the same BF16 expert matrices as the inference weight sync."""
    if precision == "bf16":
        return weight, None, None
    if precision == "fp8":
        q, scale = _quantize_expert_fp8(weight)
        return q, None, scale[:, None]

    # Match irwkv's order of operations. Taking the reciprocal of amax / 2688
    # instead can change a block's E4M3 code at a rounding boundary.
    e, n, k = weight.shape
    gs = (448.0 * 6.0) / _matrix_amax(weight)
    lengths = torch.full((e,), n, dtype=torch.int32, device=weight.device)
    packed, sf = _flashinfer_op("scaled_fp4_grouped_quantize")(weight.contiguous(), lengths, gs)
    # Undo FlashInfer's masked GEMM layout and 128x4 scale swizzle. E2M1
    # times E4M3 fits exactly in BF16. Only the per-expert scale must wait.
    packed = packed.permute(2, 0, 1).view(e, n, k // 2)
    sf = sf.permute(5, 2, 1, 0, 4, 3).view(torch.uint8).reshape(e, sf.size(2) * 128, sf.size(4) * 4)
    blocks = sf[:, :n, : k // 16].contiguous().view(e * n, k // 16)
    return packed, blocks, gs.reciprocal()[:, None]


def _quantize_expert_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = _matrix_amax(x) / 448
    divisor = scale.view(-1, 1, 1) if x.ndim == 3 else scale
    return (x / divisor).to(torch.float8_e4m3fn), scale


def _grouped_fp8_mm(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, indptr: torch.Tensor, expert_ids: torch.Tensor
) -> torch.Tensor:
    if not x.size(0):
        return x.new_empty((0, weight.size(1)))
    q, x_scale = _quantize_expert_fp8(x.contiguous())
    # cuDNN accepts only a scalar alpha. Apply the per-expert weight scales before rounding the output.
    out: torch.Tensor = _flashinfer_op("grouped_mm_fp8")(q, weight, indptr, out_dtype=torch.float32)
    return out.mul_((scale.index_select(0, expert_ids) * x_scale).unsqueeze(1)).to(x.dtype)


class _GroupedFP8Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor | None,
        indptr: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> torch.Tensor:
        saved_x = x if weight.requires_grad else None
        if scale is None:
            weight, scale = _quantize_expert_fp8(weight)
        ctx.save_for_backward(saved_x, weight, scale, indptr, expert_ids)
        return _grouped_fp8_mm(x, weight, scale, indptr, expert_ids)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        from megatron.bridge.peft.rwkv7 import _grouped_lora_wgrad

        x, weight, scale, indptr, expert_ids = ctx.saved_tensors
        dw = _grouped_lora_wgrad(grad, x, indptr) if x is not None else None
        return _grouped_fp8_mm(grad, weight.mT, scale, indptr, expert_ids), dw, None, None, None


def _weight_only_mm(
    x: torch.Tensor,
    pack: _WeightOnlyPack,
    indptr: torch.Tensor,
    expert_ids: torch.Tensor,
    *,
    transpose: bool = False,
    residual: torch.Tensor | None = None,
    wide: bool = False,
) -> torch.Tensor:
    from megatron.bridge.peft.rwkv7 import _grouped_bf16

    codes, blocks, scale = pack
    if scale is None:
        decoded = codes
    elif blocks is None:
        decoded = codes.bfloat16()
    else:
        decoded = _flashinfer_op("nvfp4_kv_dequantize")(codes.flatten(0, 1), blocks, scale.new_ones(1))
        decoded = decoded.view(*codes.shape[:2], -1)
    # Keep the low bits of ReLU² as a second BF16 operand. Both products
    # share the decoded bank and use separate FP32 accumulators.
    weight = decoded.mT if transpose else decoded
    dtype = torch.float32 if scale is not None or wide else torch.bfloat16
    high = x.bfloat16()
    out = _grouped_bf16(high, weight, indptr, out_dtype=dtype)
    factors = scale.index_select(0, expert_ids) if scale is not None else None
    if x.dtype == torch.float32:
        low = (x - high).bfloat16()
        correction = _grouped_bf16(low, weight, indptr, out_dtype=dtype)
        if blocks is None and factors is not None:
            # cuTile applies the per-expert FP8 scale inside each GEMM.
            out.mul_(factors)
            correction.mul_(factors)
            factors = None
        out.add_(correction)
    if factors is not None:
        out.mul_(factors)
    if residual is not None:
        out.add_(residual)
    return out if wide else out.bfloat16()


class _GroupedWeightOnlyFn(torch.autograd.Function):
    """Replay the packed base for dX and compute dW only for trainable masters."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        master: torch.Tensor,
        indptr: torch.Tensor,
        expert_ids: torch.Tensor,
        pack: _WeightOnlyPack,
        residual: torch.Tensor | None,
        wide: bool,
    ) -> torch.Tensor:
        ctx.wide_dx = x.dtype == torch.float32
        ctx.save_for_backward(x if master.requires_grad else None, indptr, expert_ids, *pack)
        return _weight_only_mm(x, pack, indptr, expert_ids, residual=residual, wide=wide)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        from megatron.bridge.peft.rwkv7 import _grouped_lora_wgrad

        x, indptr, expert_ids, codes, blocks, scale = ctx.saved_tensors
        grad = grad.bfloat16()
        dx = None
        if ctx.needs_input_grad[0]:
            dx = _weight_only_mm(grad, (codes, blocks, scale), indptr, expert_ids, transpose=True, wide=ctx.wide_dx)
        dw = _grouped_lora_wgrad(grad, x, indptr) if x is not None else None
        return dx, dw, None, None, None, grad if ctx.needs_input_grad[5] else None, None


class _GroupedBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, indptr: torch.Tensor, wide: bool) -> torch.Tensor:
        from megatron.bridge.peft.rwkv7 import _grouped_bf16

        high = x.bfloat16()
        ctx.save_for_backward(x if weight.requires_grad else None, weight, indptr)
        ctx.input_dtype = x.dtype
        dtype = torch.float32 if wide else torch.bfloat16
        out = _grouped_bf16(high, weight, indptr, out_dtype=dtype)
        if x.dtype == torch.float32:
            out.add_(_grouped_bf16((x - high).bfloat16(), weight, indptr, out_dtype=dtype))
        return out

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        from megatron.bridge.peft.rwkv7 import _grouped_bf16, _grouped_lora_wgrad

        x, weight, indptr = ctx.saved_tensors
        dy = grad.bfloat16().contiguous()
        dw = _grouped_lora_wgrad(dy, x, indptr) if x is not None else None
        dx = _grouped_bf16(dy, weight.mT, indptr, out_dtype=ctx.input_dtype) if ctx.needs_input_grad[0] else None
        return dx, dw, None, None


class _FlashInferNVFP4Experts(_NativeRwkv7sExperts):
    """Execute packed expert banks with device-resident ragged routing metadata."""

    master_group: dist.ProcessGroup | None
    master_names: tuple[str, ...]
    prepack_frozen_weights: bool

    def __init__(
        self,
        experts: Rwkv7sExperts,
        *,
        up_precision: RWKV7SLowPrecisionMode = "nvfp4_all",
        down_precision: RWKV7SLowPrecisionMode = "nvfp4_all",
        expert_weight_only: bool = False,
        native_nvfp4_lora: bool = False,
        native_nvfp4_edge: bool = False,
        prepack_frozen_weights: bool = True,
        shard_frozen_bf16_master: bool = False,
        dp_group: dist.ProcessGroup | None = None,
        ep_group: dist.ProcessGroup | None = None,
        ep_all_to_all_fp8: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(experts, ep_group, ep_all_to_all_fp8=ep_all_to_all_fp8, **kwargs)
        self.up_precision = up_precision
        self.down_precision = down_precision
        self.expert_weight_only = expert_weight_only
        self.native_nvfp4_lora = native_nvfp4_lora
        self.native_nvfp4_edge = native_nvfp4_edge
        self._weight_only_cache: dict[str, tuple[_WeightVersions, _WeightOnlyPack]] = {}
        _init_frozen_master(
            self,
            ("up_proj", "down_proj"),
            ("up", "up_t", "down", "down_t"),
            prepack_frozen_weights=prepack_frozen_weights,
            shard_frozen_bf16_master=shard_frozen_bf16_master and get_pg_size(ep_group) == 1,
            dp_group=dp_group,
        )
        for name in ("up", "down"):
            self.register_buffer(f"{name}_bf16", None, persistent=False)
            self.register_buffer(f"{name}_fp8", None, persistent=False)
            self.register_buffer(f"{name}_fp8_scale", None, persistent=False)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        self._weight_only_cache.clear()
        super()._apply(fn, recurse=recurse)  # type: ignore[no-untyped-call]  # PyTorch's Module._apply is untyped.
        return self

    def _uses_nvfp4(self, name: str) -> bool:
        return (
            getattr(self, f"{name}_precision") in ("nvfp4_all", "nvfp4_mixed")
            and _can_pack(getattr(self, f"{name}_proj"))
            and _flashinfer_op("group_gemm_nvfp4_nt_groupwise") is not None
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def refresh_nvfp4_cache(self, projection: str | None = None) -> None:
        """Gather frozen execution weights after loading or merging the local master shard."""
        if self.expert_weight_only:
            self._weight_only_cache.clear()
            return
        if not self.prepack_frozen_weights:
            return
        for name in ("up", "down") if projection is None else (projection,):
            weight = getattr(self, f"{name}_proj")
            if weight.requires_grad or weight.is_meta:
                continue
            if self._uses_nvfp4(name):
                _store_nvfp4(self, name, _pack_expert_weights(weight, self.master_group))
                _store_nvfp4(self, f"{name}_t", _pack_expert_weights(weight.mT, self.master_group))
            elif getattr(self, f"{name}_precision") == "fp8":
                # Byte storage preserves FP8 through Float16Module casts and DP collectives.
                q, scale = _quantize_expert_fp8(weight)
                setattr(self, f"{name}_fp8", _gather_master_rows(q.view(torch.uint8), self.master_group))
                setattr(self, f"{name}_fp8_scale", mark_keep_in_fp32(_gather_master_rows(scale, self.master_group)))
            elif (
                getattr(self, f"{name}_precision") == "bf16"
                and self.master_group is not None
                and _sm120(weight.device)
            ):
                setattr(self, f"{name}_bf16", _gather_master_rows(weight, self.master_group))

    @torch.no_grad()
    def merge_lora_and_refresh(self, name: str, lora: _RWKV7SGroupedLoRA, merge: _MergeWeight) -> None:
        """Merge the owned range of adapter matrices and refresh that projection."""
        master = getattr(self, f"{name}_proj")
        first = self.master_group.rank() * master.size(0) if self.master_group is not None else 0
        for i, weight in enumerate(master.unbind()):
            merge(weight, lora.delta_weight(first + i))
        self.refresh_nvfp4_cache(name)

    def _weight_only_pack(self, name: str, master: torch.Tensor) -> _WeightOnlyPack:
        from megatron.bridge.peft.rwkv7 import _weight_versions

        precision = getattr(self, f"{name}_precision")
        if precision == "bf16" and self.master_group is None:
            # The full BF16 master is already the execution weight.
            ensure_params_ready((master,))
            return master, None, None
        cached = self._weight_only_cache.get(name)
        if cached is not None:
            if cached[0] == _weight_versions(master):
                return cached[1]
            # Drop stale codes before allocating their replacement after a direct optimizer step.
            del self._weight_only_cache[name], cached
        # A rollout can populate the cache under inference_mode before training
        # saves these tensors for backward. Keep only the execution weights across calls.
        with torch.inference_mode(False), torch.no_grad():
            ensure_params_ready((master,))
            weight = _gather_master_rows(master, self.master_group)
            pack = _pack_weight_only_experts(weight, precision)
        self._weight_only_cache[name] = (_weight_versions(master), pack)
        return pack

    def _run_nvfp4_lora(self, routed: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        from flashrwkv2 import cmix_grouped_nvfp4_layout

        from megatron.bridge.peft.rwkv7 import _GroupedNoRA

        indptr = _expert_offsets(expert_ids, self.local_num_experts)

        def factors(module: _RWKV7SGroupedLoRA | None):
            if module is None or not module._adapter_enabled:
                return None, None, 1.0
            ensure_params_ready((module.lora_A, module.lora_B))
            a = _GroupedNoRA.apply(module.lora_A) if module.use_nora and routed.size(0) else module.lora_A
            return a.bfloat16(), module.lora_B.bfloat16(), module.scaling

        if self.native_nvfp4_lora:
            layout = cmix_grouped_nvfp4_layout(expert_ids, indptr)

            def native(name: str, x: torch.Tensor, frozen: torch.Tensor | None = None):
                if getattr(self, f"{name}_fp4") is None:
                    self.refresh_nvfp4_cache(name)
                return _PerTokenNVFP4GroupedFn.apply(
                    x,
                    _packed_weight(self, name),
                    _packed_weight(self, f"{name}_t"),
                    layout,
                    indptr,
                    frozen,
                    *factors(getattr(self, f"{name}_lora")),
                )

            activated, up = native("up", routed)
            return native("down", activated, up)[0]

        def project(name: str, x: torch.Tensor) -> torch.Tensor:
            weight = getattr(self, f"{name}_proj")
            pack = self._weight_only_pack(name, weight)
            return _GroupedWeightOnlyFn.apply(x, weight, indptr, expert_ids, pack, None, True)

        def adapt(base: torch.Tensor, x: torch.Tensor, module: _RWKV7SGroupedLoRA | None) -> torch.Tensor:
            a, b, scaling = factors(module)
            if a is None:
                return base
            h = _GroupedBF16Fn.apply(x, a, indptr, True)
            y = _GroupedBF16Fn.apply(h, b, indptr, True)
            return base + (y if scaling == 1.0 else y * scaling)

        up = project("up", routed)
        activated = adapt(up, routed, self.up_lora).relu().square()
        # Keep the frozen result fixed even at a BF16 rounding boundary.
        # Differentiate the real activation once, through the correction.
        frozen = up.detach().relu().square()
        delta = adapt(project("down", activated - frozen), activated, self.down_lora)
        return project("down", frozen) + delta

    def _run_local(self, routed: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        bf16 = self.up_precision == self.down_precision == "bf16"
        supported = routed.dtype == torch.bfloat16 and triton is not None
        if bf16 and not self.expert_weight_only:
            if not supported or not _sm120(routed.device) or _flashinfer_op("grouped_mm_bf16") is None:
                return super()._run_local(routed, expert_ids)
        elif not bf16 and not (supported and _sm120(routed.device)):
            raise RuntimeError("RWKV7S FlashInfer low-precision experts require SM120+, BF16 inputs and Triton.")

        if self.native_nvfp4_lora or self.native_nvfp4_edge:
            return self._run_nvfp4_lora(routed, expert_ids)

        if self.expert_weight_only and routed.is_cuda:
            if not supported:
                raise RuntimeError("RWKV7S expert_weight_only requires BF16 inputs and Triton on CUDA.")
            required = ["grouped_mm_bf16"]
            if self.up_precision == "nvfp4_mixed":
                required.extend(("scaled_fp4_grouped_quantize", "nvfp4_kv_dequantize"))
            for op in required:
                if _flashinfer_op(op) is None:
                    raise RuntimeError(f"RWKV7S expert_weight_only requires FlashInfer {op}.")

        indptr = _expert_offsets(expert_ids, self.local_num_experts)
        layout = None
        # A disabled adapter is published as a zero B, without changing the
        # captured precision or the expert-parallel transfer dtype.
        wide = self.expert_weight_only and (self.up_lora is not None or self.down_lora is not None)

        def project(name: str, x: torch.Tensor) -> torch.Tensor:
            nonlocal layout
            weight = getattr(self, f"{name}_proj")
            precision = getattr(self, f"{name}_precision")
            lora = self.up_lora if name == "up" else self.down_lora
            if self.expert_weight_only:
                pack = self._weight_only_pack(name, weight)
                residual = None
                if lora is not None and lora._adapter_enabled:
                    # Direct grouped execution bypasses the adapter's DDP forward pre-hook.
                    ensure_params_ready((lora.lora_A, lora.lora_B))
                    residual = lora._forward_grouped(x.bfloat16(), indptr, out_dtype=torch.float32)
                result: torch.Tensor = _GroupedWeightOnlyFn.apply(x, weight, indptr, expert_ids, pack, residual, wide)
                return result.float() if name == "up" else result
            if precision in ("nvfp4_mixed", "nvfp4_all"):
                if not self._uses_nvfp4(name):
                    raise RuntimeError(
                        f"FlashInfer NVFP4 is unavailable for RWKV7S {name}_proj {tuple(weight.shape)}."
                    )
                if layout is None:
                    layout = _grouped_layout(expert_ids, indptr)
                if self.prepack_frozen_weights and not weight.requires_grad:
                    if getattr(self, f"{name}_fp4") is None:
                        self.refresh_nvfp4_cache(name)
                    w, wt = _packed_weight(self, name), _packed_weight(self, f"{name}_t")
                else:
                    w, wt = weight, None
                out: torch.Tensor = _PrepackedNVFP4GroupedFn.apply(x, w, wt, indptr, *layout)
            elif precision == "fp8":
                if _flashinfer_op("grouped_mm_fp8") is None:
                    raise RuntimeError("RWKV7S FP8 experts require FlashInfer grouped_mm_fp8.")
                scale = None
                if self.prepack_frozen_weights and not weight.requires_grad:
                    if getattr(self, f"{name}_fp8") is None:
                        self.refresh_nvfp4_cache(name)
                    weight = getattr(self, f"{name}_fp8").view(torch.float8_e4m3fn)
                    scale = getattr(self, f"{name}_fp8_scale")
                out = _GroupedFP8Fn.apply(x, weight, scale, indptr, expert_ids)
            else:
                if self.master_group is not None:
                    if getattr(self, f"{name}_bf16") is None:
                        self.refresh_nvfp4_cache(name)
                    weight = getattr(self, f"{name}_bf16")
                out = _GroupedBF16Fn.apply(x, weight, indptr, False)
            return out if lora is None else out + lora(x, m_indptr=indptr)

        activated = project("up", routed).relu().square()
        return project("down", activated if wide else activated.to(routed.dtype))


class _TERwkv7sExperts(_Rwkv7sEPExperts):
    """Dispatch RWKV-7S routed tokens to bias-free, non-gated TE grouped GEMMs."""

    def __init__(
        self,
        experts: Rwkv7sExperts,
        *,
        up_precision: RWKV7SLowPrecisionMode,
        down_precision: RWKV7SLowPrecisionMode,
        copy_weights: bool,
        ep_group: dist.ProcessGroup | None = None,
        ep_all_to_all_fp8: bool = False,
        ep_all_to_all_fp8_combine: bool = False,
        intra_group: dist.ProcessGroup | None = None,
        inter_group: dist.ProcessGroup | None = None,
        ep_overlap_chunks: int = 1,
    ) -> None:
        super().__init__(
            ep_group,
            ep_all_to_all_fp8=ep_all_to_all_fp8,
            ep_all_to_all_fp8_combine=ep_all_to_all_fp8_combine,
            intra_group=intra_group,
            inter_group=inter_group,
            ep_overlap_chunks=ep_overlap_chunks,
        )
        import transformer_engine.pytorch as te

        self.local_num_experts = experts.up_proj.size(0)
        self.up_precision = up_precision
        self.down_precision = down_precision
        options = dict(bias=False, params_dtype=torch.bfloat16, device=experts.up_proj.device)
        self.up_proj = te.GroupedLinear(
            self.local_num_experts, experts.hidden_dim, experts.intermediate_dim, **options
        )
        self.down_proj = te.GroupedLinear(
            self.local_num_experts, experts.intermediate_dim, experts.hidden_dim, **options
        )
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

    def _run_local(self, routed: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        import transformer_engine.pytorch as te

        offsets = _expert_offsets(expert_ids, self.local_num_experts)
        boundaries = offsets.tolist()
        num_routes = routed.size(0)

        up_recipe, up_align = _te_recipe(self.up_precision, routed.device)
        down_recipe, down_align = _te_recipe(self.down_precision, routed.device)
        alignment = max(up_align, down_align)
        splits = [
            ((end - start + alignment - 1) // alignment) * alignment for start, end in zip(boundaries, boundaries[1:])
        ]
        if num_routes == 0:
            # Keep a nonempty GEMM and zero wgrads so DDP can reduce this rank's experts.
            splits[0] = alignment

        padded_rows = sum(splits)
        if padded_rows != num_routes:
            padding_before = offsets.new_tensor(list(accumulate(splits, initial=0))) - offsets
            real_rows = torch.arange(num_routes, device=routed.device) + padding_before[expert_ids.long()]
            routed = routed.new_zeros(padded_rows, routed.size(-1)).index_copy_(0, real_rows, routed)

        with te.autocast(enabled=up_recipe is not None, recipe=up_recipe):
            up = self.up_proj(routed, splits)
        if self.up_lora is not None:
            up = up + self.up_lora(routed, splits=splits)
        activated = up.relu().square()
        with te.autocast(enabled=down_recipe is not None, recipe=down_recipe):
            down = self.down_proj(activated, splits)
        if self.down_lora is not None:
            down = down + self.down_lora(activated, splits=splits)

        return down.index_select(0, real_rows) if padded_rows != num_routes else down


def _replace_with_te_projections(
    hf_model: Any,
    model_config: RWKV7SModelConfig,
    ep_group: dist.ProcessGroup | None,
    *,
    dp_group: dist.ProcessGroup | None = None,
    intra_group: dist.ProcessGroup | None = None,
    inter_group: dist.ProcessGroup | None = None,
) -> None:
    """Select local projection backends while retaining a common EP transport."""
    precision = model_config.low_precision_mode
    edge_precision: RWKV7SLowPrecisionMode = "fp8" if precision == "nvfp4_mixed" else precision
    dense_precision: RWKV7SLowPrecisionMode = "bf16" if model_config.aligned_experts else edge_precision
    if model_config.aligned_experts:
        # Keep the native head for fused CE and SAPO unless RWKV7SLoRA targets it.
        hf_model.lm_head._rwkv7s_weight_only = True
    copy_weights = model_config.perform_initialization
    use_flashinfer = model_config.resolved_use_flashinfer_grouped_experts()
    use_te = model_config.use_te_projections and _TELinearBase is not torch.nn.Module
    if dense_precision == "fp8" and not use_te:
        raise ImportError("RWKV7S FP8 dense projections require Transformer Engine.")
    transport = dict(
        ep_group=ep_group,
        ep_all_to_all_fp8=model_config.resolved_ep_all_to_all_fp8(),
        ep_all_to_all_fp8_combine=model_config.resolved_ep_all_to_all_fp8_combine(),
        intra_group=intra_group,
        inter_group=inter_group,
        ep_overlap_chunks=model_config.ep_overlap_chunks,
    )
    master_options = dict(
        prepack_frozen_weights=model_config.prepack_frozen_weights,
        shard_frozen_bf16_master=model_config.shard_frozen_bf16_master,
        dp_group=dp_group,
    )

    def _swap(parent: torch.nn.Module, attr: str) -> None:
        linear = getattr(parent, attr)
        if not isinstance(linear, torch.nn.Linear) or linear.bias is not None:
            raise ValueError(f"Expected bias-free nn.Linear for TE projection '{attr}', got {type(linear).__name__}.")
        if model_config.aligned_experts:
            setattr(parent, attr, _FlashRWKV7SLinear(linear))
            return
        if use_flashinfer and model_config.prepack_frozen_weights and precision == "nvfp4_all":
            setattr(parent, attr, _FlashInferNVFP4Linear(linear, **master_options))
            return
        if not use_te:
            return
        te_linear = _TERwkv7sLinear(
            linear.in_features,
            linear.out_features,
            bias=False,
            params_dtype=linear.weight.dtype,
            device=linear.weight.device,
            precision=dense_precision,
        )
        te_linear.register_load_state_dict_pre_hook(_load_te_extra_state)
        if copy_weights and linear.weight.device.type != "meta":
            with torch.no_grad():
                te_linear.weight.copy_(linear.weight)
        setattr(parent, attr, te_linear)

    expert_options = dict(master_options) if use_flashinfer else {"copy_weights": copy_weights}
    layers = hf_model.model.layers
    edge = model_config.low_precision_edge_layers
    for i, layer in enumerate(layers):
        for name in ("r_proj", "k_proj", "v_proj", "o_proj"):
            _swap(layer.linear_attn, name)
        for name in ("up_proj", "down_proj"):
            _swap(layer.mlp.shared_experts, name)
        if not use_flashinfer and not use_te:
            layer.mlp.experts = _NativeRwkv7sExperts(layer.mlp.experts, **transport)
            continue
        backend = _FlashInferNVFP4Experts if use_flashinfer else _TERwkv7sExperts
        expert_precision = precision if edge <= i < len(layers) - edge else edge_precision
        if use_flashinfer:
            native = model_config.native_nvfp4_lora and expert_precision == "nvfp4_mixed"
            expert_options.update(
                native_nvfp4_lora=native,
                native_nvfp4_edge=model_config.native_nvfp4_lora and not native,
                expert_weight_only=model_config.aligned_experts and not native,
            )
        layer.mlp.experts = backend(
            layer.mlp.experts,
            up_precision=expert_precision,
            down_precision=expert_precision,
            **transport,
            **expert_options,
        )


def _rwkv7s_ep_feed_forward(
    mlp: Rwkv7sFeedForward,
    hidden_states: torch.Tensor,
    feed_forward_shift: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    layer_norm: torch.nn.LayerNorm | None = None,
    inference_metadata: tuple[torch.Tensor, torch.Tensor, int, object] | None = None,
    input_ids: torch.LongTensor | None = None,
    rosa_tokens: torch.LongTensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from transformers.integrations.flash_rwkv2 import load_flash_rwkv2

    if hidden_states.ndim != 3:
        from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sFeedForward

        return cast(
            tuple[torch.Tensor, torch.Tensor | None],
            Rwkv7sFeedForward.forward(
                mlp,
                hidden_states,
                feed_forward_shift=feed_forward_shift,
                residual=residual,
                layer_norm=layer_norm,
                inference_metadata=inference_metadata,
                input_ids=input_ids,
                rosa_tokens=rosa_tokens,
                **kwargs,
            ),
        )

    # Mirror HF's training path so the shared MLP can run while dispatch is in flight.
    flash_rwkv2 = load_flash_rwkv2()
    cu_seqlens = kwargs.pop("cu_seq_lens_q", None)
    normed = hidden_states.contiguous()
    dtype = normed.dtype
    shifted = flash_rwkv2.pretrain_cmix_tokenshift_bf16(
        normed.squeeze(0) if cu_seqlens is not None else normed,
        mlp.x_k.to(dtype).contiguous(),
        initial_shift=feed_forward_shift.contiguous() if feed_forward_shift is not None else None,
        cu_seqlens=cu_seqlens,
        return_final_state=feed_forward_shift is not None,
    )
    mixed, state_out = shifted if feed_forward_shift is not None else (shifted, None)
    normed_flat = normed.view(-1, normed.shape[-1])
    flat = mixed.reshape(-1, normed.shape[-1])
    _, topk_weights, topk_indices = mlp.gate(flat)

    def shared_experts(rows: torch.Tensor) -> torch.Tensor:
        return mlp.shared_experts(rows.to(mlp.x_k.dtype)).to(dtype).contiguous()

    experts = cast(_Rwkv7sEPExperts, mlp.experts)
    shared_out: torch.Tensor
    if experts.use_chunked_dispatch(flat):
        shared_chunks: list[torch.Tensor] = []

        def run_shared_chunk(rows: torch.Tensor) -> None:
            shared_chunks.append(shared_experts(rows))

        routed_out = experts(flat, topk_indices, topk_weights, run_shared_chunk=run_shared_chunk)
        shared_out = torch.cat(shared_chunks)
    else:

        def run_shared() -> None:
            nonlocal shared_out
            shared_out = shared_experts(flat)

        routed_out = experts(flat, topk_indices, topk_weights, run_shared=run_shared)
    # Preserve FP32 routed updates through DeepEmbed, ROSA and the residual add.
    routed_out = routed_out.contiguous()
    epilogue_kwargs = {"residual": None if residual is None else residual.contiguous().view(-1, normed.shape[-1])}
    if input_ids is not None:
        epilogue_kwargs.update(
            normed=normed_flat,
            input_ids=input_ids.reshape(-1).contiguous(),
            s_emb=mlp.s_emb.weight.to(dtype).contiguous(),
            s1=mlp.s1.to(dtype).contiguous(),
            s2=mlp.s2.to(dtype).contiguous(),
            s0=mlp.s0.to(dtype).contiguous(),
        )
    if rosa_tokens is not None:
        epilogue_kwargs.update(
            rosa_tokens=rosa_tokens.contiguous(),
            rosa_emb=mlp.rosa_emb.weight.to(dtype).contiguous(),
            rosa_proj=mlp.rosa_proj.weight.to(dtype).contiguous(),
        )
    output = flash_rwkv2.pretrain_cmix_deepembed_rosa_bf16(routed_out, shared_out, **epilogue_kwargs)
    return output.view_as(hidden_states), state_out


def _fp32_residual(module: torch.nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
    """Promote the post-embedding stream before the first attention addition."""
    return (args[0].float(), *args[1:])


def _ensure_fused_weights(*args: Any, modules: tuple[torch.nn.Module, ...]) -> None:
    """Wait at the consuming HF block for children whose forward is bypassed by a fused op."""
    ensure_params_ready(param for module in modules for param in module.parameters())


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

    def __init__(self, model_config: RWKV7SModelConfig, pg_collection: ProcessGroupCollection | None) -> None:
        super().__init__(config=model_config.transformer)
        from transformers import Rwkv7sConfig, Rwkv7sForCausalLM

        hf_config = Rwkv7sConfig(**model_config.resolved_hf_config())
        if getattr(hf_config, "architecture_version", None) != "rwkv7s":
            raise ValueError("RWKV7S requires transformers-rwkv with its RWKV-7S implementation.")
        if model_config.router_bias_update_rate < 0:
            raise ValueError("router_bias_update_rate must be nonnegative.")
        model_config.validate_low_precision()

        self.expert_weight_only = model_config.expert_weight_only
        self.aligned_experts = model_config.aligned_experts
        self.ep_size = model_config.expert_model_parallel_size
        self.pg_collection = pg_collection
        subgroup_size = model_config.resolved_ep_hierarchical_group_size(self.ep_size)
        self.ep_group = None
        self.ep_intra_group: dist.ProcessGroup | None = None
        self.ep_inter_group: dist.ProcessGroup | None = None
        if self.ep_size > 1:
            self.ep_group = getattr(pg_collection, "ep", None)
            if self.ep_group is None and dist.is_initialized():
                self.ep_group = mpu.get_expert_model_parallel_group(check_initialized=False)
            if self.ep_group is None or get_pg_size(self.ep_group) != self.ep_size:
                raise ValueError("RWKV7S requires an EP process group matching expert_model_parallel_size.")
            if subgroup_size is not None:
                self.ep_intra_group, self.ep_inter_group = _ep_subgroups(self.ep_group, subgroup_size)
        self.ep_rank = get_pg_rank(self.ep_group)
        self.local_num_experts = hf_config.num_experts // self.ep_size

        # Materialize only the local expert bank, including when training from scratch.
        init_on_meta = self.ep_size > 1 or not model_config.perform_initialization
        init_ctx = torch.device("meta") if init_on_meta else nullcontext()
        with init_ctx:
            self.hf = Rwkv7sForCausalLM(hf_config)
            if self.ep_size > 1:
                start = self.ep_rank * self.local_num_experts
                end = start + self.local_num_experts
                for layer in self.hf.model.layers:
                    experts = layer.mlp.experts
                    experts.up_proj = torch.nn.Parameter(experts.up_proj[start:end])
                    experts.down_proj = torch.nn.Parameter(experts.down_proj[start:end])
            if not model_config.perform_initialization:
                self._configure_projections(model_config)
        if init_on_meta:
            device = (
                torch.device("cpu")
                if model_config.use_cpu_initialization
                else torch.device("cuda", torch.cuda.current_device())
            )
            self.hf.to_empty(device=device)
            if model_config.perform_initialization:
                self.hf.init_weights()
                if self.ep_rank:
                    # The regular model seed can be shared by all EP ranks.
                    generator = torch.Generator(device=device).manual_seed(torch.initial_seed() + self.ep_rank)
                    with torch.no_grad():
                        for layer in self.hf.model.layers:
                            for param in layer.mlp.experts.parameters():
                                param.normal_(std=0.02, generator=generator)
            elif hf_config.tie_word_embeddings:
                self.hf.tie_weights()
        if model_config.perform_initialization:
            self._configure_projections(model_config)
        else:
            _mark_rwkv7s_fp32_tensors(self.hf)
        if model_config.native_nvfp4_lora:
            self.hf.model.layers[0].register_forward_pre_hook(_fp32_residual)
        if self.ep_size > 1 or self.aligned_experts:
            for layer in self.hf.model.layers:
                layer.mlp.forward = MethodType(_rwkv7s_ep_feed_forward, layer.mlp)
                if self.ep_size > 1:
                    for param in layer.mlp.experts.parameters():
                        param.allreduce = False

        self.router_bias_update_rate = model_config.router_bias_update_rate
        self._router_expert_counts: list[torch.Tensor | None] = [None] * len(self.hf.model.layers)
        self.head_metrics_eos_id: int | None = None
        self.head_metrics: dict[str, torch.Tensor] = {}

        self.wkv_checkpoint_interval = model_config.wkv_checkpoint_interval
        self._checkpoint_layers = model_config.checkpoint_strategy == "all" and model_config.checkpoint_layers
        self._checkpoint_context_fn = partial(_checkpoint_contexts, self.wkv_checkpoint_interval)
        self._configure_replica(
            model_config,
            pg_collection,
            share_embeddings_and_output_weights=bool(hf_config.tie_word_embeddings),
            checkpointing_kwargs={"context_fn": self._checkpoint_context_fn},
        )
        if model_config.freeze_inactive_modules:
            self._freeze_inactive_modules()
        self._register_fused_weight_hooks()
        if self.router_bias_update_rate > 0:
            self._register_router_load_hooks()

    def _register_fused_weight_hooks(self) -> None:
        # HF passes these weights directly to FlashRWKV2. Keep the final norm's
        # gather overlapped with the backbone and leave MoE dispatch independent.
        backbone = self.hf.model
        backbone.register_forward_pre_hook(partial(_ensure_fused_weights, modules=(backbone.embedding_norm,)))
        backbone.layers[-1].register_forward_hook(partial(_ensure_fused_weights, modules=(backbone.norm,)))
        for layer in backbone.layers:
            attn, mlp = layer.linear_attn, layer.mlp
            # Only native nn.Linear projections are fused into TimeMix. The
            # weight-only and TE projections run their own forward hooks.
            native = type(attn.r_proj) is torch.nn.Linear
            inputs = (layer.input_layernorm, layer.post_attention_layernorm, attn if native else attn.g_norm)
            layer.register_forward_pre_hook(partial(_ensure_fused_weights, modules=inputs))
            epilogue: tuple[torch.nn.Module, ...] = (mlp.s_emb, mlp.rosa_emb, mlp.rosa_proj)
            if native:  # Packed inference reads the router weight directly.
                epilogue += (mlp.gate,)
            mlp.register_forward_pre_hook(partial(_ensure_fused_weights, modules=epilogue))

    def _configure_projections(self, model_config: RWKV7SModelConfig) -> None:
        _mark_rwkv7s_fp32_tensors(self.hf)
        convert_module_to_dtype_except_fp32_marked(self.hf, torch.bfloat16)
        if (
            model_config.aligned_experts
            or model_config.use_te_projections
            or model_config.use_flashinfer_grouped_experts
            or self.ep_group is not None
        ):
            _replace_with_te_projections(
                self.hf,
                model_config,
                self.ep_group,
                intra_group=self.ep_intra_group,
                inter_group=self.ep_inter_group,
                dp_group=self._data_parallel_group() if model_config.shard_frozen_bf16_master else None,
            )

    def _data_parallel_group(self) -> dist.ProcessGroup | None:
        group = getattr(self.pg_collection, "dp", None)
        if group is None and mpu.is_initialized():
            group = mpu.get_data_parallel_group()
        return group

    def refresh_cache(self) -> None:
        """Drop weight-only execution caches or repack prepacked frozen projections after refit."""
        from megatron.bridge.peft.rwkv7 import _RWKV7LoRALinear

        for module in self.hf.modules():
            if isinstance(module, (_FlashInferNVFP4Linear, _FlashInferNVFP4Experts)):
                module.refresh_nvfp4_cache()
            elif isinstance(module, _RWKV7LoRALinear):
                module._merged_weight_cache = None

    def invalidate_updated_weights(self, *, release_frozen: bool = False) -> None:
        """Invalidate merged adapters without repacking frozen experts on tenant changes.

        Offloading also drops execution buffers. Rebuild lazily from resident
        masters on the next forward, after the offload interval has ended.
        """
        from megatron.bridge.peft.rwkv7 import _RWKV7LoRALinear

        if isinstance(self.hf.lm_head, _RWKV7LoRALinear):
            self.hf.lm_head._merged_weight_cache = None
        for layer in self.hf.model.layers:
            experts = layer.mlp.experts
            if release_frozen and experts.native_nvfp4_lora:
                for prefix in ("up", "up_t", "down", "down_t"):
                    for suffix in ("fp4", "sf", "alpha"):
                        setattr(experts, f"{prefix}_{suffix}", None)
            for name in ("up", "down"):
                if release_frozen or getattr(experts, f"{name}_proj").requires_grad:
                    experts._weight_only_cache.pop(name, None)
            attn, shared = layer.linear_attn, layer.mlp.shared_experts
            for proj in (attn.r_proj, attn.k_proj, attn.v_proj, attn.o_proj, shared.up_proj, shared.down_proj):
                if isinstance(proj, _RWKV7LoRALinear):
                    proj._merged_weight_cache = None

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: tuple[tuple[int, int, int], ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> ShardedStateDict:
        """Store expert shards using global expert coordinates and expert-DP replicas."""
        master_groups = {
            f"{path}.{name}": module.master_group
            for path, module in self.named_modules()
            if isinstance(module, (_FlashInferNVFP4Linear, _FlashInferNVFP4Experts))
            and module.master_group is not None
            for name in module.master_names
        }
        if self.ep_size == 1 and not master_groups:
            return super().sharded_state_dict(prefix, sharded_offsets, metadata)

        dp_group = self._data_parallel_group()
        edp_group = getattr(self.pg_collection, "expt_dp", None)
        if edp_group is None and mpu.is_initialized():
            edp_group = mpu.get_expert_data_parallel_group(with_gtp_remat=False)
        dp_replica = (0, 0, get_pg_rank(dp_group))
        edp_replica = (0, 0, get_pg_rank(edp_group))
        state = {}
        for name, param in self.state_dict(keep_vars=True).items():
            if name.endswith("_extra_state"):
                continue
            key = prefix + name
            if name in master_groups:
                group = master_groups[name]
                state[key] = ShardedTensor.from_rank_offsets(
                    key,
                    param,
                    *sharded_offsets,
                    (len(sharded_offsets), group.rank(), group.size()),
                    replica_id=(0, 0, 0),
                    prepend_axis_num=len(sharded_offsets),
                )
            elif self.ep_size == 1 or ".mlp.experts." not in name:
                state[key] = make_sharded_tensor_for_checkpoint(
                    param, key, prepend_offsets=sharded_offsets, replica_id=dp_replica, dp_cp_group=dp_group
                )
            elif param.ndim == 3:
                state[key] = ShardedTensor.from_rank_offsets(
                    key,
                    param,
                    *sharded_offsets,
                    (len(sharded_offsets), self.ep_rank, self.ep_size),
                    replica_id=edp_replica,
                    prepend_axis_num=len(sharded_offsets),
                )
            else:
                # One key per expert, preserving the EP=1 TE checkpoint layout.
                index = extract_expert_number_from_param(name)
                global_key = f"{key.rsplit('.weight', 1)[0]}.weight{self.ep_rank * self.local_num_experts + index}"
                state[key] = make_sharded_tensor_for_checkpoint(
                    param, global_key, prepend_offsets=sharded_offsets, replica_id=edp_replica, dp_cp_group=edp_group
                )
        return state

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
                if not self.training or not torch.is_grad_enabled() or _RECOMPUTING.get():
                    return
                ids = outputs[2].reshape(-1).long()
                counts = torch.zeros(num_experts + 1, dtype=torch.float32, device=ids.device)
                counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=counts.dtype))
                counts = counts[:num_experts]
                prev = self._router_expert_counts[idx]
                self._router_expert_counts[idx] = counts if prev is None else prev + counts

            layer.mlp.gate.register_forward_hook(_record_load)

    @torch.no_grad()
    def merge_lora(self) -> None:
        """Merge dense and grouped expert LoRA/NoRA adapters into base weights."""
        from megatron.bridge.peft.rwkv7 import _RWKV7SGroupedLoRA

        super().merge_lora()
        head = self.hf.lm_head
        if isinstance(head, _FlashRWKV7SLinear):
            # The native head can use fused CE again after the factors are removed.
            self.hf.lm_head = torch.nn.Linear(head.in_features, head.out_features, bias=False, device="meta")
            self.hf.lm_head.weight = head.weight
            self.hf.lm_head._rwkv7s_weight_only = True
            self.hf.lm_head.train(head.training)
        for layer in self.hf.model.layers:
            experts = layer.mlp.experts
            for name in ("up", "down"):
                lora = getattr(experts, f"{name}_lora", None)
                if not isinstance(lora, _RWKV7SGroupedLoRA):
                    continue
                lora.merge_into(experts, name, torch.Tensor.add_)
                setattr(experts, f"{name}_lora", None)

    @torch.no_grad()
    def update_router_bias(self, dp_group: dist.ProcessGroup | None = None, *, apply_update: bool = True) -> None:
        """Finalize an optimizer step and apply the aux-loss-free router bias update."""
        # MCore writes flat parameter buffers without incrementing the individual
        # tensors' version counters. This hook runs after the step even at rate 0.
        if apply_update and self.aligned_experts:
            self.invalidate_updated_weights()
        if self.router_bias_update_rate <= 0:
            return
        if not apply_update:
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
        if dp_group is None:
            dp_group = self._data_parallel_group()
        if get_pg_size(dp_group) > 1:
            dist.all_reduce(stacked, group=dp_group)
        for idx, layer in enumerate(self.hf.model.layers):
            counts = stacked[idx]
            violation = counts.mean() - counts
            layer.mlp.gate.e_score_correction_bias.add_(self.router_bias_update_rate * violation.sign())
            self._router_expert_counts[idx] = None

    def _uses_merged_head(self) -> bool:
        head = self.hf.lm_head
        return isinstance(getattr(head, "base_layer", head), _FlashRWKV7SLinear)

    def _head_loss(
        self,
        hidden: torch.Tensor,
        labels: torch.Tensor,
        *,
        project: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self._uses_merged_head():
            from transformers.integrations.flash_rwkv2 import load_flash_rwkv2

            # Keep the low-rank backward and bound the FP32 vocabulary workspace.
            targets = labels.reshape(-1).contiguous()
            stats: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

            def token_loss(logits: torch.Tensor, start: int, end: int) -> torch.Tensor:
                if not logits.is_cuda:
                    return F.cross_entropy(logits, targets[start:end], reduction="none")
                # Reuse two FP32 scalars per row when the checkpoint replays the projection.
                if start not in stats:
                    stats[start] = load_flash_rwkv2().pretrain_head_logprob_stats(logits)
                loss: torch.Tensor = _MergedHeadCrossEntropy.apply(logits, targets[start:end], *stats[start])
                return loss

            losses = self._head_readout(hidden, token_loss, project=project)
        else:
            losses = super()._head_loss(hidden, labels)
        if self.head_metrics_eos_id is not None and not _RECOMPUTING.get():
            self._accumulate_head_metrics(hidden, labels, losses, self.head_metrics_eos_id)
        return losses

    @torch.no_grad()
    def _accumulate_head_metrics(
        self, hidden: torch.Tensor, labels: torch.Tensor, losses: torch.Tensor, eos_id: int
    ) -> None:
        from transformers.integrations.flash_rwkv2 import load_flash_rwkv2

        spec = self._head_spec()
        if spec is None:
            if not self._uses_merged_head():
                raise ValueError("RWKV7S head metrics require a FlashRWKV2-compatible LM head.")
            project = self.hf.lm_head
        else:
            weight, a, b, scale, nora = spec
            project = partial(
                load_flash_rwkv2().pretrain_head_linear_bf16,
                weight=weight,
                lora_a=a,
                lora_b=b,
                lora_scale=scale,
                use_nora=nora,
            )
        targets = labels.reshape(-1)
        valid = targets != -100
        eos = valid & (targets == eos_id)
        totals = {
            "nll_sum": losses.reshape(-1).masked_fill(~valid, 0).sum(),
            "tokens_sum": valid.sum(),
            "eos_tokens_sum": eos.sum(),
            "correct_sum": targets.new_zeros((), dtype=torch.long),
            "eos_correct_sum": targets.new_zeros((), dtype=torch.long),
            "entropy_sum": losses.new_zeros((), dtype=torch.float32),
            "confidence_sum": losses.new_zeros((), dtype=torch.float32),
        }
        # Bound the FP32 vocabulary workspace even when the loss has chunking disabled.
        chunk_rows = self.head_chunk_size or 128
        rows = hidden.reshape(-1, hidden.size(-1))
        for start in range(0, targets.numel(), chunk_rows):
            band = slice(start, start + chunk_rows)
            log_probs = project(rows[band].contiguous()).log_softmax(-1)
            top, predicted = log_probs.max(-1)
            correct = predicted == targets[band]
            entropy = -log_probs.exp().mul_(log_probs).sum(-1)
            totals["correct_sum"] += correct.sum()
            totals["eos_correct_sum"] += (correct & eos[band]).sum()
            totals["entropy_sum"] += entropy.masked_fill_(~valid[band], 0).sum()
            totals["confidence_sum"] += top.exp().masked_fill_(~valid[band], 0).sum()
            del log_probs
        if not self.head_metrics:
            self.head_metrics = totals
        else:
            for key, value in totals.items():
                self.head_metrics[key] += value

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
        head_chunk_fn: Callable[[torch.Tensor, int, int], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Return batch-major logits, a chunked readout, or aligned token losses.

        Without labels, `head_chunk_fn(logits, start, end)` can reduce each
        FP32 vocabulary projection to a compact tensor with one row per token.
        Offsets index the flattened batch. Backward replays the projection and
        callback, so the callback must be free of side effects.
        """
        if self.head_metrics and not _RECOMPUTING.get():
            self.head_metrics = {}
        if head_chunk_fn is not None and labels is not None:
            raise ValueError("RWKV7S head_chunk_fn cannot be combined with labels.")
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

        interval = self.wkv_checkpoint_interval
        with _wkv_context(interval) if not self._checkpoint_layers and interval != 16 else nullcontext():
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
                # Build the differentiable adapter once, outside the state checkpoints too.
                project = self._head_projection() if self._uses_merged_head() else None
                forward_chunk = partial(self._forward_chunk, project=project)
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
                        loss, *next_states = checkpoint(
                            forward_chunk, *args, use_reentrant=False, context_fn=self._checkpoint_context_fn
                        )
                    else:
                        loss, *next_states = forward_chunk(*args)
                    losses.append(loss)
                    states = tuple(state.detach() if self.detach_infctx_state else state for state in next_states)
                return torch.cat(losses, dim=1)

            backbone = partial(
                self.hf.model,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                attention_mask=attention_mask,
                use_cache=False,
                rosa_ids=rosa_ids,
                cu_seq_lens_q=cu_seq_lens_q,
            )
            if labels is not None:
                return self._head_loss(backbone().last_hidden_state, labels)

            with torch.no_grad() if self.hf.config.train_autodeco else nullcontext():
                return self._head_readout(backbone().last_hidden_state, head_chunk_fn)

    def _head_projection(self) -> Callable[[torch.Tensor], torch.Tensor]:
        head = self.hf.lm_head
        if getattr(head, "_use_merged_weight", False):
            project = head._merged_head_projection()
            dtype = self.hf.model.norm.weight.dtype
            return lambda rows: project(rows.to(dtype))
        # Select the FP32 head independently of the backbone and preserve SAPO overrides.
        spec = self._head_spec()
        return lambda rows: self.hf._project_lm_head(rows, spec, spec is None)

    def _head_readout(
        self,
        hidden: torch.Tensor,
        head_chunk_fn: Callable[[torch.Tensor, int, int], torch.Tensor] | None,
        *,
        project: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if head_chunk_fn is None:
            spec = self._head_spec()
            logits: torch.Tensor = self.hf._project_lm_head(hidden, spec, spec is None)
            return logits.float()

        project = self._head_projection() if project is None else project

        def readout(rows: torch.Tensor, start: int, end: int) -> torch.Tensor:
            logits = project(rows)
            # A slice returned by the callback would retain the full vocabulary storage.
            return head_chunk_fn(logits.float(), start, end).clone()

        chunks = []
        rows = hidden.flatten(0, 1)
        chunk_size = self.head_chunk_size or 128
        for start in range(0, len(rows), chunk_size):
            end = min(start + chunk_size, len(rows))
            chunk_args = (rows[start:end], start, end)
            if torch.is_grad_enabled():
                chunks.append(checkpoint(readout, *chunk_args, use_reentrant=False))
            else:
                chunks.append(readout(*chunk_args))
        selected = torch.cat(chunks)
        return selected.reshape(*hidden.shape[:2], *selected.shape[1:])

    @staticmethod
    def _broadcast_scalar_loss(
        scalar_loss: torch.Tensor, labels: torch.Tensor, loss_mask: torch.Tensor | None
    ) -> torch.Tensor:
        """Distribute a scalar loss onto active token slots for Megatron's masked reduction."""
        active = (loss_mask > 0) if loss_mask is not None else (labels != -100)
        return torch.where(active, scalar_loss.float(), torch.zeros((), device=labels.device, dtype=torch.float32))

    def _forward_chunk(
        self,
        tokens: torch.Tensor,
        labels: torch.Tensor,
        rosa_ids: torch.Tensor,
        *states: torch.Tensor,
        project: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> tuple[torch.Tensor, ...]:
        from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sCache

        cache = Rwkv7sCache(self.hf.config)
        for index in range(len(states) // 3):
            cache.update_layer(index, *states[index * 3 : index * 3 + 3], training=True)
        hidden = self.hf.model(input_ids=tokens, cache=cache, use_cache=True, rosa_ids=rosa_ids).last_hidden_state
        next_states = tuple(
            state for index in range(len(self.hf.model.layers)) for state in cache.layer_states(index, hidden)
        )
        return self._head_loss(hidden, labels, project=project), *next_states
