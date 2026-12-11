# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Megatron training interface around the canonical HF RWKV-7S computation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from functools import cache
from itertools import accumulate
from types import MethodType
from typing import TYPE_CHECKING, Any, cast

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
from megatron.core.utils import get_pg_rank, get_pg_size, make_sharded_tensor_for_checkpoint
from torch.utils.checkpoint import checkpoint

from megatron.bridge.models.rwkv7.modeling_rwkv7 import _RWKV7ReplicaBase
from megatron.bridge.models.rwkv7s.rwkv7s_config import RWKV7SLowPrecisionMode, RWKV7SModelConfig
from megatron.bridge.utils.common_utils import extract_expert_number_from_param


if TYPE_CHECKING:
    from transformer_engine.common.recipe import Recipe
    from transformers.models.rwkv7s.modeling_rwkv7s import Rwkv7sExperts, Rwkv7sFeedForward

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


_RECOMPUTING = ContextVar("rwkv7s_checkpoint_recomputing", default=False)


@contextmanager
def _recompute_context() -> Iterator[None]:
    token = _RECOMPUTING.set(True)
    try:
        yield
    finally:
        _RECOMPUTING.reset(token)


def _checkpoint_contexts() -> tuple[AbstractContextManager[None], AbstractContextManager[None]]:
    return nullcontext(), _recompute_context()


_FP8_WIRE_DTYPE = torch.float8_e4m3fn
_FP8_WIRE_MAX = torch.finfo(_FP8_WIRE_DTYPE).max
_FP8_SCALE_MIN = 1e-30


def _pack_fp8_rows(rows: torch.Tensor) -> torch.Tensor:
    num_rows, width = rows.shape
    block_size = width if width % 128 else 128
    num_blocks = width // block_size
    if num_rows == 0:
        return rows.new_empty((0, width + 4 * num_blocks), dtype=torch.uint8)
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


class _DispatchAllToAll(torch.autograd.Function):
    """Exchange route weights and rows together in autograd to fix collective ordering on empty ranks."""

    @staticmethod
    def forward(
        ctx: Any,
        rows: torch.Tensor,
        weights: torch.Tensor,
        send_unique_splits: list[int],
        recv_unique_splits: list[int],
        send_route_splits: list[int],
        recv_route_splits: list[int],
        group: dist.ProcessGroup,
        fp8: bool,
        pre_dispatched: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.group = group
        ctx.fp8 = fp8
        ctx.send_unique_splits, ctx.recv_unique_splits = send_unique_splits, recv_unique_splits
        ctx.send_route_splits, ctx.recv_route_splits = send_route_splits, recv_route_splits
        if pre_dispatched is not None:
            recv_rows, recv_weights = pre_dispatched
            return recv_rows.view_as(recv_rows), recv_weights.view_as(recv_weights)
        weights_contig = weights.contiguous()
        recv_weights = weights_contig.new_empty(sum(recv_route_splits))
        dist.all_to_all_single(recv_weights, weights_contig, recv_route_splits, send_route_splits, group=group)
        recv_rows = _all_to_all_rows(rows, recv_unique_splits, send_unique_splits, group, fp8=fp8)
        return recv_rows, recv_weights

    @staticmethod
    def backward(
        ctx: Any, grad_rows: torch.Tensor | None, grad_weights: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        rows: torch.Tensor | None = None
        if ctx.needs_input_grad[0] and grad_rows is not None:
            send_rows = grad_rows.to(torch.bfloat16) if ctx.fp8 else grad_rows
            rows = _all_to_all_rows(
                send_rows, ctx.send_unique_splits, ctx.recv_unique_splits, ctx.group, fp8=False
            ).to(grad_rows.dtype)
        weights: torch.Tensor | None = None
        if ctx.needs_input_grad[1] and grad_weights is not None:
            weights = grad_weights.new_empty(sum(ctx.send_route_splits))
            dist.all_to_all_single(
                weights, grad_weights.contiguous(), ctx.send_route_splits, ctx.recv_route_splits, group=ctx.group
            )
        return rows, weights, None, None, None, None, None, None, None


class _WeightedPreCombine(torch.autograd.Function):
    """Weight and sum local expert outputs in chunks without materializing FP32 [routes, H] buffers."""

    _CHUNK_ROWS = 4096

    @staticmethod
    def forward(
        ctx: Any,
        local_out: torch.Tensor,
        route_weights: torch.Tensor,
        recv_indices: torch.Tensor,
        num_unique: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(local_out, route_weights, recv_indices)
        combined = local_out.new_zeros((num_unique, local_out.size(-1)))
        for idx, out, w in zip(
            recv_indices.split(_WeightedPreCombine._CHUNK_ROWS),
            local_out.split(_WeightedPreCombine._CHUNK_ROWS),
            route_weights.split(_WeightedPreCombine._CHUNK_ROWS),
            strict=True,
        ):
            combined.index_add_(0, idx, (out.float() * w.float().unsqueeze(-1)).to(local_out.dtype))
        return combined

    @staticmethod
    def backward(ctx: Any, grad_combined: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        local_out, route_weights, recv_indices = ctx.saved_tensors
        grad_local = local_out.new_empty(local_out.shape) if ctx.needs_input_grad[0] else None
        weight_chunks: list[torch.Tensor] = []
        offset = 0
        for idx, out, w in zip(
            recv_indices.split(_WeightedPreCombine._CHUNK_ROWS),
            local_out.split(_WeightedPreCombine._CHUNK_ROWS),
            route_weights.split(_WeightedPreCombine._CHUNK_ROWS),
            strict=True,
        ):
            grad_routed = grad_combined.index_select(0, idx)
            next_offset = offset + idx.size(0)
            if grad_local is not None:
                grad_local[offset:next_offset] = (grad_routed.float() * w.float().unsqueeze(-1)).to(local_out.dtype)
            if ctx.needs_input_grad[1]:
                weight_chunks.append((grad_routed.float() * out.float()).sum(dim=-1))
            offset = next_offset
        grad_weights: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            grad_weights = (
                torch.cat(weight_chunks).to(route_weights.dtype)
                if weight_chunks
                else route_weights.new_zeros(route_weights.shape)
            )
        return grad_local, grad_weights, None, None


class _CombineAllToAll(torch.autograd.Function):
    """Exchange pre-combined rows without FP8 quantization in the forward pass."""

    @staticmethod
    def forward(
        ctx: Any,
        rows: torch.Tensor,
        send_splits: list[int],
        recv_splits: list[int],
        group: dist.ProcessGroup,
        fp8: bool,
    ) -> torch.Tensor:
        ctx.group = group
        ctx.fp8 = fp8
        ctx.send_splits, ctx.recv_splits = send_splits, recv_splits
        send = rows.to(torch.bfloat16) if fp8 else rows
        return _all_to_all_rows(send, recv_splits, send_splits, group, fp8=False).to(rows.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        grad_rows = _all_to_all_rows(grad_output, ctx.send_splits, ctx.recv_splits, ctx.group, fp8=ctx.fp8)
        return grad_rows, None, None, None, None


def _dispatch_experts(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    local_num_experts: int,
    ep_group: dist.ProcessGroup | None,
    run_local: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    fp8: bool = False,
    run_shared: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Dispatch unique token rows per EP rank and combine expert contributions locally."""
    ep_size = get_pg_size(ep_group)
    # Start in HF's top-k-position-major order within each expert.
    expert_ids, order = top_k_index.T.reshape(-1).sort(stable=True)
    # HF uses num_experts as a sentinel for a masked route.
    ranks = torch.arange(ep_size + 1, device=expert_ids.device, dtype=expert_ids.dtype)
    route_offsets = torch.searchsorted(expert_ids, local_num_experts * ranks)
    num_routes = route_offsets[-1].item()
    expert_ids, order = expert_ids[:num_routes], order[:num_routes]
    num_tokens = max(hidden_states.size(0), 1)
    token_indices = order.remainder(num_tokens)
    weights = top_k_weights.T.reshape(-1).index_select(0, order)

    if ep_size == 1:
        rows = run_local(hidden_states.index_select(0, token_indices), expert_ids)
        output = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
        return output.index_add_(0, token_indices, (rows * weights.unsqueeze(-1)).to(output.dtype)).to(
            hidden_states.dtype
        )

    target_ranks = expert_ids // local_num_experts
    unique_keys, route_to_unique = torch.unique(
        target_ranks * num_tokens + token_indices, sorted=True, return_inverse=True
    )
    unique_offsets = torch.searchsorted(unique_keys, num_tokens * ranks)
    unique_tokens = unique_keys.remainder(num_tokens)
    send_counts = torch.stack((route_offsets.diff(), unique_offsets.diff()), dim=1)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=ep_group)
    (send_route_splits, send_unique_splits), (recv_route_splits, recv_unique_splits) = torch.stack(
        (send_counts.T, recv_counts.T)
    ).tolist()

    # Send each route's local expert and unique-row slot as one int64.
    slots = route_to_unique - unique_offsets.index_select(0, target_ranks)
    route_metadata = slots * local_num_experts + expert_ids.remainder(local_num_experts)
    recv_routes = route_metadata.new_empty(sum(recv_route_splits))
    dist.all_to_all_single(recv_routes, route_metadata, recv_route_splits, send_route_splits, group=ep_group)
    recv_unique_counts = recv_counts[:, 1].contiguous()
    source_offsets = torch.repeat_interleave(
        recv_unique_counts.cumsum(0) - recv_unique_counts,
        recv_counts[:, 0].contiguous(),
        output_size=recv_routes.numel(),
    )
    recv_indices = recv_routes // local_num_experts + source_offsets
    sorted_ids, local_order = recv_routes.remainder(local_num_experts).sort(stable=True)
    recv_indices = recv_indices.index_select(0, local_order)

    unique_rows = hidden_states.index_select(0, unique_tokens)
    comm_stream = None
    if run_shared is not None and hidden_states.is_cuda and dist.get_backend(ep_group) == "nccl":
        comm_stream = _ep_comm_stream(hidden_states.device)
    pre_dispatched: tuple[torch.Tensor, torch.Tensor] | None = None
    if comm_stream is not None:
        compute_stream = torch.cuda.current_stream(hidden_states.device)
        with torch.no_grad():
            weights_contig = weights.contiguous()
            recv_weights_buf = weights_contig.new_empty(sum(recv_route_splits))
            _all_to_all_single(
                recv_weights_buf, weights_contig, recv_route_splits, send_route_splits, ep_group, comm_stream
            )
            recv_rows_buf = _all_to_all_rows(
                unique_rows, recv_unique_splits, send_unique_splits, ep_group, fp8=fp8, comm_stream=comm_stream
            )
        run_shared()
        with torch.no_grad():
            compute_stream.wait_stream(comm_stream)
            if fp8:
                recv_rows_buf = _unpack_fp8_rows(recv_rows_buf, hidden_states.size(1), hidden_states.dtype)
        pre_dispatched = (recv_rows_buf, recv_weights_buf)
    received_unique, received_weights = _DispatchAllToAll.apply(
        unique_rows,
        weights,
        send_unique_splits,
        recv_unique_splits,
        send_route_splits,
        recv_route_splits,
        ep_group,
        fp8,
        pre_dispatched,
    )
    if run_shared is not None and comm_stream is None:
        run_shared()

    local_out = run_local(received_unique.index_select(0, recv_indices), sorted_ids)
    combined = _WeightedPreCombine.apply(
        local_out, received_weights.index_select(0, local_order), recv_indices, received_unique.size(0)
    )
    returned = _CombineAllToAll.apply(combined, recv_unique_splits, send_unique_splits, ep_group, fp8)
    output = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
    return output.index_add_(0, unique_tokens, returned.to(output.dtype)).to(hidden_states.dtype)


def _expert_offsets(expert_ids: torch.Tensor, local_num_experts: int) -> torch.Tensor:
    return torch.searchsorted(
        expert_ids, torch.arange(local_num_experts + 1, device=expert_ids.device, dtype=expert_ids.dtype)
    )


class _NativeRwkv7sExperts(torch.nn.Module):
    """Apply the native BF16 expert matrices received by this EP rank."""

    def __init__(self, experts: Rwkv7sExperts, ep_group: dist.ProcessGroup | None, *, ep_all_to_all_fp8: bool) -> None:
        super().__init__()
        self.up_proj = experts.up_proj
        self.down_proj = experts.down_proj
        self.local_num_experts = self.up_proj.size(0)
        self.ep_group = ep_group
        self.ep_all_to_all_fp8 = ep_all_to_all_fp8

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        *,
        run_shared: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        """Run routed BF16 expert MLPs and combine on the token rank."""
        return _dispatch_experts(
            hidden_states,
            top_k_index,
            top_k_weights,
            local_num_experts=self.local_num_experts,
            ep_group=self.ep_group,
            run_local=self._run_local,
            fp8=self.ep_all_to_all_fp8,
            run_shared=run_shared,
        )

    def _run_local(self, rows: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        boundaries = _expert_offsets(expert_ids, self.local_num_experts).tolist()
        outputs = [
            F.linear(F.linear(rows[start:end], self.up_proj[i]).relu().square(), self.down_proj[i])
            for i, (start, end) in enumerate(zip(boundaries, boundaries[1:]))
            if start != end
        ]
        # Preserve the gradient edge to the dispatch and both parameters on empty ranks.
        if not outputs:
            return F.linear(F.linear(rows, self.up_proj[0]).relu().square(), self.down_proj[0])
        return torch.cat(outputs)


class _TERwkv7sExperts(torch.nn.Module):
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
    ) -> None:
        super().__init__()
        import transformer_engine.pytorch as te

        self.local_num_experts = experts.up_proj.size(0)
        self.ep_group = ep_group
        self.ep_all_to_all_fp8 = ep_all_to_all_fp8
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        *,
        run_shared: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        """Run grouped ReLU-squared experts and combine their real routed rows."""
        return _dispatch_experts(
            hidden_states,
            top_k_index,
            top_k_weights,
            local_num_experts=self.local_num_experts,
            ep_group=self.ep_group,
            run_local=self._run_local,
            fp8=self.ep_all_to_all_fp8,
            run_shared=run_shared,
        )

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
        activated = up.relu().square()
        with te.autocast(enabled=down_recipe is not None, recipe=down_recipe):
            down = self.down_proj(activated, splits)

        return down.index_select(0, real_rows) if padded_rows != num_routes else down


def _replace_with_te_projections(
    hf_model: Any, model_config: RWKV7SModelConfig, ep_group: dist.ProcessGroup | None
) -> None:
    """Replace projections while keeping FlashRWKV2's T0 and readout outside TE autocast."""
    precision = model_config.low_precision_mode
    fp8_or_bf16: RWKV7SLowPrecisionMode = "bf16" if precision == "bf16" else "fp8"
    copy_weights = model_config.perform_initialization
    ep_all_to_all_fp8 = model_config.resolved_ep_all_to_all_fp8()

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
            ep_group=ep_group,
            ep_all_to_all_fp8=ep_all_to_all_fp8,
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

    shared_out: torch.Tensor

    def run_shared() -> None:
        nonlocal shared_out
        shared_out = mlp.shared_experts(flat.to(mlp.x_k.dtype)).to(dtype).contiguous()

    routed_out = mlp.experts(flat, topk_indices, topk_weights, run_shared=run_shared).to(dtype).contiguous()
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

        self.ep_size = model_config.expert_model_parallel_size
        self.ep_group = None
        if self.ep_size > 1:
            self.ep_group = getattr(pg_collection, "ep", None)
            if self.ep_group is None and dist.is_initialized():
                self.ep_group = mpu.get_expert_model_parallel_group(check_initialized=False)
            if get_pg_size(self.ep_group) != self.ep_size:
                raise ValueError("RWKV7S requires an EP process group matching expert_model_parallel_size.")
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
        if self.ep_size > 1:
            for layer in self.hf.model.layers:
                layer.mlp.forward = MethodType(_rwkv7s_ep_feed_forward, layer.mlp)
                for param in layer.mlp.experts.parameters():
                    param.allreduce = False

        self.router_bias_update_rate = model_config.router_bias_update_rate
        self._router_expert_counts: list[torch.Tensor | None] = [None] * len(self.hf.model.layers)

        self._configure_replica(
            model_config,
            pg_collection,
            share_embeddings_and_output_weights=bool(hf_config.tie_word_embeddings),
            checkpointing_kwargs={"context_fn": _checkpoint_contexts} if self.router_bias_update_rate else None,
        )
        if model_config.freeze_inactive_modules:
            self._freeze_inactive_modules()
        if self.router_bias_update_rate > 0:
            self._register_router_load_hooks()

    def _configure_projections(self, model_config: RWKV7SModelConfig) -> None:
        _mark_rwkv7s_fp32_tensors(self.hf)
        convert_module_to_dtype_except_fp32_marked(self.hf, torch.bfloat16)
        if model_config.use_te_projections:
            _replace_with_te_projections(self.hf, model_config, self.ep_group)
        elif self.ep_group is not None:
            ep_all_to_all_fp8 = model_config.resolved_ep_all_to_all_fp8()
            for layer in self.hf.model.layers:
                layer.mlp.experts = _NativeRwkv7sExperts(
                    layer.mlp.experts, self.ep_group, ep_all_to_all_fp8=ep_all_to_all_fp8
                )

    def _data_parallel_group(self) -> dist.ProcessGroup | None:
        group = getattr(self.pg_collection, "dp", None)
        if group is None and mpu.is_initialized():
            group = mpu.get_data_parallel_group()
        return group

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: tuple[tuple[int, int, int], ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> ShardedStateDict:
        """Store expert shards using global expert coordinates and expert-DP replicas."""
        if self.ep_size == 1:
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
            if ".mlp.experts." not in name:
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
                counts = torch.bincount(outputs[2].reshape(-1), minlength=num_experts)[:num_experts].to(torch.float32)
                prev = self._router_expert_counts[idx]
                self._router_expert_counts[idx] = counts if prev is None else prev + counts

            layer.mlp.gate.register_forward_hook(_record_load)

    @torch.no_grad()
    def update_router_bias(self, dp_group: dist.ProcessGroup | None = None, *, apply_update: bool = True) -> None:
        """Apply aux-loss-free sign update to FP32 ``e_score_correction_bias`` buffers."""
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
                    loss, *next_states = checkpoint(
                        self._forward_chunk, *args, use_reentrant=False, context_fn=_checkpoint_contexts
                    )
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
