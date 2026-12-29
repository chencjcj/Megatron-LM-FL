# Copyright (c) 2026, BAAI. All rights reserved.
"""Recompute the projection input, reuse the exact forward projection output.
Only valid for this BF16 TP4 sequence-parallel setup. State belongs to a
single checkpoint invocation, not a layer, rank-global cache or tensor ID.
"""
import functools
import importlib
import os
from types import MethodType

import torch
import torch.distributed as dist
from transformer_engine.pytorch.module.linear import _2X_ACC_DGRAD, _2X_ACC_WGRAD

from megatron.core.extensions.transformer_engine import TERowParallelLinear

from . import partial_moe, reuse_ag
from .solve import interleaved_kernel
from .te_gemm import general_gemm

counts = [0, 0, 0, 0]


class ReuseRow(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, saved, group):
        if (
            x.dtype != torch.bfloat16
            or w.dtype != x.dtype
            or saved.dtype != x.dtype
            or x.ndim != 3
            or saved.shape != (x.shape[0] // 4, x.shape[1], 3072)
            or x.shape[0] % 4
            or w.shape != (3072, 2048)
            or x.shape[-1] != 2048
            or w.main_grad.dtype != torch.float32
            or group.size() != 4
        ):
            raise RuntimeError("Unsupported row-parallel projection")
        ctx.save_for_backward(x, w)
        ctx.group = group
        counts[1] += 1
        return saved.detach()

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        shard = dy.reshape(-1, dy.shape[-1]).contiguous()
        total = dy.new_empty((shard.size(0) * 4, shard.size(1)))
        dist.all_gather_into_tensor(total, shard, group=ctx.group)
        dx, *_ = general_gemm(
            w, total, layout="NN", grad=True, out_dtype=x.dtype, use_split_accumulator=_2X_ACC_DGRAD
        )
        general_gemm(
            flat,
            total,
            layout="NT",
            grad=True,
            out_dtype=torch.float32,
            out=w.main_grad,
            accumulate=True,
            use_split_accumulator=_2X_ACC_WGRAD,
        )
        w.grad_added_to_main_grad = True
        counts[2] += 1
        return dx.view_as(x), torch.zeros_like(w), None, None


def attach_row(linear):
    if (
        not isinstance(linear, TERowParallelLinear)
        or linear.weight.shape != (3072, 2048)
        or not linear.sequence_parallel
        or linear.parallel_mode != "row"
        or not linear.fuse_wgrad_accumulation
        or linear.use_bias
        or not linear.weight.requires_grad
        or getattr(linear.weight, "zero_out_wgrad", False)
    ):
        raise RuntimeError("Unexpected row module")
    old = linear.forward

    def forward(self, x):
        state = partial_moe._scope.get()
        if state is None or not self.training:
            raise RuntimeError("Expected one training checkpoint")
        if not torch.is_grad_enabled():
            out, bias = old(x)
            if bias is not None or "row" in state:
                raise RuntimeError("Unexpected bias or nested projection")
            state["row"] = (id(self), out.detach())
            counts[0] += 1
            return out, None
        owner, saved = state.pop("row")
        if owner != id(self):
            raise RuntimeError("Wrong layer for projection")
        return ReuseRow.apply(x, self.weight, saved, self.tp_group), None

    linear.forward = MethodType(forward, linear)
    return lambda: setattr(linear, "forward", old)


def install(layers):
    undo_ag = reuse_ag.install()
    undos = []
    replay_layers = int(os.getenv("QWEN122B_PROJECTION_REPLAY_LAYERS", "8"))
    if not 8 <= replay_layers <= 25:
        raise ValueError("Expected 8..25 standard projection layers")
    for layer in layers:
        att = layer.self_attention
        proj = att.out_proj if hasattr(att, "out_proj") else att.linear_proj
        # Trade projection cache for recomputation on the first PP stage.
        if layer.layer_number > replay_layers:
            undos.append(attach_row(proj))
    mod = importlib.import_module("fla.ops.gated_delta_rule.chunk_fwd")
    original = mod.solve_tril

    @functools.wraps(original)
    def solve(A, cu_seqlens=None, chunk_indices=None, output_dtype=torch.float):
        if (
            A.dtype != torch.float32
            or A.shape[0] != 1
            or A.shape[-2:] != (16, 64)
            or not A.is_contiguous()
            or output_dtype != torch.bfloat16
            or cu_seqlens is None
            or chunk_indices is None
        ):
            return original(
                A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, output_dtype=output_dtype
            )
        y = torch.zeros_like(A, dtype=output_dtype)
        interleaved_kernel[(len(chunk_indices), 16)](
            A,
            y,
            cu_seqlens,
            chunk_indices,
            A.shape[1],
            16,
            64,
            False,
            True,
            "ieee",
            num_warps=4,
            num_stages=3,
        )
        counts[3] += 1
        return y

    mod.solve_tril = solve

    def undo():
        mod.solve_tril = original
        undo_ag()
        for fn in undos:
            fn()

    return undo
