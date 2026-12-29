# Copyright (c) 2026, BAAI. All rights reserved.
"""Experimental sequence-local shared-expert linear with FP32 main_grad.

Installed only on validated benchmark instances. Gather fresh weights on
all forwards (including recompute); reduce weight gradients in FP32 across TP.
Requires equal contiguous TP weight shards, no bias/quantization/offload.
"""
import torch
import torch.distributed as dist

from .te_gemm import general_gemm


def gather_weight(weight, fc, group):
    world = group.size()
    rows, cols = weight.shape
    buf = weight.new_empty((world * rows, cols))
    dist.all_gather_into_tensor(buf, weight.contiguous(), group=group)
    if fc == 1:
        if rows % 2:
            raise ValueError("FC1 shards must contain equal gate/up parts")
        return (
            buf.view(world, 2, rows // 2, cols)
            .permute(1, 0, 2, 3)
            .reshape(world * rows, cols)
            .contiguous()
        )
    if fc == 2:
        return buf.view(world, rows, cols).permute(1, 0, 2).reshape(rows, world * cols).contiguous()
    raise ValueError("fc must be 1 or 2")


def local_weight_grad(total, fc, shape, group):
    world, rank = group.size(), group.rank()
    if fc == 1:
        return total.view(2, world, shape[0] // 2, shape[1])[:, rank].reshape(shape).contiguous()
    return total.view(shape[0], world, shape[1])[:, rank].contiguous()


class LocalSharedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, fc, group):
        if weight.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
            raise ValueError("Prototype requires BF16 input and weights")
        if not hasattr(weight, "main_grad") or weight.main_grad.dtype != torch.float32:
            raise ValueError("Prototype requires preallocated FP32 main_grad")
        full = gather_weight(weight, fc, group)
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        out, *_ = general_gemm(full, flat, out_dtype=x.dtype, layout="TN")
        ctx.save_for_backward(flat, full)
        ctx.weight = weight
        ctx.fc = fc
        ctx.group = group
        ctx.input_shape = x.shape
        return out.view(*x.shape[:-1], full.shape[0])

    @staticmethod
    def backward(ctx, grad):
        x, full = ctx.saved_tensors
        dy = grad.reshape(-1, grad.shape[-1]).contiguous()
        dx, *_ = general_gemm(full, dy, out_dtype=x.dtype, layout="NN", grad=True)
        dw, *_ = general_gemm(x, dy, out_dtype=torch.float32, layout="NT", grad=True)
        dist.all_reduce(dw, group=ctx.group)
        w = ctx.weight
        local = local_weight_grad(dw, ctx.fc, w.shape, ctx.group)
        with torch.no_grad():
            w.main_grad.add_(local)
        w.grad_added_to_main_grad = True
        # Real MCore DDP post-hook sees readiness but must not add this dummy again.
        dummy = torch.zeros_like(w)
        return dx.view(ctx.input_shape), dummy, None, None
