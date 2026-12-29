# Copyright (c) 2026, BAAI. All rights reserved.
import torch
import triton
from flag_gems.fused.swiglu import dswiglu, swiglu_kernel
from flag_gems.ops.mul import mul
from flag_gems.ops.sigmoid import sigmoid, sigmoid_backward
from flag_gems.ops.sum import sum_dim


def sw(x, dtype=None):
    h = x.shape[-1] // 2
    assert x.shape[-1] == 2 * h and h > 0
    a = x.contiguous().view(-1, 2 * h)
    m = len(a)
    y = torch.empty((m, h), device=x.device, dtype=dtype or x.dtype)
    if m:
        swiglu_kernel[(triton.cdiv(m, 64), triton.cdiv(h, 64))](
            a, y, m, h, *a.stride(), *y.stride(), BLOCK_SIZE_M=64, BLOCK_SIZE_H=64
        )
    return y.view(*x.shape[:-1], h)


def bwd(g, x):
    return dswiglu(g, x) if x.numel() else torch.empty_like(x)


def weighted(x, w):
    if not x.numel():
        return sw(x)
    return mul(sw(x, torch.float32), w.reshape(*x.shape[:-1], 1)).to(x.dtype)


def weighted_bwd(g, x, w):
    if not x.numel():
        return torch.empty_like(x), torch.zeros_like(w)
    dx = bwd(mul(g.float(), w.reshape(*x.shape[:-1], 1)), x)
    dw = sum_dim(mul(sw(x, torch.float32), g.float()), [-1], True)
    return dx, dw.reshape_as(w).to(w.dtype)


class Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate):
        ctx.save_for_backward(x, gate)
        return mul(x.float(), sigmoid(gate.reshape_as(x).float())).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, g = ctx.saved_tensors
        s = sigmoid(g.reshape_as(x).float())
        dx = mul(dy.float(), s).to(x.dtype)
        dg = sigmoid_backward(mul(dy.float(), x.float()), s)
        return dx, dg.reshape_as(g).to(g.dtype)


def install():
    from megatron.plugin.mthreads.fusions import fused_bias_swiglu as f
    from megatron.plugin.mthreads.transformer import attention as a

    f._triton_swiglu_fwd = sw
    f._triton_swiglu_bwd = bwd
    f._triton_weighted_swiglu_fwd = weighted
    f._triton_weighted_swiglu_bwd = weighted_bwd
    a._FusedAttnOutputGate = Gate
