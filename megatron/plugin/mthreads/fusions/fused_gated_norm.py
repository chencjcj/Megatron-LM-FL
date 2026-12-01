# Copyright (c) BAAI Corporation.
"""GDN output gated RMSNorm for MUSA.

The core triton kernel (megatron.core.fusions.fused_gated_norm) uses chained
boolean operators on constexpr tuples, which the Triton 3.2 shipped with MUSA does
not compile. This kernel computes rmsnorm(x) * (1 + w if zero-centered else w) *
silu(gate) in fp32 and rounds once (12.9 -> 3.2 ms vs the eager TE RMSNorm path
for Qwen3.6-35B-A3B at seq 32k); backward is one pass plus a per-program dweight
partial sum.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gated_rmsnorm_fwd(
    x, g, w, y, rstd, N, eps, ZC: tl.constexpr, D: tl.constexpr, BR: tl.constexpr
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.arange(0, D)
    m = (rows < N)[:, None]
    off = rows[:, None].to(tl.int64) * D + cols[None, :]
    b_x = tl.load(x + off, mask=m, other=0.0).to(tl.float32)
    b_g = tl.load(g + off, mask=m, other=0.0).to(tl.float32)
    b_w = tl.load(w + cols).to(tl.float32)
    if ZC:
        b_w += 1.0
    b_r = 1.0 / tl.sqrt(tl.sum(b_x * b_x, 1) / D + eps)
    b_y = b_x * b_r[:, None] * b_w[None, :] * (b_g * tl.sigmoid(b_g))
    tl.store(y + off, b_y.to(y.dtype.element_ty), mask=m)
    tl.store(rstd + rows, b_r, mask=rows < N)


@triton.jit
def _gated_rmsnorm_bwd(
    dy,
    x,
    g,
    w,
    rstd,
    dx,
    dg,
    dwp,
    N,
    ZC: tl.constexpr,
    D: tl.constexpr,
    BR: tl.constexpr,
    NL: tl.constexpr,
):
    cols = tl.arange(0, D)
    b_w = tl.load(w + cols).to(tl.float32)
    if ZC:
        b_w += 1.0
    b_dw = tl.zeros([BR, D], dtype=tl.float32)
    for i_l in range(NL):
        rows = (tl.program_id(0) * NL + i_l) * BR + tl.arange(0, BR)
        m = (rows < N)[:, None]
        off = rows[:, None].to(tl.int64) * D + cols[None, :]
        b_dy = tl.load(dy + off, mask=m, other=0.0).to(tl.float32)
        b_x = tl.load(x + off, mask=m, other=0.0).to(tl.float32)
        b_g = tl.load(g + off, mask=m, other=0.0).to(tl.float32)
        b_r = tl.load(rstd + rows, mask=rows < N, other=0.0)
        b_sg = tl.sigmoid(b_g)
        b_s = b_g * b_sg
        b_xh = b_x * b_r[:, None]
        b_u = b_xh * b_w[None, :]
        tl.store(
            dg + off, (b_dy * b_u * b_sg * (1 + b_g * (1 - b_sg))).to(dg.dtype.element_ty), mask=m
        )
        b_du = b_dy * b_s
        b_dw += b_du * b_xh
        b_dxh = b_du * b_w[None, :]
        b_c = tl.sum(b_dxh * b_xh, 1) / D
        tl.store(
            dx + off, (b_r[:, None] * (b_dxh - b_xh * b_c[:, None])).to(dx.dtype.element_ty), mask=m
        )
    tl.store(dwp + tl.program_id(0).to(tl.int64) * D + cols, tl.sum(b_dw, 0))


_BR, _NL = 16, 16


class GatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, zero_centered):
        shape = x.shape
        D = shape[-1]
        x = x.reshape(-1, D).contiguous()
        gate = gate.reshape(-1, D).contiguous()
        N = x.shape[0]
        y = torch.empty_like(x)
        rstd = torch.empty(N, dtype=torch.float32, device=x.device)
        _gated_rmsnorm_fwd[(triton.cdiv(N, _BR),)](
            x, gate, weight, y, rstd, N, eps, ZC=zero_centered, D=D, BR=_BR, num_warps=4
        )
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.zc = zero_centered
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x, gate, weight, rstd = ctx.saved_tensors
        N, D = x.shape
        dy = dy.reshape(N, D).contiguous()
        dx = torch.empty_like(x)
        dg = torch.empty_like(gate)
        NP = triton.cdiv(N, _BR * _NL)
        dwp = torch.empty(NP, D, dtype=torch.float32, device=x.device)
        _gated_rmsnorm_bwd[(NP,)](
            dy, x, gate, weight, rstd, dx, dg, dwp, N, ZC=ctx.zc, D=D, BR=_BR, NL=_NL, num_warps=4
        )
        return dx, dg, dwp.sum(0).to(weight.dtype), None, None


def fused_gated_norm(x, gate, weight, eps, zero_centered=False):
    """Same contract as the core fused_gated_norm; returns a tensor shaped like x."""
    d = x.shape[-1]
    out = GatedRMSNorm.apply(
        x.reshape(-1, d), gate.reshape(-1, d), weight, float(eps), bool(zero_centered)
    )
    return out.view(x.shape)
