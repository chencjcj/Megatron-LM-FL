# Copyright (c) 2026, BAAI. All rights reserved.
"""Fused Triton Attention._apply_output_gate override for MUSA (MTT S5000)."""

import torch

from megatron.core.transformer.attention import Attention
from megatron.plugin.mthreads._env import env_flag, s5000_opt_enabled

_GATE_BLOCK = 2048

try:
    import triton as _triton
    import triton.language as tl

    @_triton.jit
    def _attn_out_gate_fwd(x_ptr, g_ptr, y_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        off = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = off < N
        x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + off, mask=m, other=0.0).to(tl.float32)
        y = x * tl.sigmoid(g)
        tl.store(y_ptr + off, y.to(y_ptr.dtype.element_ty), mask=m)

    @_triton.jit
    def _attn_out_gate_bwd(dy_ptr, x_ptr, g_ptr, dx_ptr, dg_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        off = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = off < N
        dy = tl.load(dy_ptr + off, mask=m, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + off, mask=m, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        dx = dy * s
        dg = dy * x * s * (1.0 - s)
        tl.store(dx_ptr + off, dx.to(dx_ptr.dtype.element_ty), mask=m)
        tl.store(dg_ptr + off, dg.to(dg_ptr.dtype.element_ty), mask=m)

except Exception:
    _triton = None


class _FusedAttnOutputGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate):
        orig_gate_shape = gate.shape
        x_c = x.contiguous()
        g_c = gate.contiguous().view(x_c.shape)
        y = torch.empty_like(x_c)
        n = x_c.numel()
        _attn_out_gate_fwd[(_triton.cdiv(n, _GATE_BLOCK),)](
            x_c, g_c, y, n, BLOCK=_GATE_BLOCK, num_warps=8
        )
        ctx.save_for_backward(x_c, g_c)
        ctx.orig_gate_shape = orig_gate_shape
        return y

    @staticmethod
    def backward(ctx, dy):
        x_c, g_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)
        dg = torch.empty_like(g_c)
        n = x_c.numel()
        _attn_out_gate_bwd[(_triton.cdiv(n, _GATE_BLOCK),)](
            dy_c, x_c, g_c, dx, dg, n, BLOCK=_GATE_BLOCK, num_warps=8
        )
        return dx, dg.view(ctx.orig_gate_shape)


def apply_output_gate(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """MUSA override for ``Attention._apply_output_gate``."""
    if (
        _triton is not None
        and x.device.type == "musa"
        and env_flag("FLAGSCALE_MUSA_FUSED_ATTN_GATE", s5000_opt_enabled())
    ):
        return _FusedAttnOutputGate.apply(x, gate)
    return Attention._apply_output_gate.__wrapped__(self, x, gate)
