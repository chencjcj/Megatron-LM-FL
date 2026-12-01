# Copyright (c) BAAI Corporation.
"""Fused triton SwiGLU and weighted SwiGLU for MUSA.

``jit_fuser`` is a no-op off CUDA, so the core ``swiglu`` / ``swiglu_back`` and
their weighted MoE variants run as eager chunk + silu + mul (+ sigmoid, cat in
backward), several full passes over the [tokens, 2 * ffn] activation. Each
direction here is one read/write pass with fp32 math; outputs keep the input dtype.
The weighted variants round once, where the core version rounds swiglu(y) to
y.dtype before the weight multiply.
"""

import torch
import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit
def _swiglu_fwd_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    a = tl.load(x_ptr + row * 2 * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + row * 2 * n_cols + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    out = a * tl.sigmoid(a) * b
    tl.store(out_ptr + row * n_cols + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_bwd_kernel(g_ptr, x_ptr, dx_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    g = tl.load(g_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(x_ptr + row * 2 * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + row * 2 * n_cols + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(a)
    da = g * s * (1 + a * (1 - s)) * b
    db = g * a * s
    dt = dx_ptr.dtype.element_ty
    tl.store(dx_ptr + row * 2 * n_cols + cols, da.to(dt), mask=mask)
    tl.store(dx_ptr + row * 2 * n_cols + n_cols + cols, db.to(dt), mask=mask)


@triton.jit
def _wswiglu_fwd_kernel(x_ptr, w_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    a = tl.load(x_ptr + row * 2 * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + row * 2 * n_cols + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + row).to(tl.float32)
    out = a * tl.sigmoid(a) * b * w
    tl.store(out_ptr + row * n_cols + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _wswiglu_bwd_kernel(g_ptr, x_ptr, w_ptr, dx_ptr, dw_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    g = tl.load(g_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(x_ptr + row * 2 * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + row * 2 * n_cols + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + row).to(tl.float32)
    s = tl.sigmoid(a)
    gw = g * w
    da = gw * s * (1 + a * (1 - s)) * b
    db = gw * a * s
    dt = dx_ptr.dtype.element_ty
    tl.store(dx_ptr + row * 2 * n_cols + cols, da.to(dt), mask=mask)
    tl.store(dx_ptr + row * 2 * n_cols + n_cols + cols, db.to(dt), mask=mask)
    dw = tl.sum(a * s * b * g, axis=0)
    tl.store(dw_ptr + row, dw.to(dw_ptr.dtype.element_ty))


def _rows(y):
    return y.numel() // y.shape[-1]


def swiglu(y):
    """``silu(y1) * y2`` for ``y = [y1, y2]`` along the last dim."""
    y = y.contiguous()
    n = y.shape[-1] // 2
    rows = _rows(y)
    out = torch.empty(*y.shape[:-1], n, dtype=y.dtype, device=y.device)
    if rows:
        _swiglu_fwd_kernel[(rows, triton.cdiv(n, _BLOCK))](y, out, n, BLOCK=_BLOCK)
    return out


def swiglu_back(g, y):
    """Gradient of ``swiglu`` with respect to ``y``."""
    g, y = g.contiguous(), y.contiguous()
    n = y.shape[-1] // 2
    rows = _rows(y)
    dx = torch.empty_like(y)
    if rows:
        _swiglu_bwd_kernel[(rows, triton.cdiv(n, _BLOCK))](g, y, dx, n, BLOCK=_BLOCK)
    return dx


def weighted_swiglu(y, weights):
    """``swiglu(y) * weights`` (weights ``[..., 1]``) in one pass."""
    y = y.contiguous()
    n = y.shape[-1] // 2
    rows = _rows(y)
    assert weights.numel() == rows
    out = torch.empty(*y.shape[:-1], n, dtype=y.dtype, device=y.device)
    if rows:
        _wswiglu_fwd_kernel[(rows,)](
            y, weights.contiguous(), out, n, BLOCK=triton.next_power_of_2(n)
        )
    return out


def weighted_swiglu_back(g, y, weights):
    """(dy, dweights) of ``weighted_swiglu``; dweights is a per-row fp32 sum."""
    g, y, weights = g.contiguous(), y.contiguous(), weights.contiguous()
    n = y.shape[-1] // 2
    rows = _rows(y)
    dx = torch.empty_like(y)
    dw = torch.empty_like(weights)
    if rows:
        _wswiglu_bwd_kernel[(rows,)](g, y, weights, dx, dw, n, BLOCK=triton.next_power_of_2(n))
    return dx, dw
