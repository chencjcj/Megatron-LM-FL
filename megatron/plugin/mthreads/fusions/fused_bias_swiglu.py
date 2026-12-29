# Copyright (c) 2026, BAAI. All rights reserved.
"""Fused Triton SwiGLU overrides for MUSA (MTT S5000).

Enabled when ``FLAGSCALE_MUSA_TRITON_SWIGLU=1`` or ``FLAGSCALE_MUSA_S5000_OPT=1``
(and ``FLAGSCALE_MUSA_TRITON_WEIGHTED_SWIGLU=1`` for weighted SwiGLU). Falls back
to Megatron's core implementation otherwise or when Triton is unavailable.
"""

import torch

from megatron.core.fusions import fused_bias_swiglu
from megatron.plugin.mthreads._env import env_flag, s5000_opt_enabled

_SWIGLU_BLOCK = 1024

try:
    import triton as _triton
    import triton.language as tl

    @_triton.jit
    def _swiglu_fwd_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < n_cols
        a = tl.load(x_ptr + row * 2 * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(x_ptr + row * 2 * n_cols + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        out = a * tl.sigmoid(a) * b
        tl.store(out_ptr + row * n_cols + cols, out.to(out_ptr.dtype.element_ty), mask=mask)

    @_triton.jit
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

    @_triton.jit
    def _wswiglu_fwd_kernel(x_ptr, w_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        a = tl.load(x_ptr + row * 2 * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(x_ptr + row * 2 * n_cols + n_cols + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + row).to(tl.float32)
        out = a * tl.sigmoid(a) * b * w
        tl.store(out_ptr + row * n_cols + cols, out.to(out_ptr.dtype.element_ty), mask=mask)

    @_triton.jit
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

except Exception:
    _triton = None


def _use_triton_swiglu(y: torch.Tensor) -> bool:
    if _triton is None or y.device.type != "musa":
        return False
    return env_flag("FLAGSCALE_MUSA_TRITON_SWIGLU", s5000_opt_enabled()) or env_flag(
        "FLAGSCALE_MUSA_TRITON_WEIGHTED_SWIGLU", False
    )


def _use_triton_weighted_swiglu(y: torch.Tensor) -> bool:
    if _triton is None or y.device.type != "musa":
        return False
    return env_flag("FLAGSCALE_MUSA_TRITON_WEIGHTED_SWIGLU", False)


def swiglu(y: torch.Tensor) -> torch.Tensor:
    """``silu(y[..., :n]) * y[..., n:]`` with ``n = y.shape[-1] // 2``."""
    if not _use_triton_swiglu(y):
        return fused_bias_swiglu.swiglu.__wrapped__(y)
    if torch.is_grad_enabled() and y.requires_grad:
        return _TritonSwiGLUFunction.apply(y, False, False)
    return _triton_swiglu_fwd(y)


def _triton_swiglu_fwd(y: torch.Tensor) -> torch.Tensor:
    y = y.contiguous()
    n = y.shape[-1] // 2
    rows = y.numel() // y.shape[-1]
    out = torch.empty(*y.shape[:-1], n, dtype=y.dtype, device=y.device)
    if rows:
        _swiglu_fwd_kernel[(rows, _triton.cdiv(n, _SWIGLU_BLOCK))](y, out, n, BLOCK=_SWIGLU_BLOCK)
    return out


def _triton_swiglu_bwd(g: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    g, y = g.contiguous(), y.contiguous()
    n = y.shape[-1] // 2
    rows = y.numel() // y.shape[-1]
    dx = torch.empty_like(y)
    if rows:
        _swiglu_bwd_kernel[(rows, _triton.cdiv(n, _SWIGLU_BLOCK))](g, y, dx, n, BLOCK=_SWIGLU_BLOCK)
    return dx


def _triton_weighted_swiglu_fwd(y: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    y = y.contiguous()
    n = y.shape[-1] // 2
    rows = y.numel() // y.shape[-1]
    assert weights.numel() == rows
    out = torch.empty(*y.shape[:-1], n, dtype=y.dtype, device=y.device)
    if rows:
        _wswiglu_fwd_kernel[(rows,)](
            y, weights.contiguous(), out, n, BLOCK=_triton.next_power_of_2(n)
        )
    return out


def _triton_weighted_swiglu_bwd(
    g: torch.Tensor, y: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    g, y, weights = g.contiguous(), y.contiguous(), weights.contiguous()
    n = y.shape[-1] // 2
    rows = y.numel() // y.shape[-1]
    dx = torch.empty_like(y)
    dw = torch.empty_like(weights)
    if rows:
        _wswiglu_bwd_kernel[(rows,)](g, y, weights, dx, dw, n, BLOCK=_triton.next_power_of_2(n))
    return dx, dw


class _TritonBiasSwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, bias, fp8_input_store, cpu_offload_input):
        input_for_backward = input.to(torch.float8_e4m3fn) if fp8_input_store else input
        if cpu_offload_input:
            input_for_backward.activation_offloading = True
            bias.activation_offloading = True
        ctx.save_for_backward(input_for_backward, bias)
        ctx.ori_input_dtype = input.dtype
        ctx.fp8_input_store = fp8_input_store
        return _triton_swiglu_fwd(input + bias)

    @staticmethod
    def backward(ctx, grad_output):
        input, bias = ctx.saved_tensors
        input = input.to(ctx.ori_input_dtype) if ctx.fp8_input_store else input
        tmp = _triton_swiglu_bwd(grad_output, input + bias)
        return tmp, tmp, None, None


class _TritonSwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, fp8_input_store, cpu_offload_input):
        input_for_backward = input.to(torch.float8_e4m3fn) if fp8_input_store else input
        if cpu_offload_input:
            input_for_backward.activation_offloading = True
        ctx.save_for_backward(input_for_backward)
        ctx.ori_input_dtype = input.dtype
        ctx.fp8_input_store = fp8_input_store
        return _triton_swiglu_fwd(input)

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        input = input.to(ctx.ori_input_dtype) if ctx.fp8_input_store else input
        tmp = _triton_swiglu_bwd(grad_output, input)
        return tmp, None, None


class _TritonWeightedSwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weights, fp8_input_store):
        input_for_backward = input.to(torch.float8_e4m3fn) if fp8_input_store else input
        ctx.save_for_backward(input_for_backward, weights)
        ctx.ori_input_dtype = input.dtype
        ctx.fp8_input_store = fp8_input_store
        if _use_triton_weighted_swiglu(input):
            return _triton_weighted_swiglu_fwd(input, weights)
        return (_triton_swiglu_fwd(input) * weights).to(input.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        input, weights = ctx.saved_tensors
        input = input.to(ctx.ori_input_dtype) if ctx.fp8_input_store else input
        if _use_triton_weighted_swiglu(input):
            dx, dw = _triton_weighted_swiglu_bwd(grad_output, input, weights)
            return dx, dw, None
        w_dtype = weights.dtype
        dx = _triton_swiglu_bwd(grad_output * weights, input).to(input.dtype)
        dw = torch.sum(_triton_swiglu_fwd(input) * grad_output.to(w_dtype), dim=-1, keepdim=True)
        return dx, dw.to(w_dtype), None


def bias_swiglu_impl(input, bias, fp8_input_store=False, cpu_offload_input=False, clamp_value=None):
    """MUSA override for ``fused_bias_swiglu.bias_swiglu_impl``."""
    if (clamp_value is not None and clamp_value > 0) or not _use_triton_swiglu(input):
        return fused_bias_swiglu.bias_swiglu_impl.__wrapped__(
            input, bias, fp8_input_store, cpu_offload_input, clamp_value
        )
    ori_shape = input.shape
    assert len(ori_shape) in [2, 3]
    input = input.view(-1, ori_shape[-1])
    if bias is not None:
        output = _TritonBiasSwiGLUFunction.apply(input, bias, fp8_input_store, cpu_offload_input)
    else:
        output = _TritonSwiGLUFunction.apply(input, fp8_input_store, cpu_offload_input)
    return output if len(ori_shape) == 2 else output.view(ori_shape[0], ori_shape[1], -1)


def weighted_bias_swiglu_impl(input, bias, weights, fp8_input_store=False, clamp_value=None):
    """MUSA override for ``fused_bias_swiglu.weighted_bias_swiglu_impl``."""
    if (
        (clamp_value is not None and clamp_value > 0)
        or bias is not None
        or not (_use_triton_weighted_swiglu(input) or _use_triton_swiglu(input))
    ):
        return fused_bias_swiglu.weighted_bias_swiglu_impl.__wrapped__(
            input, bias, weights, fp8_input_store, clamp_value
        )
    ori_shape = input.shape
    assert len(ori_shape) in [2, 3]
    input = input.view(-1, ori_shape[-1])
    output = _TritonWeightedSwiGLUFunction.apply(input, weights, fp8_input_store)
    return output if len(ori_shape) == 2 else output.view(ori_shape[0], ori_shape[1], -1)
