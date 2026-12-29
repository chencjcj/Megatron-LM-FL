# Copyright (c) 2026, BAAI. All rights reserved.
import importlib

import torch
from flag_gems.ops.add import add
from flag_gems.ops.mul import mul
from flag_gems.ops.rms_norm import rms_norm_backward, rms_norm_forward
from flag_gems.ops.rsqrt import rsqrt
from flag_gems.ops.sigmoid import sigmoid, sigmoid_backward
from flag_gems.ops.silu import silu, silu_backward
from flag_gems.ops.sub import sub
from flag_gems.ops.sum import sum_dim


def beta(x, scale=1.0):
    return mul(sigmoid(x.float()), scale)


def dbeta(x, dy, scale=1.0):
    return sigmoid_backward(mul(dy.float(), scale), sigmoid(x.float())).to(x.dtype)


def l2(x, eps=1e-6, output_dtype=None):
    a = x.contiguous().float().view(-1, x.size(-1))
    r = rsqrt(add(sum_dim(mul(a, a), [1], True), eps))
    return mul(a, r).reshape_as(x).to(output_dtype or x.dtype), r.view(x.shape[:-1])


def dl2(y, rstd, dy, eps=1e-6):
    a = y.contiguous().float().view(-1, y.size(-1))
    g = dy.contiguous().float().view_as(a)
    dot = sum_dim(mul(a, g), [1], True)
    return mul(sub(g, mul(a, dot)), rstd.reshape(-1, 1)).view_as(y).to(y.dtype)


class GatedRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, zero_centered):
        # Match the original adapter's reshape semantics for strided inputs.
        # Save contiguous BF16 copies only when needed, not full FP32 tensors.
        x = x.contiguous()
        gate = gate.contiguous()
        d = x.shape[-1]
        if gate.numel() != x.numel() or weight.numel() != d:
            raise ValueError('invalid gated RMS shapes')
        flat = x.view(-1, d)
        gates = gate.view(-1, d)
        output = torch.empty_like(x)
        out = output.view(-1, d)
        rstd = torch.empty(flat.shape[0], device=x.device, dtype=torch.float32)
        w = add(weight.float(), 1.0) if zero_centered else weight.float()
        for start in range(0, len(flat), 8192):
            end = min(start + 8192, len(flat))
            y, r = rms_norm_forward(flat[start:end].float(), [d], w, eps)
            out[start:end].copy_(mul(y, silu(gates[start:end].float())))
            rstd[start:end].copy_(r.reshape(-1))
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.eps = eps
        ctx.zero_centered = zero_centered
        return output

    @staticmethod
    def backward(ctx, dy):
        x, gate, weight, rstd = ctx.saved_tensors
        d = x.shape[-1]
        flat, gates = x.view(-1, d), gate.view(-1, d)
        grad = dy.reshape(-1, d)
        dx, dg = torch.empty_like(x), torch.empty_like(gate)
        dx_flat, dg_flat = dx.view(-1, d), dg.view(-1, d)
        w = add(weight.float(), 1.0) if ctx.zero_centered else weight.float()
        dw = torch.zeros_like(w, dtype=torch.float32)
        for start in range(0, len(flat), 8192):
            end = min(start + 8192, len(flat))
            a, b, g = flat[start:end].float(), gates[start:end].float(), grad[start:end].float()
            r = rstd[start:end]
            xx, ww = rms_norm_backward(mul(g, silu(b)), a, r, [d], w, ctx.eps)
            norm = mul(mul(a, r[:, None]), w)
            gg = silu_backward(mul(g, norm), b)
            dx_flat[start:end].copy_(xx)
            dg_flat[start:end].copy_(gg)
            # Never accumulate across row tiles in BF16.
            dw = add(dw, ww.float())
        return dx, dg, dw.to(weight.dtype), None, None


def install():
    from megatron.plugin.mthreads.qwen35_moe import reuse
    from megatron.plugin.mthreads.runtime_patches import gdn

    from . import decay

    chunk = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    gates = importlib.import_module("fla.ops.common.gate")
    gates.fused_beta_sigmoid_fwd = beta
    gates.fused_beta_sigmoid_bwd = dbeta
    for module in [chunk, reuse]:
        module.gdn_gate_chunk_cumsum = decay.forward
        module.chunk_local_cumsum = decay.scan
        module.gdn_gate_bwd = decay.backward
        module.l2norm_fwd = l2
        module.l2norm_bwd = dl2
        module.fused_beta_sigmoid_bwd = dbeta
    gdn.GatedRMSNorm = GatedRMS
