# Copyright (c) 2026, BAAI. All rights reserved.
"""MUSA Gated DeltaNet (GDN) ops, Triton fusions, and DSA Hadamard fallback.

``FLAGSCALE_MUSA_GDN_IMPL`` selects the GDN backend:
- ``torch`` (default): vectorized native-torch fp32 fallback (works without ``fla``).
- ``fla``: ``fla`` Triton kernels (filters ``num_warps < 4`` on
  ``chunk_bwd_kernel_dqkwg`` to avoid a MUSA Triton compiler assertion).

Optional performance flags (also enabled by ``FLAGSCALE_MUSA_S5000_OPT=1``):
- ``FLAGSCALE_MUSA_FLA_CONFIGS=1``: pin hot ``fla`` GDN kernels to S5000-tuned
  Triton launch configs.
- ``FLAGSCALE_MUSA_FLA_UNFUSED_KKT_SOLVE=1``: use the mathematically equivalent
  unfused ``kkt`` + ``solve_tril`` branch in ``fla`` to avoid register spills.
- ``FLAGSCALE_MUSA_GDN_IN_KERNEL_FUSE=1``: fuse Q/K L2Norm, decay gate, and
  beta sigmoid inside ``fla``'s ``chunk_gated_delta_rule`` with native GVA.
- ``FLAGSCALE_MUSA_GDN_FUSED_GATED_NORM=1``: fuse ``out_norm(x) * silu(gate)``
  into one Triton kernel per direction.
"""

import importlib
import inspect
import logging
import os
from functools import wraps

import torch
import torch.nn.functional as F

from megatron.plugin.mthreads._env import is_rank_0

logger = logging.getLogger(__name__)

_GDN_PATCHED = False
_GDN_FUSED_PATCHED = False
_GDN_ACTIVE_IMPL = None


# ---------------------------------------------------------------------------
# Native-torch Walsh-Hadamard transform (DSA indexer)
# ---------------------------------------------------------------------------


def _native_hadamard_transform(x, scale=1.0):
    """Native-torch fast Walsh-Hadamard transform along the last dim."""
    orig_dtype = x.dtype
    n = x.shape[-1]
    assert (n & (n - 1)) == 0, f"hadamard transform requires a power-of-two last dim, got {n}"
    y = x.float().contiguous()
    h = 1
    while h < n:
        y = y.view(*y.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2)
        y = y.reshape(*y.shape[:-3], n)
        h *= 2
    return (y * scale).to(orig_dtype)


def apply_musa_hadamard_patch():
    """Provide a native Hadamard transform for the DSA indexer on MUSA."""
    try:
        import megatron.core.transformer.experimental_attention_variant.dsa as dsa
    except Exception:
        return

    if getattr(dsa, "hadamard_transform", None) is None:
        dsa.hadamard_transform = _native_hadamard_transform
        if is_rank_0():
            logger.info(
                "[Megatron-LM-FL][MUSA] Patched DSA indexer hadamard_transform "
                "with native-torch FWHT."
            )


# ---------------------------------------------------------------------------
# Native-torch GDN fallback
# ---------------------------------------------------------------------------


def _native_l2norm(x, dim=-1, eps=1e-6):
    """Match ``fla.modules.l2norm.l2norm``: x * rsqrt(sum(x^2) + eps), fp32 math."""
    x_dtype = x.dtype
    x = x.float()
    y = x * torch.rsqrt(x.pow(2).sum(dim=dim, keepdim=True) + eps)
    return y.to(x_dtype)


def _causal_conv1d_dense(x, weight, bias, activation):
    # x: [b, s, d], weight: [d, w] -> depthwise causal conv over s.
    seq_len, width = x.shape[1], weight.shape[-1]
    out = F.conv1d(
        x.transpose(1, 2), weight.unsqueeze(1), bias=bias, padding=width - 1, groups=weight.shape[0]
    )[..., :seq_len]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    elif activation is not None:
        raise ValueError(f"Unsupported activation for MUSA causal_conv1d: {activation}")
    return out.transpose(1, 2)


def _native_causal_conv1d(
    x,
    weight,
    bias=None,
    residual=None,
    initial_state=None,
    output_final_state=False,
    activation=None,
    cu_seqlens=None,
    **kwargs,
):
    """Match the training-path contract of ``fla.modules.convolution.causal_conv1d``."""
    assert (
        initial_state is None and not output_final_state
    ), "MUSA causal_conv1d fallback does not support conv states"
    if cu_seqlens is None:
        y = _causal_conv1d_dense(x, weight, bias, activation)
    else:
        bounds = cu_seqlens.tolist()
        y = torch.cat(
            [
                _causal_conv1d_dense(x[:, s:e], weight, bias, activation)
                for s, e in zip(bounds[:-1], bounds[1:])
                if e > s
            ],
            dim=1,
        )
    if residual is not None:
        y = y + residual
    return y, None


def _unit_lower_triangular_inverse(m):
    """Inverse of unit lower-triangular ``m`` ([..., c, c], c a power of 2)."""
    c = m.shape[-1]
    assert c & (c - 1) == 0, "chunk size must be a power of 2"
    lead = m.shape[:-2]
    inv = torch.ones(*lead, c, 1, 1, dtype=m.dtype, device=m.device)
    s = 1
    while s < c:
        nb = c // (2 * s)
        blk = torch.diagonal(m.reshape(*lead, nb, 2 * s, nb, 2 * s), dim1=-4, dim2=-2)
        cmat = blk.movedim(-1, -3)[..., s:, :s]
        pair = inv.reshape(*lead, nb, 2, s, s)
        a_inv, d_inv = pair[..., 0, :, :], pair[..., 1, :, :]
        lower = -(d_inv @ cmat @ a_inv)
        inv = torch.cat(
            [torch.cat([a_inv, torch.zeros_like(a_inv)], -1), torch.cat([lower, d_inv], -1)], -2
        )
        s *= 2
    return inv.reshape(*lead, c, c)


def _fast_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=128,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
):
    """Vectorized torch chunked gated delta rule."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _native_l2norm(query, dim=-1, eps=1e-6)
        key = _native_l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    b, h, seq_len, dk = key.shape
    dv = value.shape[-1]
    c = chunk_size
    pad = (c - seq_len % c) % c
    if pad:
        query, key, value = [F.pad(x, (0, 0, 0, pad)) for x in (query, key, value)]
        beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
    n = (seq_len + pad) // c
    query = query * dk**-0.5

    query, key, value = [x.reshape(b, h, n, c, x.shape[-1]) for x in (query, key, value)]
    beta = beta.reshape(b, h, n, c, 1)
    g = g.reshape(b, h, n, c).cumsum(dim=-1)

    k_beta = key * beta
    v_beta = value * beta
    strict_upper = torch.ones(c, c, dtype=torch.bool, device=key.device).triu(1)
    decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).masked_fill(strict_upper, float("-inf")).exp()

    diag_and_upper = torch.ones(c, c, dtype=torch.bool, device=key.device).triu(0)
    nmat = (-(k_beta @ key.transpose(-1, -2)) * decay).masked_fill(diag_and_upper, 0)
    tmat = _unit_lower_triangular_inverse(torch.eye(c, dtype=nmat.dtype, device=nmat.device) - nmat)

    w_v = tmat @ v_beta
    k_cumdecay = tmat @ (k_beta * g.exp().unsqueeze(-1))
    attn_intra = (query @ key.transpose(-1, -2)) * decay
    q_decay = query * g.exp().unsqueeze(-1)
    g_last = g[..., -1:]
    k_state = key * (g_last - g).exp().unsqueeze(-1)

    state = (
        torch.zeros(b, h, dk, dv, dtype=torch.float32, device=key.device)
        if initial_state is None
        else initial_state.to(torch.float32)
    )
    w_v_s, k_cumdecay_s = w_v.unbind(2), k_cumdecay.unbind(2)
    k_state_t = k_state.transpose(-1, -2).unbind(2)
    state_decay = g_last.exp().unsqueeze(-1).unbind(2)
    states, v_news = [], []
    for i in range(n):
        states.append(state)
        v_new = w_v_s[i] - k_cumdecay_s[i] @ state
        v_news.append(v_new)
        state = state * state_decay[i] + k_state_t[i] @ v_new

    out = q_decay @ torch.stack(states, dim=2) + attn_intra @ torch.stack(v_news, dim=2)
    out = out.reshape(b, h, n * c, dv)[:, :, :seq_len]
    out = out.transpose(1, 2).contiguous().to(initial_dtype)
    return out, (state if output_final_state else None)


def _make_chunk_gated_delta_rule(torch_chunk_gated_delta_rule):
    def _native_chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        scale=None,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=None,
        **kwargs,
    ):
        assert (
            scale is None or abs(scale - q.shape[-1] ** -0.5) < 1e-8
        ), "MUSA chunk_gated_delta_rule fallback only supports the default scale"

        def run(q_, k_, v_, g_, beta_, state_):
            return torch_chunk_gated_delta_rule(
                q_,
                k_,
                v_,
                g=g_,
                beta=beta_,
                initial_state=state_,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )

        if cu_seqlens is None:
            return run(q, k, v, g, beta, initial_state)

        assert initial_state is None, "initial_state with cu_seqlens is unsupported"
        bounds = cu_seqlens.tolist()
        outs, states = [], []
        for s, e in zip(bounds[:-1], bounds[1:]):
            if e <= s:
                continue
            o, st = run(q[:, s:e], k[:, s:e], v[:, s:e], g[:, s:e], beta[:, s:e], None)
            outs.append(o)
            states.append(st)
        final = torch.cat(states, dim=0) if output_final_state else None
        return torch.cat(outs, dim=1), final

    return _native_chunk_gated_delta_rule


# ---------------------------------------------------------------------------
# fla Triton GDN backend & S5000 launch configs
# ---------------------------------------------------------------------------


def drop_fla_autotune_configs(kernel, predicate):
    """Remove autotune configs matching ``predicate`` from a fla Triton kernel."""
    tuner = kernel
    while not hasattr(tuner, "configs"):
        tuner = tuner.fn
    kept = [c for c in tuner.configs if not predicate(c)]
    assert kept, "all autotune configs were filtered out"
    tuner.configs = kept


def _install_unfused_kkt_solve(chunk_fwd, chunk) -> None:
    """Select the unfused intra-chunk path on MUSA without spoofing FLA hardware.

    FLA imports this function into ``chunk`` by value. Validate both references
    and the helper signatures before replacing either, so unsupported versions
    fail before a partially installed patch can affect training.
    """
    original = chunk_fwd.chunk_gated_delta_rule_fwd_intra
    if getattr(original, "_musa_unfused_kkt_solve", False):
        return
    if chunk.chunk_gated_delta_rule_fwd_intra is not original:
        raise RuntimeError("Unsupported FLA intra-chunk alias; cannot install MUSA unfused KKT")
    required = {
        "chunk_gated_delta_rule_fwd_intra": {
            "k",
            "v",
            "g",
            "beta",
            "cu_seqlens",
            "chunk_size",
            "chunk_indices",
        },
        "chunk_scaled_dot_kkt_fwd": {
            "k",
            "g",
            "beta",
            "cu_seqlens",
            "chunk_indices",
            "chunk_size",
            "output_dtype",
        },
        "solve_tril": {"A", "cu_seqlens", "chunk_indices", "output_dtype"},
        "recompute_w_u_fwd": {"k", "v", "beta", "A", "g", "cu_seqlens", "chunk_indices"},
        "prepare_chunk_indices": {"cu_seqlens", "chunk_size"},
    }
    for name, parameters in required.items():
        function = getattr(chunk_fwd, name, None)
        if not callable(function) or not parameters.issubset(
            inspect.signature(function).parameters
        ):
            raise RuntimeError(f"Unsupported FLA {name} API for MUSA unfused KKT")

    @wraps(original)
    def unfused(k, v, g=None, beta=None, cu_seqlens=None, chunk_size=64, chunk_indices=None):
        if k.device.type != "musa" or chunk_size != 64:
            return original(k, v, g, beta, cu_seqlens, chunk_size, chunk_indices)
        if chunk_indices is None and cu_seqlens is not None:
            chunk_indices = chunk_fwd.prepare_chunk_indices(cu_seqlens, chunk_size)
        matrix = chunk_fwd.chunk_scaled_dot_kkt_fwd(
            k=k,
            g=g,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            output_dtype=torch.float32,
        )
        matrix = chunk_fwd.solve_tril(
            A=matrix, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, output_dtype=k.dtype
        )
        w, u = chunk_fwd.recompute_w_u_fwd(
            k=k, v=v, beta=beta, A=matrix, g=g, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
        )
        return w, u, matrix

    unfused._musa_unfused_kkt_solve = True
    chunk_fwd.chunk_gated_delta_rule_fwd_intra = unfused
    chunk.chunk_gated_delta_rule_fwd_intra = unfused


def _apply_fla_musa_configs():
    """Pin hot fla GDN kernels to configs swept on MTT S5000."""
    import triton
    from fla.modules.causal_conv1d import ops as conv1d_ops
    from fla.ops.common import chunk_delta_h, chunk_o
    from fla.ops.common.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd_kernel
    from fla.ops.gated_delta_rule import chunk_fwd, wy_fast

    solve_tril_mod = importlib.import_module("fla.ops.utils.solve_tril")

    pinned = [
        (chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64, {"BV": 64}, 8, 1),
        (chunk_delta_h.chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64, {"BV": 32}, 8, 1),
        (wy_fast.prepare_wy_repr_bwd_kernel, {}, 8, 3),
        (chunk_o.chunk_bwd_kernel_dqkwg, {}, 16, 3),
        (chunk_fwd.chunk_gated_delta_rule_fwd_kkt_solve_kernel, {"BK": 16}, 4, 1),
        (chunk_o.chunk_fwd_kernel_o, {"BK": 64, "BV": 128}, 16, 2),
        (chunk_scaled_dot_kkt_fwd_kernel, {"BK": 32}, 8, 2),
        (solve_tril_mod.merge_16x16_to_64x64_inverse_kernel, {"DOT_PRECISION": "ieee"}, 4, 3),
        (conv1d_ops.causal_conv1d_fwd_kernel, {"BD": 64}, 8, 2),
        (conv1d_ops.causal_conv1d_bwd_kernel, {"BD": 16}, 8, 2),
        (wy_fast.recompute_w_u_fwd_kernel, {}, 16, 2),
    ]
    for kernel, kwargs, num_warps, num_stages in pinned:
        tuner = kernel
        while not hasattr(tuner, "configs"):
            tuner = tuner.fn
        tuner.configs = [triton.Config(kwargs, num_warps=num_warps, num_stages=num_stages)]
        if hasattr(tuner, "cache"):
            tuner.cache.clear()
    if is_rank_0():
        logger.info("[Megatron-LM-FL][MUSA] Pinned fla GDN kernel configs for S5000.")


def apply_musa_gdn_patch(pin_fla_configs: bool = False, unfused_kkt_solve: bool = False):
    """Install GatedDeltaNet ops (native-torch fallback or fla Triton). Idempotent."""
    global _GDN_PATCHED, _GDN_ACTIVE_IMPL
    if _GDN_PATCHED:
        return

    try:
        import megatron.core.ssm.gated_delta_net as gdn
    except Exception:
        return

    impl = (
        (
            os.environ.get("FLAGSCALE_MUSA_GDN_IMPL")
            or os.environ.get("MG_FL_MUSA_GDN_IMPL")
            or "torch"
        )
        .strip()
        .lower()
    )
    if impl == "fla":
        from fla.modules.convolution import causal_conv1d
        from fla.modules.l2norm import l2norm
        from fla.ops.common import chunk_o
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        # MUSA Triton compiler aborts on chunk_bwd_kernel_dqkwg with num_warps=2.
        drop_fla_autotune_configs(chunk_o.chunk_bwd_kernel_dqkwg, lambda c: c.num_warps < 4)
        if unfused_kkt_solve:
            _install_unfused_kkt_solve(
                importlib.import_module("fla.ops.gated_delta_rule.chunk_fwd"),
                importlib.import_module("fla.ops.gated_delta_rule.chunk"),
            )
        if pin_fla_configs:
            _apply_fla_musa_configs()
        gdn.causal_conv1d = causal_conv1d
        gdn.l2norm = l2norm
        gdn.chunk_gated_delta_rule = chunk_gated_delta_rule
        gdn.HAVE_FLA = True
        _GDN_ACTIVE_IMPL = "fla"
        _GDN_PATCHED = True
        if is_rank_0():
            logger.info("[Megatron-LM-FL][MUSA] Using fla Triton kernels for GatedDeltaNet.")
        return

    if impl != "torch":
        raise ValueError(f"FLAGSCALE_MUSA_GDN_IMPL={impl!r}; expected 'fla' or 'torch'")

    gdn.causal_conv1d = _native_causal_conv1d
    gdn.l2norm = _native_l2norm
    gdn.chunk_gated_delta_rule = _make_chunk_gated_delta_rule(_fast_chunk_gated_delta_rule)
    gdn.HAVE_FLA = True
    _GDN_ACTIVE_IMPL = "torch"
    _GDN_PATCHED = True
    if is_rank_0():
        logger.info(
            "[Megatron-LM-FL][MUSA] Patched GatedDeltaNet ops with native-torch fallback "
            "(impl=torch)."
        )


# ---------------------------------------------------------------------------
# GDN glue fusions: fused gated RMSNorm & in-kernel QK-L2Norm / gate / beta
# ---------------------------------------------------------------------------

try:
    import triton as _triton
    import triton.language as tl

    @_triton.jit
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

    @_triton.jit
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
                dg + off,
                (b_dy * b_u * b_sg * (1 + b_g * (1 - b_sg))).to(dg.dtype.element_ty),
                mask=m,
            )
            b_du = b_dy * b_s
            b_dw += b_du * b_xh
            b_dxh = b_du * b_w[None, :]
            b_c = tl.sum(b_dxh * b_xh, 1) / D
            tl.store(
                dx + off,
                (b_r[:, None] * (b_dxh - b_xh * b_c[:, None])).to(dx.dtype.element_ty),
                mask=m,
            )
        tl.store(dwp + tl.program_id(0).to(tl.int64) * D + cols, tl.sum(b_dw, 0))

except Exception:
    _triton = None

_BR, _NL = 16, 16


class GatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, zero_centered):
        shape = x.shape
        d = shape[-1]
        x = x.reshape(-1, d).contiguous()
        gate = gate.reshape(-1, d).contiguous()
        n = x.shape[0]
        y = torch.empty_like(x)
        rstd = torch.empty(n, dtype=torch.float32, device=x.device)
        _gated_rmsnorm_fwd[(_triton.cdiv(n, _BR),)](
            x, gate, weight, y, rstd, n, eps, ZC=zero_centered, D=d, BR=_BR, num_warps=4
        )
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.zc = zero_centered
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x, gate, weight, rstd = ctx.saved_tensors
        n, d = x.shape
        dy = dy.reshape(n, d).contiguous()
        dx = torch.empty_like(x)
        dg = torch.empty_like(gate)
        np_ = _triton.cdiv(n, _BR * _NL)
        dwp = torch.empty(np_, d, dtype=torch.float32, device=x.device)
        _gated_rmsnorm_bwd[(np_,)](
            dy, x, gate, weight, rstd, dx, dg, dwp, n, ZC=ctx.zc, D=d, BR=_BR, NL=_NL, num_warps=4
        )
        return dx, dg, dwp.sum(0).to(weight.dtype), None, None


def _norm_params(norm):
    w = getattr(norm, "weight", None)
    eps = getattr(norm, "eps", None)
    if eps is None:
        eps = getattr(norm, "epsilon", None)
    zc = getattr(norm, "zero_centered_gamma", None)
    if w is None or eps is None or zc is None or getattr(norm, "bias", None) is not None:
        return None
    if type(norm).__name__ not in ("RMSNorm", "TENorm") and "RMSNorm" not in type(norm).__name__:
        return None
    return w, float(eps), bool(zc)


def apply_musa_gdn_fused_patch(in_kernel: bool = False, fused_gated_norm: bool = False):
    """Apply GDN glue fusions (in-kernel QK-L2Norm/gate/beta+GVA, fused gated RMSNorm)."""
    global _GDN_FUSED_PATCHED
    if _GDN_FUSED_PATCHED or not (in_kernel or fused_gated_norm):
        return
    try:
        import megatron.core.ssm.gated_delta_net as gdn
    except Exception:
        return

    cls = gdn.GatedDeltaNet
    in_kernel_active = in_kernel and _GDN_ACTIVE_IMPL == "fla"
    if in_kernel_active:
        orig_prep = cls._prepare_qkv_for_gated_delta_rule
        orig_gb = cls._compute_g_and_beta
        orig_fwd = cls.forward

        def _uses_fla_gdr(self):
            fla_gdr = getattr(gdn, "chunk_gated_delta_rule", None)
            if fla_gdr is None:
                return False
            orig_gdr = getattr(self, "_musa_orig_gdr", self.gated_delta_rule)
            return orig_gdr is fla_gdr

        def _prepare_qkv_in_kernel(self, qkv, gate, beta, alpha, batch, seq_len):
            if not _uses_fla_gdr(self):
                return orig_prep(self, qkv, gate, beta, alpha, batch, seq_len)
            qk_dim = self.qk_dim_local_tp // self.cp_size
            v_dim = self.v_dim_local_tp // self.cp_size
            query, key, value = torch.split(qkv, [qk_dim, qk_dim, v_dim], dim=-1)
            query = query.reshape(batch, seq_len, -1, self.key_head_dim).contiguous()
            key = key.reshape(batch, seq_len, -1, self.key_head_dim).contiguous()
            value = value.reshape(batch, seq_len, -1, self.value_head_dim).contiguous()
            return (query, key, value, gate.contiguous(), beta.contiguous(), alpha.contiguous())

        def _compute_g_and_beta_passthrough(self, A_log_local_cp, dt_bias_local_cp, alpha, beta):
            if not _uses_fla_gdr(self):
                return orig_gb(self, A_log_local_cp, dt_bias_local_cp, alpha, beta)
            self._musa_gdn_in_kernel_args = (A_log_local_cp, dt_bias_local_cp)
            return alpha, beta

        def _make_gdr_wrapper(orig_gdr, owner):
            def _wrapped_gdr(
                q,
                k,
                v,
                g=None,
                beta=None,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=False,
                cu_seqlens=None,
                **kwargs,
            ):
                ik = getattr(owner, "_musa_gdn_in_kernel_args", None)
                if ik is not None:
                    owner._musa_gdn_in_kernel_args = None
                    A_log_local, dt_bias_local = ik
                    return orig_gdr(
                        q,
                        k,
                        v,
                        g=g,
                        beta=beta,
                        initial_state=initial_state,
                        output_final_state=output_final_state,
                        use_qk_l2norm_in_kernel=owner.use_qk_l2norm,
                        use_gate_in_kernel=True,
                        A_log=A_log_local,
                        dt_bias=dt_bias_local,
                        use_beta_sigmoid_in_kernel=True,
                        cu_seqlens=cu_seqlens,
                        **kwargs,
                    )
                return orig_gdr(
                    q,
                    k,
                    v,
                    g=g,
                    beta=beta,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    cu_seqlens=cu_seqlens,
                    **kwargs,
                )

            return _wrapped_gdr

        def _forward_in_kernel(self, *args, **kwargs):
            if not getattr(self, "_musa_gdr_wrapped", False) and _uses_fla_gdr(self):
                self._musa_orig_gdr = self.gated_delta_rule
                self.gated_delta_rule = _make_gdr_wrapper(self._musa_orig_gdr, self)
                self._musa_gdr_wrapped = True
            return orig_fwd(self, *args, **kwargs)

        cls._prepare_qkv_for_gated_delta_rule = _prepare_qkv_in_kernel
        cls._compute_g_and_beta = _compute_g_and_beta_passthrough
        cls.forward = _forward_in_kernel

    if fused_gated_norm and _triton is not None:
        orig_gn = cls._apply_gated_norm

        def _apply_gated_norm_fused(self, x, gate):
            p = _norm_params(self.out_norm)
            d = x.shape[-1]
            if (
                p is None
                or self.activation not in ("silu", "swish")
                or not x.is_contiguous()
                or d == 0
                or (d & (d - 1)) != 0
            ):
                return orig_gn(self, x, gate)
            w, eps, zc = p
            return GatedRMSNorm.apply(x.reshape(-1, d), gate.reshape(-1, d), w, eps, zc)

        cls._apply_gated_norm = _apply_gated_norm_fused

    _GDN_FUSED_PATCHED = True
    if is_rank_0():
        logger.info(
            f"[Megatron-LM-FL][MUSA] GDN fusions: in_kernel={in_kernel_active}, "
            f"fused_gated_norm={fused_gated_norm}."
        )
