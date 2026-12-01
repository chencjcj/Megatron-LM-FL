# Copyright (c) BAAI Corporation.
"""fla triton flash attention with launch configs tuned for MTT S5000.

fla's ``parallel_attn`` handles head_dim 256 (MUSA's native flash kernel stops at
192), but on MUSA it falls into fla's "small GPU" branch (2 warps, BV=64 -> the
QK^T product is recomputed once per 64-wide V block). Configs swept at
T=8192, HQ=16, H=2, D=256 (tests/attn_sweep_results.txt):
  fwd  BT128 BS64 BV256 w16 s1
  dq   BT128 BS32       w16 s1
  dkv  BT128 BS32       w16 s2

Causal GQA without gate, sink, window or varlen and T % 128 == 0 uses the stripped
kernels in attn_kernels.py instead.
"""

import torch
import triton

_PATCHED = False


def _fwd(
    q, k, v, g_cumsum, sink_bias, scale, window_size=None, cu_seqlens=None, chunk_indices=None
):
    import fla.ops.attn.parallel as P

    B, T, H, K, V = *k.shape, v.shape[-1]
    HQ = q.shape[2]
    from megatron.plugin.mthreads.runtime_patches import attn_kernels as AK

    if AK.supported(q, k, v, g_cumsum, sink_bias, window_size, cu_seqlens):
        o = torch.empty(B, T, HQ, V, dtype=v.dtype, device=q.device)
        lse = torch.empty(B, T, HQ, dtype=torch.float, device=q.device)
        c = AK.FWD_CFG
        AK.attn_fwd_kernel[(T // c["BT"], B * HQ)](
            q,
            k,
            v,
            o,
            lse,
            scale,
            T,
            H=H,
            HQ=HQ,
            G=HQ // H,
            K=K,
            V=V,
            BT=c["BT"],
            BS=c["BS"],
            MULTI_B=B > 1,
            num_warps=c["num_warps"],
            num_stages=c["num_stages"],
        )
        return o, lse
    BT, BS, BK, BV = 128, 64, max(16, triton.next_power_of_2(K)), max(16, triton.next_power_of_2(V))
    assert BK <= 256 and BV <= 256
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = P.prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    o = torch.empty(B, T, HQ, V, dtype=v.dtype, device=q.device)
    lse = torch.empty(B, T, HQ, dtype=torch.float, device=q.device)
    P.parallel_attn_fwd_kernel[(NT, B * HQ)](
        q=q,
        k=k,
        v=v,
        o=o,
        g_cumsum=g_cumsum,
        sink_bias=sink_bias,
        lse=lse,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        W=window_size,
        H=H,
        HQ=HQ,
        G=HQ // H,
        K=K,
        V=V,
        BT=BT,
        BS=BS,
        BK=BK,
        BV=BV,
        num_warps=16,
        num_stages=1,
    )
    return o, lse


def _bwd(
    q,
    k,
    v,
    o,
    g_cumsum,
    lse,
    do,
    sink_bias=None,
    scale=None,
    window_size=None,
    chunk_size=128,
    cu_seqlens=None,
    chunk_indices=None,
):
    import fla.ops.attn.parallel as P
    from einops import reduce

    B, T, H, K, V = *k.shape, v.shape[-1]
    HQ = q.shape[2]
    G = HQ // H
    BT, BS = 128, 32
    BK, BV = max(triton.next_power_of_2(K), 16), max(triton.next_power_of_2(V), 16)
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = P.prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    delta = P.parallel_attn_bwd_preprocess(o, do)
    fdt = k.dtype if H == HQ else torch.float
    dq = torch.empty(B, T, HQ, K, dtype=fdt, device=q.device)
    dk = torch.empty(B, T, HQ, K, dtype=fdt, device=q.device)
    dv = torch.empty(B, T, HQ, V, dtype=v.dtype if H == HQ else torch.float, device=q.device)
    from megatron.plugin.mthreads.runtime_patches import attn_kernels as AK

    if AK.supported(q, k, v, g_cumsum, sink_bias, window_size, cu_seqlens):
        args = (q, k, v, lse, delta, do)
        kw = dict(H=H, HQ=HQ, G=G, K=K, V=V)
        c = AK.DQ_CFG
        AK.attn_bwd_dq_kernel[(T // c["BT"], B * HQ)](
            *args,
            dq,
            scale,
            T,
            **kw,
            BT=c["BT"],
            BS=c["BS"],
            MULTI_B=B > 1,
            num_warps=c["num_warps"],
            num_stages=c["num_stages"],
        )
        c = AK.DKV_CFG
        AK.attn_bwd_dkv_kernel[(T // c["BT"], B * HQ)](
            *args,
            dk,
            dv,
            scale,
            T,
            **kw,
            BT=c["BT"],
            BS=c["BS"],
            MULTI_B=B > 1,
            num_warps=c["num_warps"],
            num_stages=c["num_stages"],
        )
        # view + sum is ~13x faster than einops.reduce here on MUSA (0.4 vs 5.5 ms)
        dk = dk.view(B, T, H, G, K).sum(3)
        dv = dv.view(B, T, H, G, V).sum(3)
        return dq, dk, dv, None, None
    dg_cumsum = dg_cumsum_k = None
    if g_cumsum is not None:
        dg_cumsum = torch.empty(B, T, HQ, dtype=torch.float, device=q.device)
        dg_cumsum_k = torch.empty(B, T, HQ, dtype=torch.float, device=q.device)
    common = dict(
        q=q,
        k=k,
        v=v,
        g_cumsum=g_cumsum,
        lse=lse,
        delta=delta,
        do=do,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        W=window_size,
        B=B,
        H=H,
        HQ=HQ,
        G=G,
        K=K,
        V=V,
        BT=BT,
        BS=BS,
        BK=BK,
        BV=BV,
        num_warps=16,
    )
    P.parallel_attn_bwd_kernel_dq[(NT, B * HQ)](dq=dq, dg_cumsum=dg_cumsum, num_stages=1, **common)
    P.parallel_attn_bwd_kernel_dkv[(NT, B * HQ)](
        dk=dk, dv=dv, dg_cumsum=dg_cumsum_k, num_stages=2, **common
    )
    dk = reduce(dk, 'b t (h g) k -> b t h k', g=G, reduction='sum')
    dv = reduce(dv, 'b t (h g) v -> b t h v', g=G, reduction='sum')
    if g_cumsum is not None:
        dg_cumsum.add_(dg_cumsum_k)
    dsink_bias = None
    if sink_bias is not None:
        p_sink_bias = torch.exp2(sink_bias[None, None, :] - lse)
        dsink_bias = -(p_sink_bias * delta).sum((0, 1))
    return dq, dk, dv, dg_cumsum, dsink_bias


# Opt-in (MG_FL_MUSA_ATTN_RECOMPUTE_CACHE=1): under full activation recompute,
# keep (o, lse) from the no-grad first forward and reuse them in the recompute
# instead of running the attention forward kernel again. Layers are recomputed
# in reverse order of their first forward, so the cache is a stack. Costs
# B*T*HQ*(V*2+4) bytes per cached layer; outputs are bit-identical.
_CACHE = []


class _CachedAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, o, lse, scale):
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.scale = scale
        return o.view_as(o)

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv, _, _ = _bwd(q, k, v, o, None, lse, do.contiguous(), scale=ctx.scale)
        return dq.to(q), dk.to(k), dv.to(v), None, None, None


def cached_parallel_attn(q, k, v, scale):
    """parallel_attn(q, k, v, scale) with the recompute forward served from cache."""
    from fla.ops.attn.parallel import parallel_attn

    from megatron.core.tensor_parallel.random import is_checkpointing

    if not is_checkpointing():
        return parallel_attn(q, k, v, scale=scale)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    if not torch.is_grad_enabled():
        o, lse = _fwd(q, k, v, None, None, scale)
        _CACHE.append((q.shape, o, lse))
        return o
    if _CACHE and _CACHE[-1][0] == q.shape:
        _, o, lse = _CACHE.pop()
        return _CachedAttn.apply(q, k, v, o, lse, scale)
    _CACHE.clear()
    return parallel_attn(q, k, v, scale=scale)


def apply_musa_fla_attn_configs():
    global _PATCHED
    if _PATCHED:
        return
    import fla.ops.attn.parallel as P

    P.parallel_attn_fwd = _fwd
    P.parallel_attn_bwd = _bwd
    _PATCHED = True
