# Copyright (c) 2026, BAAI. All rights reserved.
"""MUSA attention routing for head_dim > 192 and multi-segment varlen.

MUSA's native flash_attn caps ``head_dim`` at 192 and its ``flash_attn_varlen_func``
fails for >1 packed segment. This module wraps TE's ``flash_attn_func`` and
``flash_attn_varlen_func`` to route those calls according to
``FLAGSCALE_MUSA_ATTN_BACKEND``:
- ``sdpa`` (default): native ``F.scaled_dot_product_attention`` with
  ``is_causal=True`` (per-segment for varlen).
- ``fla``: ``fla.ops.attn.parallel.parallel_attn`` with MTT S5000 launch configs
  (O(s) memory, native GQA).
- ``fla_s5000``: same as ``fla``, using the stripped-down S5000 Triton kernels
  in ``attn_kernels.py`` when no gate/sink/window is active.

Optional recompute cache (``FLAGSCALE_MUSA_ATTN_RECOMPUTE_CACHE=1``): under full
activation recompute, reuse ``(o, lse)`` from the no-grad forward pass by
attaching a per-checkpoint-invocation FIFO queue to each checkpoint context.
"""

import logging
import os
import threading
from collections import deque

import torch
import torch.nn.functional as F

from megatron.plugin.mthreads._env import env_flag, is_rank_0

logger = logging.getLogger(__name__)

_MAX_MUSA_FLASH_HEAD_DIM = 192
_FLA_CONFIGS_PATCHED = False
_CACHED_ATTN_FN = None
_ACTIVE_CKPT_QUEUE = threading.local()

_VALID_BACKENDS = ("sdpa", "fla", "fla_s5000")


def _get_active_ckpt_queue():
    """Return the FIFO queue attached to the currently executing checkpoint region, or None."""
    stack = getattr(_ACTIVE_CKPT_QUEUE, "stack", None)
    return stack[-1] if stack else None


def _install_checkpoint_cache_hooks():
    """Attach a per-checkpoint-invocation FIFO queue to Megatron & TE checkpoint ctx."""

    def _wrap_checkpoint_cls(ckpt_cls):
        if getattr(ckpt_cls, "_musa_attn_cache_installed", False):
            return
        orig_fwd = ckpt_cls.forward
        orig_bwd = ckpt_cls.backward

        @staticmethod
        def _wrapped_fwd(ctx, *args, **kwargs):
            queue = deque()
            ctx._musa_attn_recompute_queue = queue
            stack = getattr(_ACTIVE_CKPT_QUEUE, "stack", None)
            if stack is None:
                stack = []
                _ACTIVE_CKPT_QUEUE.stack = stack
            stack.append(queue)
            try:
                return orig_fwd(ctx, *args, **kwargs)
            finally:
                stack.pop()

        @staticmethod
        def _wrapped_bwd(ctx, *args, **kwargs):
            queue = getattr(ctx, "_musa_attn_recompute_queue", None)
            if queue is None:
                return orig_bwd(ctx, *args, **kwargs)
            stack = getattr(_ACTIVE_CKPT_QUEUE, "stack", None)
            if stack is None:
                stack = []
                _ACTIVE_CKPT_QUEUE.stack = stack
            stack.append(queue)
            try:
                return orig_bwd(ctx, *args, **kwargs)
            finally:
                stack.pop()
                queue.clear()

        ckpt_cls.forward = _wrapped_fwd
        ckpt_cls.backward = _wrapped_bwd
        ckpt_cls._musa_attn_cache_installed = True

    try:
        from megatron.core.tensor_parallel.random import CheckpointFunction

        _wrap_checkpoint_cls(CheckpointFunction)
    except ImportError:
        pass

    try:
        from transformer_engine.pytorch.distributed import _CheckpointFunction

        _wrap_checkpoint_cls(_CheckpointFunction)
    except ImportError:
        pass


def _sdpa_bshd(q, k, v, dropout_p, softmax_scale, causal):
    # q: [b, sq, hq, d], k/v: [b, sk, hk, d] -> [b, sq, hq, d]
    hq, hk = q.shape[2], k.shape[2]
    if hq != hk:
        k = k.repeat_interleave(hq // hk, dim=2)
        v = v.repeat_interleave(hq // hk, dim=2)
    assert (
        not causal or q.shape[1] == k.shape[1]
    ), "MUSA SDPA fallback only supports causal attention with seqlen_q == seqlen_kv"
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        dropout_p=dropout_p,
        is_causal=causal,
        scale=softmax_scale,
    )
    # TE calls .view() on the result, so it must be contiguous.
    return out.transpose(1, 2).contiguous()


def _make_fla_fwd_bwd(use_s5000_kernels: bool):
    def _fwd(
        q, k, v, g_cumsum, sink_bias, scale, window_size=None, cu_seqlens=None, chunk_indices=None
    ):
        import fla.ops.attn.parallel as P
        import triton

        B, T, H, K, V = *k.shape, v.shape[-1]
        HQ = q.shape[2]
        if use_s5000_kernels:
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
            if AK.supported_varlen(q, k, v, g_cumsum, sink_bias, window_size, cu_seqlens):
                c = AK.FWD_CFG
                q_order, _ = AK.heavy_first_chunk_indices(cu_seqlens, c["BT"])
                o = torch.empty(B, T, HQ, V, dtype=v.dtype, device=q.device)
                lse = torch.empty(B, T, HQ, dtype=torch.float, device=q.device)
                AK.attn_fwd_varlen_kernel[(q_order.shape[0], HQ)](
                    q,
                    k,
                    v,
                    o,
                    lse,
                    scale,
                    cu_seqlens,
                    q_order,
                    H=H,
                    HQ=HQ,
                    G=HQ // H,
                    K=K,
                    V=V,
                    BT=c["BT"],
                    BS=c["BS"],
                    num_warps=c["num_warps"],
                    num_stages=c["num_stages"],
                )
                return o, lse

        BT, BS = 128, 64
        BK = max(16, triton.next_power_of_2(K))
        BV = max(16, triton.next_power_of_2(V))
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
        import triton
        from einops import reduce

        B, T, H, K, V = *k.shape, v.shape[-1]
        HQ = q.shape[2]
        G = HQ // H
        BT, BS = 128, 32
        BK = max(triton.next_power_of_2(K), 16)
        BV = max(triton.next_power_of_2(V), 16)
        if chunk_indices is None and cu_seqlens is not None:
            chunk_indices = P.prepare_chunk_indices(cu_seqlens, BT)
        NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
        delta = P.parallel_attn_bwd_preprocess(o, do)
        fdt = k.dtype if H == HQ else torch.float
        dq = torch.empty(B, T, HQ, K, dtype=fdt, device=q.device)
        dk = torch.empty(B, T, HQ, K, dtype=fdt, device=q.device)
        dv = torch.empty(B, T, HQ, V, dtype=v.dtype if H == HQ else torch.float, device=q.device)
        if use_s5000_kernels:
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
                dk = dk.view(B, T, H, G, K).sum(3)
                dv = dv.view(B, T, H, G, V).sum(3)
                return dq, dk, dv, None, None
            if AK.supported_varlen(q, k, v, g_cumsum, sink_bias, window_size, cu_seqlens):
                args = (q, k, v, lse, delta, do)
                kw = dict(H=H, HQ=HQ, G=G, K=K, V=V)
                c = AK.DQ_CFG
                q_order, kv_order = AK.heavy_first_chunk_indices(cu_seqlens, c["BT"])
                AK.attn_bwd_dq_varlen_kernel[(q_order.shape[0], HQ)](
                    *args,
                    dq,
                    scale,
                    cu_seqlens,
                    q_order,
                    **kw,
                    BT=c["BT"],
                    BS=c["BS"],
                    num_warps=c["num_warps"],
                    num_stages=c["num_stages"],
                )
                c = AK.DKV_CFG
                AK.attn_bwd_dkv_varlen_kernel[(kv_order.shape[0], HQ)](
                    *args,
                    dk,
                    dv,
                    scale,
                    cu_seqlens,
                    kv_order,
                    **kw,
                    BT=c["BT"],
                    BS=c["BS"],
                    num_warps=c["num_warps"],
                    num_stages=c["num_stages"],
                )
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
        P.parallel_attn_bwd_kernel_dq[(NT, B * HQ)](
            dq=dq, dg_cumsum=dg_cumsum, num_stages=1, **common
        )
        P.parallel_attn_bwd_kernel_dkv[(NT, B * HQ)](
            dk=dk, dv=dv, dg_cumsum=dg_cumsum_k, num_stages=2, **common
        )
        dk = reduce(dk, "b t (h g) k -> b t h k", g=G, reduction="sum")
        dv = reduce(dv, "b t (h g) v -> b t h v", g=G, reduction="sum")
        if g_cumsum is not None:
            dg_cumsum.add_(dg_cumsum_k)
        dsink_bias = None
        if sink_bias is not None:
            p_sink_bias = torch.exp2(sink_bias[None, None, :] - lse)
            dsink_bias = -(p_sink_bias * delta).sum((0, 1))
        return dq, dk, dv, dg_cumsum, dsink_bias

    return _fwd, _bwd


def _make_cached_attn(fwd_fn, bwd_fn):
    class _CachedAttn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, o, lse, scale, cu_seqlens):
            ctx.save_for_backward(q, k, v, o, lse)
            ctx.scale = scale
            ctx.cu_seqlens = cu_seqlens
            return o.view_as(o)

        @staticmethod
        def backward(ctx, do):
            q, k, v, o, lse = ctx.saved_tensors
            dq, dk, dv, _, _ = bwd_fn(
                q, k, v, o, None, lse, do.contiguous(), scale=ctx.scale, cu_seqlens=ctx.cu_seqlens
            )
            return dq.to(q), dk.to(k), dv.to(v), None, None, None, None

    def _cache_key(q, k, v, scale, cu_seqlens):
        return (
            q.shape,
            k.shape,
            v.shape,
            q.device,
            q.dtype,
            scale,
            None if cu_seqlens is None else tuple(cu_seqlens.tolist()),
        )

    def cached_parallel_attn(q, k, v, scale, cu_seqlens=None):
        from fla.ops.attn.parallel import parallel_attn

        queue = _get_active_ckpt_queue()
        if queue is None:
            return parallel_attn(q, k, v, scale=scale, cu_seqlens=cu_seqlens)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        key = _cache_key(q, k, v, scale, cu_seqlens)
        if not torch.is_grad_enabled():
            o, lse = fwd_fn(q, k, v, None, None, scale, cu_seqlens=cu_seqlens)
            queue.append((key, o.detach(), lse.detach()))
            return o
        if queue and queue[0][0] == key:
            _, o, lse = queue.popleft()
            return _CachedAttn.apply(q, k, v, o.detach(), lse.detach(), scale, cu_seqlens)
        # A changed replay sequence invalidates the rest of this invocation.
        queue.clear()
        return parallel_attn(q, k, v, scale=scale, cu_seqlens=cu_seqlens)

    return cached_parallel_attn


def _check_unsupported(window_size, alibi_slopes, return_attn_probs, kwargs):
    # TE normalizes causal masks to (-1, 0); both mean "no sliding window".
    assert window_size in (
        None,
        (-1, -1),
        (-1, 0),
    ), "sliding window unsupported in MUSA attention fallback"
    assert alibi_slopes is None, "alibi unsupported in MUSA attention fallback"
    assert not return_attn_probs, "return_attn_probs unsupported in MUSA attention fallback"
    assert kwargs.get("block_table") is None, "block_table unsupported in MUSA attention fallback"
    assert not kwargs.get("softcap"), "softcap unsupported in MUSA attention fallback"


def apply_musa_attention_patch() -> bool:
    """Return whether at least one TE attention entry point is patched."""
    try:
        import transformer_engine.pytorch.attention as te_attn
    except ImportError:
        return False

    backend = os.environ.get("FLAGSCALE_MUSA_ATTN_BACKEND", "sdpa").strip().lower()
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"FLAGSCALE_MUSA_ATTN_BACKEND={backend!r}; expected one of {_VALID_BACKENDS}"
        )
    use_fla = backend in ("fla", "fla_s5000")
    use_s5000_kernels = backend == "fla_s5000"
    recompute_cache = env_flag("FLAGSCALE_MUSA_ATTN_RECOMPUTE_CACHE", False) or env_flag(
        "MG_FL_MUSA_ATTN_RECOMPUTE_CACHE", False
    )

    def _ensure_fla_patched():
        # Entry points installed on different calls must share the lazy cache.
        global _FLA_CONFIGS_PATCHED, _CACHED_ATTN_FN
        if not _FLA_CONFIGS_PATCHED:
            import fla.ops.attn.parallel as P

            fwd_fn, bwd_fn = _make_fla_fwd_bwd(use_s5000_kernels)
            P.parallel_attn_fwd = fwd_fn
            P.parallel_attn_bwd = bwd_fn
            if recompute_cache:
                _install_checkpoint_cache_hooks()
                _CACHED_ATTN_FN = _make_cached_attn(fwd_fn, bwd_fn)
            _FLA_CONFIGS_PATCHED = True

    def _fla_attn_bshd(q, k, v, softmax_scale):
        from fla.ops.attn.parallel import parallel_attn

        _ensure_fla_patched()
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5
        if _CACHED_ATTN_FN is not None:
            return _CACHED_ATTN_FN(q, k, v, softmax_scale)
        return parallel_attn(q, k, v, scale=softmax_scale)

    def _fla_attn_varlen(q, k, v, cu_seqlens, softmax_scale):
        from fla.ops.attn.parallel import parallel_attn

        _ensure_fla_patched()
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5
        total = int(cu_seqlens[-1])
        out = torch.zeros_like(q)
        args = (q[:total].unsqueeze(0), k[:total].unsqueeze(0), v[:total].unsqueeze(0))
        cu = cu_seqlens.to(torch.long)
        if _CACHED_ATTN_FN is not None:
            o = _CACHED_ATTN_FN(*args, softmax_scale, cu_seqlens=cu)
        else:
            o = parallel_attn(*args, scale=softmax_scale, cu_seqlens=cu)
        out[:total] = o.squeeze(0)
        return out

    def _wrap_flash_attn_func(orig):
        def flash_attn_func(
            q,
            k,
            v,
            dropout_p=0.0,
            softmax_scale=None,
            causal=False,
            window_size=(-1, -1),
            alibi_slopes=None,
            deterministic=False,
            return_attn_probs=False,
            **kwargs,
        ):
            if q.shape[-1] <= _MAX_MUSA_FLASH_HEAD_DIM:
                return orig(
                    q,
                    k,
                    v,
                    dropout_p=dropout_p,
                    softmax_scale=softmax_scale,
                    causal=causal,
                    window_size=window_size,
                    alibi_slopes=alibi_slopes,
                    deterministic=deterministic,
                    return_attn_probs=return_attn_probs,
                    **kwargs,
                )
            _check_unsupported(window_size, alibi_slopes, return_attn_probs, kwargs)
            if use_fla and causal and dropout_p == 0.0 and q.shape[1] == k.shape[1]:
                return _fla_attn_bshd(q, k, v, softmax_scale)
            return _sdpa_bshd(q, k, v, dropout_p, softmax_scale, causal)

        return flash_attn_func

    def _wrap_flash_attn_varlen_func(orig):
        def flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p=0.0,
            softmax_scale=None,
            causal=False,
            window_size=(-1, -1),
            alibi_slopes=None,
            deterministic=False,
            return_attn_probs=False,
            **kwargs,
        ):
            if q.shape[-1] <= _MAX_MUSA_FLASH_HEAD_DIM and cu_seqlens_q.numel() <= 2:
                return orig(
                    q,
                    k,
                    v,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    max_seqlen_q,
                    max_seqlen_k,
                    dropout_p=dropout_p,
                    softmax_scale=softmax_scale,
                    causal=causal,
                    window_size=window_size,
                    alibi_slopes=alibi_slopes,
                    deterministic=deterministic,
                    return_attn_probs=return_attn_probs,
                    **kwargs,
                )
            _check_unsupported(window_size, alibi_slopes, return_attn_probs, kwargs)
            if (
                use_fla
                and causal
                and dropout_p == 0.0
                and q.shape[0] == k.shape[0]
                and torch.equal(cu_seqlens_q, cu_seqlens_k)
            ):
                return _fla_attn_varlen(q, k, v, cu_seqlens_q, softmax_scale)
            out = torch.zeros_like(q)
            bq, bk = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
            for qs, qe, ks, ke in zip(bq[:-1], bq[1:], bk[:-1], bk[1:]):
                if qe <= qs:
                    continue
                out[qs:qe] = _sdpa_bshd(
                    q[qs:qe].unsqueeze(0),
                    k[ks:ke].unsqueeze(0),
                    v[ks:ke].unsqueeze(0),
                    dropout_p,
                    softmax_scale,
                    causal,
                ).squeeze(0)
            return out

        return flash_attn_varlen_func

    patched = []
    ready = False
    for name, wrap in (
        ("flash_attn_func", _wrap_flash_attn_func),
        ("flash_attn_varlen_func", _wrap_flash_attn_varlen_func),
    ):
        orig = getattr(te_attn, name, None)
        if not callable(orig):
            continue
        ready = True
        if getattr(orig, "_flagscale_musa_attention", None) == name:
            continue
        wrapped = wrap(orig)
        wrapped._flagscale_musa_attention = name
        setattr(te_attn, name, wrapped)
        patched.append(name)
    if use_s5000_kernels and env_flag("FLAGSCALE_MUSA_TEFL_PACKED_FLA", False):
        # TE-FL cannot import the CUDA-only flash_attn_2_cuda extension on MUSA.
        # Reuse the same varlen implementation as the vendor baseline.
        ready = True
        packed = getattr(te_attn, "s5000_packed_fla", None)
        if getattr(packed, "_flagscale_musa_attention", None) != "s5000_packed_fla":
            _fla_attn_varlen._flagscale_musa_attention = "s5000_packed_fla"
            te_attn.s5000_packed_fla = _fla_attn_varlen
            patched.append("s5000_packed_fla")
    if patched and is_rank_0():
        logger.info(
            "[Megatron-LM-FL][MUSA] Patched TE %s (backend=%s, recompute_cache=%s).",
            ", ".join(patched),
            backend,
            recompute_cache,
        )
    return ready
