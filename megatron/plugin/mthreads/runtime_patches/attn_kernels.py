# Copyright (c) BAAI Corporation.
"""Causal GQA flash attention kernels for MTT S5000 .

Stripped-down versions of fla's parallel_attn kernels (no gate, sink, window or
varlen) used by patches/musa_fla_attn.py when none of those features is in play.
Off-diagonal key/query blocks are loaded without masks or int64 base math, the
query-block order is heavy-first, and fwd uses BS=128 / 32 warps. At B=1,
T=32768, HQ=16, H=2, D=256 (tests/attn_{fwd,dq,dkv}_opt.py):
  fwd 130 -> 92 ms (1-ulp bf16 diff vs fla: BS 64 -> 128 changes the online-softmax order)
  dq  145 -> 127 ms, dkv 199 -> 146 ms (bit-identical to fla)
Requires T % 128 == 0.
"""

import triton
import triton.language as tl

RCP_LN2 = 1.4426950216
FWD_CFG = dict(BT=128, BS=128, num_warps=32, num_stages=1)
DQ_CFG = dict(BT=128, BS=32, num_warps=16, num_stages=1)
DKV_CFG = dict(BT=128, BS=32, num_warps=16, num_stages=2)


def supported(q, k, v, g_cumsum, sink_bias, window_size, cu_seqlens):
    K, V = k.shape[-1], v.shape[-1]
    return (
        g_cumsum is None
        and sink_bias is None
        and window_size is None
        and cu_seqlens is None
        and K == triton.next_power_of_2(K)
        and V == triton.next_power_of_2(V)
        and K <= 256
        and V <= 256
        and k.shape[1] % 128 == 0
    )


@triton.jit
def attn_fwd_kernel(
    q,
    k,
    v,
    o,
    lse,
    scale,
    T,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    MULTI_B: tl.constexpr,
):
    NT = tl.cdiv(T, BT)
    i_t = NT - 1 - tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G
    # per-sequence base pointers; in-sequence offsets in int64 (measured faster on MUSA than int32)
    if MULTI_B:  # the pointer bumps cost ~4% at B=1, so they are compiled out there
        bos = i_b.to(tl.int64) * T
        q += bos * HQ * K
        o += bos * HQ * V
        lse += bos * HQ
        k += bos * H * K
        v += bos * H * V
    LN2R: tl.constexpr = 1.4426950216
    qk_scale = scale * LN2R

    o_q = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, K)
    o_v = tl.arange(0, V)
    m_q = o_q < T
    b_q = tl.load(
        q + i_hq * K + o_q[:, None].to(tl.int64) * (HQ * K) + o_d[None, :],
        mask=m_q[:, None],
        other=0.0,
    )
    b_o = tl.zeros([BT, V], dtype=tl.float32)
    b_m = tl.full([BT], float('-inf'), dtype=tl.float32)
    b_acc = tl.zeros([BT], dtype=tl.float32)
    pk = k + i_h * K + o_d[:, None]
    pv = v + i_h * V + o_v[None, :]
    for i_s in range(0, i_t * BT, BS):
        o_k = i_s + tl.arange(0, BS)
        b_k = tl.load(pk + o_k[None, :].to(tl.int64) * (H * K))
        b_v = tl.load(pv + o_k[:, None].to(tl.int64) * (H * V))
        b_s = tl.dot(b_q, b_k) * qk_scale
        b_mp = b_m
        b_m = tl.maximum(b_m, tl.max(b_s, 1))
        b_r = tl.math.exp2(b_mp - b_m)
        b_p = tl.math.exp2(b_s - b_m[:, None])
        b_acc = b_acc * b_r + tl.sum(b_p, 1)
        b_o = b_o * b_r[:, None] + tl.dot(b_p.to(b_q.dtype), b_v)
    for i_s in range(i_t * BT, tl.minimum((i_t + 1) * BT, T), BS):
        o_k = i_s + tl.arange(0, BS)
        m_k = o_k < T
        b_k = tl.load(pk + o_k[None, :].to(tl.int64) * (H * K), mask=m_k[None, :], other=0.0)
        b_v = tl.load(pv + o_k[:, None].to(tl.int64) * (H * V), mask=m_k[:, None], other=0.0)
        b_s = tl.dot(b_q, b_k) * qk_scale
        b_s = tl.where((o_q[:, None] >= o_k[None, :]) & m_k[None, :], b_s, float('-inf'))
        b_mp = b_m
        b_m = tl.maximum(b_m, tl.max(b_s, 1))
        b_mw = tl.where(b_m == float('-inf'), 0.0, b_m)
        b_r = tl.math.exp2(b_mp - b_mw)
        b_p = tl.math.exp2(b_s - b_mw[:, None])
        b_acc = b_acc * b_r + tl.sum(b_p, 1)
        b_o = b_o * b_r[:, None] + tl.dot(b_p.to(b_q.dtype), b_v)
    b_o = b_o / b_acc[:, None]
    b_m += tl.math.log2(b_acc)
    tl.store(
        o + i_hq * V + o_q[:, None].to(tl.int64) * (HQ * V) + o_v[None, :],
        b_o.to(o.dtype.element_ty),
        mask=m_q[:, None],
    )
    tl.store(lse + i_hq + o_q.to(tl.int64) * HQ, b_m, mask=m_q)


@triton.jit
def attn_bwd_dq_kernel(
    q,
    k,
    v,
    lse,
    delta,
    do,
    dq,
    scale,
    T,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    MULTI_B: tl.constexpr,
):
    NT = tl.cdiv(T, BT)
    i_t = NT - 1 - tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G
    if MULTI_B:
        bos = i_b.to(tl.int64) * T
        q += bos * HQ * K
        do += bos * HQ * V
        lse += bos * HQ
        delta += bos * HQ
        k += bos * H * K
        v += bos * H * V
        dq += bos * HQ * K
    LN2R: tl.constexpr = 1.4426950216
    o_q = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, K)
    o_v = tl.arange(0, V)
    b_q = tl.load(q + i_hq * K + o_q[:, None].to(tl.int64) * (HQ * K) + o_d[None, :])
    b_do = tl.load(do + i_hq * V + o_q[:, None].to(tl.int64) * (HQ * V) + o_v[None, :])
    b_lse = tl.load(lse + i_hq + o_q.to(tl.int64) * HQ)
    b_delta = tl.load(delta + i_hq + o_q.to(tl.int64) * HQ)
    b_dq = tl.zeros([BT, K], dtype=tl.float32)
    pk = k + i_h * K + o_d[:, None]
    pv = v + i_h * V + o_v[:, None]
    for i_s in range(0, i_t * BT, BS):
        o_k = i_s + tl.arange(0, BS)
        b_k = tl.load(pk + o_k[None, :].to(tl.int64) * (H * K))
        b_v = tl.load(pv + o_k[None, :].to(tl.int64) * (H * V))
        b_s = tl.dot(b_q, b_k) * scale * LN2R
        b_p = tl.math.exp2(b_s - b_lse[:, None])
        b_dp = tl.dot(b_do, b_v)
        b_ds = b_p * (b_dp.to(tl.float32) - b_delta[:, None])
        b_dq = tl.dot(b_ds.to(b_k.dtype), tl.trans(b_k), b_dq)
    for i_s in range(i_t * BT, (i_t + 1) * BT, BS):
        o_k = i_s + tl.arange(0, BS)
        b_k = tl.load(pk + o_k[None, :].to(tl.int64) * (H * K))
        b_v = tl.load(pv + o_k[None, :].to(tl.int64) * (H * V))
        b_s = tl.dot(b_q, b_k) * scale * LN2R
        b_p = tl.where(o_q[:, None] >= o_k[None, :], tl.math.exp2(b_s - b_lse[:, None]), 0)
        b_dp = tl.dot(b_do, b_v)
        b_ds = b_p * (b_dp.to(tl.float32) - b_delta[:, None])
        b_dq = tl.dot(b_ds.to(b_k.dtype), tl.trans(b_k), b_dq)
    b_dq *= scale
    tl.store(
        dq + i_hq * K + o_q[:, None].to(tl.int64) * (HQ * K) + o_d[None, :],
        b_dq.to(dq.dtype.element_ty),
    )


@triton.jit
def attn_bwd_dkv_kernel(
    q,
    k,
    v,
    lse,
    delta,
    do,
    dk,
    dv,
    scale,
    T,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    MULTI_B: tl.constexpr,
):
    i_t = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b, i_hq = i_bh // HQ, i_bh % HQ
    i_h = i_hq // G
    if MULTI_B:
        bos = i_b.to(tl.int64) * T
        q += bos * HQ * K
        do += bos * HQ * V
        lse += bos * HQ
        delta += bos * HQ
        k += bos * H * K
        v += bos * H * V
        dk += bos * HQ * K
        dv += bos * HQ * V
    LN2R: tl.constexpr = 1.4426950216
    o_k = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, K)
    o_v = tl.arange(0, V)
    b_k = tl.load(k + i_h * K + o_k[:, None].to(tl.int64) * (H * K) + o_d[None, :])
    b_v = tl.load(v + i_h * V + o_k[:, None].to(tl.int64) * (H * V) + o_v[None, :])
    b_dk = tl.zeros([BT, K], dtype=tl.float32)
    b_dv = tl.zeros([BT, V], dtype=tl.float32)
    pq = q + i_hq * K + o_d[None, :]
    pdo = do + i_hq * V + o_v[None, :]
    pl = lse + i_hq
    pd = delta + i_hq
    for i_s in range(i_t * BT, (i_t + 1) * BT, BS):
        o_q = i_s + tl.arange(0, BS)
        b_q = tl.load(pq + o_q[:, None].to(tl.int64) * (HQ * K))
        b_do = tl.load(pdo + o_q[:, None].to(tl.int64) * (HQ * V))
        b_lse = tl.load(pl + o_q.to(tl.int64) * HQ)
        b_delta = tl.load(pd + o_q.to(tl.int64) * HQ)
        b_s = tl.dot(b_k, tl.trans(b_q)) * scale * LN2R
        b_p = tl.where(o_k[:, None] <= o_q[None, :], tl.math.exp2(b_s - b_lse[None, :]), 0)
        b_dv = tl.dot(b_p.to(b_do.dtype), b_do, b_dv)
        b_dp = tl.dot(b_v, tl.trans(b_do))
        b_ds = b_p * (b_dp - b_delta[None, :])
        b_dk = tl.dot(b_ds.to(b_q.dtype), b_q, b_dk)
    for i_s in range((i_t + 1) * BT, T, BS):
        o_q = i_s + tl.arange(0, BS)
        b_q = tl.load(pq + o_q[:, None].to(tl.int64) * (HQ * K))
        b_do = tl.load(pdo + o_q[:, None].to(tl.int64) * (HQ * V))
        b_lse = tl.load(pl + o_q.to(tl.int64) * HQ)
        b_delta = tl.load(pd + o_q.to(tl.int64) * HQ)
        b_s = tl.dot(b_k, tl.trans(b_q)) * scale * LN2R
        b_p = tl.math.exp2(b_s - b_lse[None, :])
        b_dv = tl.dot(b_p.to(b_do.dtype), b_do, b_dv)
        b_dp = tl.dot(b_v, tl.trans(b_do))
        b_ds = b_p * (b_dp - b_delta[None, :])
        b_dk = tl.dot(b_ds.to(b_q.dtype), b_q, b_dk)
    tl.store(
        dk + i_hq * K + o_k[:, None].to(tl.int64) * (HQ * K) + o_d[None, :],
        (b_dk * scale).to(dk.dtype.element_ty),
    )
    tl.store(
        dv + i_hq * V + o_k[:, None].to(tl.int64) * (HQ * V) + o_v[None, :],
        b_dv.to(dv.dtype.element_ty),
    )
