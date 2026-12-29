# Copyright (c) 2026, FlagOS Contributors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Causal GQA FlashAttention Triton kernels tuned for MTT S5000.

Used by ``megatron.plugin.mthreads.runtime_patches.attention`` when
``FLAGSCALE_MUSA_ATTN_BACKEND=fla_s5000`` and no gate/sink/window is active.
Off-diagonal key/query blocks are loaded without masks, query blocks are
scheduled heavy-first, and fixed-length / packed-varlen variants are provided.
Fixed-length kernels require ``T % 128 == 0``.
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
    if MULTI_B:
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
    b_m = tl.full([BT], float("-inf"), dtype=tl.float32)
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
        b_s = tl.where((o_q[:, None] >= o_k[None, :]) & m_k[None, :], b_s, float("-inf"))
        b_mp = b_m
        b_m = tl.maximum(b_m, tl.max(b_s, 1))
        b_mw = tl.where(b_m == float("-inf"), 0.0, b_m)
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


# ---------------------------------------------------------------------------
# Varlen (packed, B=1) variants
# ---------------------------------------------------------------------------


def supported_varlen(q, k, v, g_cumsum, sink_bias, window_size, cu_seqlens):
    K, V = k.shape[-1], v.shape[-1]
    return (
        g_cumsum is None
        and sink_bias is None
        and window_size is None
        and cu_seqlens is not None
        and q.shape[0] == 1
        and K == triton.next_power_of_2(K)
        and V == triton.next_power_of_2(V)
        and K <= 256
        and V <= 256
    )


_CI_CACHE = {}


def heavy_first_chunk_indices(cu_seqlens, BT):
    """(fwd/dq order, dkv order) of fla chunk indices [(segment, block)], heaviest first."""
    import torch
    from fla.ops.utils import prepare_chunk_indices

    key = (cu_seqlens.data_ptr(), cu_seqlens.numel(), BT)
    hit = _CI_CACHE.get(key)
    if hit is not None and torch.equal(hit[0], cu_seqlens):
        return hit[1], hit[2]
    ci = prepare_chunk_indices(cu_seqlens, BT)
    seqlen = (cu_seqlens[1:] - cu_seqlens[:-1])[ci[:, 0].long()]
    q_order = ci[torch.argsort(ci[:, 1], descending=True, stable=True)].contiguous()
    kv_order = ci[torch.argsort(seqlen - ci[:, 1] * BT, descending=True, stable=True)].contiguous()
    if len(_CI_CACHE) > 64:
        _CI_CACHE.clear()
    _CI_CACHE[key] = (cu_seqlens.clone(), q_order, kv_order)
    return q_order, kv_order


@triton.jit
def attn_fwd_varlen_kernel(
    q,
    k,
    v,
    o,
    lse,
    scale,
    cu_seqlens,
    chunk_indices,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
):
    pid = tl.program_id(0)
    i_hq = tl.program_id(1)
    i_h = i_hq // G
    i_n = tl.load(chunk_indices + pid * 2).to(tl.int32)
    i_t = tl.load(chunk_indices + pid * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    T = (tl.load(cu_seqlens + i_n + 1) - bos).to(tl.int32)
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
    b_m = tl.full([BT], float("-inf"), dtype=tl.float32)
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
        b_s = tl.where((o_q[:, None] >= o_k[None, :]) & m_k[None, :], b_s, float("-inf"))
        b_mp = b_m
        b_m = tl.maximum(b_m, tl.max(b_s, 1))
        b_mw = tl.where(b_m == float("-inf"), 0.0, b_m)
        b_r = tl.math.exp2(b_mp - b_mw)
        b_p = tl.math.exp2(b_s - b_mw[:, None])
        b_acc = b_acc * b_r + tl.sum(b_p, 1)
        b_o = b_o * b_r[:, None] + tl.dot(b_p.to(b_q.dtype), b_v)
    b_acc = tl.where(m_q, b_acc, 1.0)
    b_o = b_o / b_acc[:, None]
    b_m += tl.math.log2(b_acc)
    tl.store(
        o + i_hq * V + o_q[:, None].to(tl.int64) * (HQ * V) + o_v[None, :],
        b_o.to(o.dtype.element_ty),
        mask=m_q[:, None],
    )
    tl.store(lse + i_hq + o_q.to(tl.int64) * HQ, b_m, mask=m_q)


@triton.jit
def attn_bwd_dq_varlen_kernel(
    q,
    k,
    v,
    lse,
    delta,
    do,
    dq,
    scale,
    cu_seqlens,
    chunk_indices,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
):
    pid = tl.program_id(0)
    i_hq = tl.program_id(1)
    i_h = i_hq // G
    i_n = tl.load(chunk_indices + pid * 2).to(tl.int32)
    i_t = tl.load(chunk_indices + pid * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    T = (tl.load(cu_seqlens + i_n + 1) - bos).to(tl.int32)
    q += bos * HQ * K
    do += bos * HQ * V
    lse += bos * HQ
    delta += bos * HQ
    k += bos * H * K
    v += bos * H * V
    dq += bos * HQ * K
    LN2R: tl.constexpr = 1.4426950216
    o_q = i_t * BT + tl.arange(0, BT)
    m_q = o_q < T
    o_d = tl.arange(0, K)
    o_v = tl.arange(0, V)
    b_q = tl.load(
        q + i_hq * K + o_q[:, None].to(tl.int64) * (HQ * K) + o_d[None, :],
        mask=m_q[:, None],
        other=0.0,
    )
    b_do = tl.load(
        do + i_hq * V + o_q[:, None].to(tl.int64) * (HQ * V) + o_v[None, :],
        mask=m_q[:, None],
        other=0.0,
    )
    b_lse = tl.load(lse + i_hq + o_q.to(tl.int64) * HQ, mask=m_q, other=0.0)
    b_delta = tl.load(delta + i_hq + o_q.to(tl.int64) * HQ, mask=m_q, other=0.0)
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
    for i_s in range(i_t * BT, tl.minimum((i_t + 1) * BT, T), BS):
        o_k = i_s + tl.arange(0, BS)
        m_k = o_k < T
        b_k = tl.load(pk + o_k[None, :].to(tl.int64) * (H * K), mask=m_k[None, :], other=0.0)
        b_v = tl.load(pv + o_k[None, :].to(tl.int64) * (H * V), mask=m_k[None, :], other=0.0)
        b_s = tl.dot(b_q, b_k) * scale * LN2R
        b_p = tl.where(
            (o_q[:, None] >= o_k[None, :]) & m_k[None, :], tl.math.exp2(b_s - b_lse[:, None]), 0
        )
        b_dp = tl.dot(b_do, b_v)
        b_ds = b_p * (b_dp.to(tl.float32) - b_delta[:, None])
        b_dq = tl.dot(b_ds.to(b_k.dtype), tl.trans(b_k), b_dq)
    b_dq *= scale
    tl.store(
        dq + i_hq * K + o_q[:, None].to(tl.int64) * (HQ * K) + o_d[None, :],
        b_dq.to(dq.dtype.element_ty),
        mask=m_q[:, None],
    )


@triton.jit
def attn_bwd_dkv_varlen_kernel(
    q,
    k,
    v,
    lse,
    delta,
    do,
    dk,
    dv,
    scale,
    cu_seqlens,
    chunk_indices,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
):
    pid = tl.program_id(0)
    i_hq = tl.program_id(1)
    i_h = i_hq // G
    i_n = tl.load(chunk_indices + pid * 2).to(tl.int32)
    i_t = tl.load(chunk_indices + pid * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    T = (tl.load(cu_seqlens + i_n + 1) - bos).to(tl.int32)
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
    m_k = o_k < T
    o_d = tl.arange(0, K)
    o_v = tl.arange(0, V)
    b_k = tl.load(
        k + i_h * K + o_k[:, None].to(tl.int64) * (H * K) + o_d[None, :],
        mask=m_k[:, None],
        other=0.0,
    )
    b_v = tl.load(
        v + i_h * V + o_k[:, None].to(tl.int64) * (H * V) + o_v[None, :],
        mask=m_k[:, None],
        other=0.0,
    )
    b_dk = tl.zeros([BT, K], dtype=tl.float32)
    b_dv = tl.zeros([BT, V], dtype=tl.float32)
    pq = q + i_hq * K + o_d[None, :]
    pdo = do + i_hq * V + o_v[None, :]
    pl = lse + i_hq
    pd = delta + i_hq
    T_full = (T // BS) * BS
    for i_s in range(i_t * BT, tl.minimum((i_t + 1) * BT, T), BS):
        o_q = i_s + tl.arange(0, BS)
        m_qq = o_q < T
        b_q = tl.load(pq + o_q[:, None].to(tl.int64) * (HQ * K), mask=m_qq[:, None], other=0.0)
        b_do = tl.load(pdo + o_q[:, None].to(tl.int64) * (HQ * V), mask=m_qq[:, None], other=0.0)
        b_lse = tl.load(pl + o_q.to(tl.int64) * HQ, mask=m_qq, other=0.0)
        b_delta = tl.load(pd + o_q.to(tl.int64) * HQ, mask=m_qq, other=0.0)
        b_s = tl.dot(b_k, tl.trans(b_q)) * scale * LN2R
        b_p = tl.where(
            (o_k[:, None] <= o_q[None, :]) & m_qq[None, :], tl.math.exp2(b_s - b_lse[None, :]), 0
        )
        b_dv = tl.dot(b_p.to(b_do.dtype), b_do, b_dv)
        b_dp = tl.dot(b_v, tl.trans(b_do))
        b_ds = b_p * (b_dp - b_delta[None, :])
        b_dk = tl.dot(b_ds.to(b_q.dtype), b_q, b_dk)
    for i_s in range((i_t + 1) * BT, T_full, BS):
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
    if T_full >= (i_t + 1) * BT and T_full < T:
        o_q = T_full + tl.arange(0, BS)
        m_qq = o_q < T
        b_q = tl.load(pq + o_q[:, None].to(tl.int64) * (HQ * K), mask=m_qq[:, None], other=0.0)
        b_do = tl.load(pdo + o_q[:, None].to(tl.int64) * (HQ * V), mask=m_qq[:, None], other=0.0)
        b_lse = tl.load(pl + o_q.to(tl.int64) * HQ, mask=m_qq, other=0.0)
        b_delta = tl.load(pd + o_q.to(tl.int64) * HQ, mask=m_qq, other=0.0)
        b_s = tl.dot(b_k, tl.trans(b_q)) * scale * LN2R
        b_p = tl.where(m_qq[None, :], tl.math.exp2(b_s - b_lse[None, :]), 0)
        b_dv = tl.dot(b_p.to(b_do.dtype), b_do, b_dv)
        b_dp = tl.dot(b_v, tl.trans(b_do))
        b_ds = b_p * (b_dp - b_delta[None, :])
        b_dk = tl.dot(b_ds.to(b_q.dtype), b_q, b_dk)
    tl.store(
        dk + i_hq * K + o_k[:, None].to(tl.int64) * (HQ * K) + o_d[None, :],
        (b_dk * scale).to(dk.dtype.element_ty),
        mask=m_k[:, None],
    )
    tl.store(
        dv + i_hq * V + o_k[:, None].to(tl.int64) * (HQ * V) + o_v[None, :],
        b_dv.to(dv.dtype.element_ty),
        mask=m_k[:, None],
    )
