# Copyright (c) BAAI Corporation.
"""Row expand / sum of the dedup alltoall dispatcher as a CSR gather + fp32 sum.

``index_add`` (the core ``sum_rows`` and the autograd of ``expand_rows``) is slow on
MUSA, ~2.7 s per step for Qwen3.6-35B-A3B at seq 32k. Grouping the rows by target
index once (stable argsort + bincount, cached on the index tensor) turns both into
one triton gather kernel that accumulates in fp32 and rounds once.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_sum_kernel(x, order, offs, out, H, BH: tl.constexpr):
    r = tl.program_id(0)
    cols = tl.program_id(1) * BH + tl.arange(0, BH)
    m = cols < H
    s = tl.load(offs + r)
    e = tl.load(offs + r + 1)
    acc = tl.zeros([BH], dtype=tl.float32)
    for i in range(s, e):
        j = tl.load(order + i).to(tl.int64)
        acc += tl.load(x + j * H + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(out + r.to(tl.int64) * H + cols, acc.to(out.dtype.element_ty), mask=m)


def _csr(idx, n):
    """(order, offsets): positions of idx grouped by value, cached on idx."""
    c = getattr(idx, "_mg_fl_csr", None)
    if c is None or c[0] != n:
        order = torch.argsort(idx, stable=True)
        offs = torch.zeros(n + 1, dtype=torch.long, device=idx.device)
        torch.cumsum(torch.bincount(idx, minlength=n), 0, out=offs[1:])
        c = (n, order, offs)
        idx._mg_fl_csr = c
    return c[1], c[2]


def _gather_sum(x, n, csr):
    order, offs = csr
    x = x.contiguous()
    H = x.shape[1:].numel()
    out = torch.empty(n, *x.shape[1:], dtype=x.dtype, device=x.device)
    if n:
        BH = 1024
        _gather_sum_kernel[(n, triton.cdiv(H, BH))](x, order, offs, out, H, BH=BH, num_warps=4)
    return out


class _ExpandRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx):
        ctx.n = x.size(0)
        ctx.csr = _csr(idx, ctx.n)
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx, g):
        return _gather_sum(g, ctx.n, ctx.csr), None


class _SumRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, n):
        ctx.save_for_backward(idx)
        return _gather_sum(x, n, _csr(idx, n))

    @staticmethod
    def backward(ctx, g):
        (idx,) = ctx.saved_tensors
        return g.index_select(0, idx), None, None


def expand_rows(x, idx):
    """``x[idx]``; the backward sums repeated rows with the gather kernel."""
    return _ExpandRows.apply(x, idx)


def sum_rows(x, idx, n):
    """``out[r] = sum(x[i] for idx[i] == r)`` with the gather kernel (fp32 accumulation)."""
    return _SumRows.apply(x, idx, n)
