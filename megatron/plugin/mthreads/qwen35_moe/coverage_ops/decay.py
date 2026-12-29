# Copyright (c) 2026, BAAI. All rights reserved.
"""FlagGems scalar GDN scans for packed sequences in the 122B training trial."""
import torch
from flag_gems.ops.add import add
from flag_gems.ops.cumsum import cumsum
from flag_gems.ops.exp import exp
from flag_gems.ops.flip import flip
from flag_gems.ops.index_select import index_select
from flag_gems.ops.mul import mul
from flag_gems.ops.neg import neg
from flag_gems.ops.sigmoid import sigmoid
from flag_gems.ops.softplus import softplus
from flag_gems.ops.sum import sum_dim


def _layout(cu, size, length, device):
    # Pad each sequence independently. Never scan across a document boundary.
    ends = cu.tolist()
    if ends[0] != 0 or ends[-1] != length or ends != sorted(ends):
        raise ValueError("invalid packed sequence offsets")
    src, dst = [], []
    for start, end in zip(ends, ends[1:]):
        dst.extend(range(len(src), len(src) + end - start))
        src.extend(range(start, end))
        src.extend([length] * ((start - end) % size))
    if len(src) == length:
        return None
    return tuple(torch.tensor(v, device=device, dtype=torch.long) for v in (src, dst))


def scan(
    g,
    chunk_size,
    reverse=False,
    scale=None,
    cu_seqlens=None,
    output_dtype=torch.float,
    chunk_indices=None,
    use_graph=False,
    **kwargs,
):
    if g.ndim != 3 or use_graph or kwargs or chunk_size not in (16, 32, 64):
        raise ValueError("expected scalar GDN scan")
    b, t, h = g.shape
    if cu_seqlens is not None and b != 1:
        raise ValueError("packed scan requires batch size 1")
    layout = None
    if cu_seqlens is not None or t % chunk_size:
        cu = cu_seqlens if cu_seqlens is not None else torch.arange(b + 1) * t
        layout = _layout(cu, chunk_size, b * t, g.device)
    x = g.float().reshape(-1, h)
    if layout is not None:
        x = index_select(torch.cat((x, x.new_zeros(1, h))), 0, layout[0])
    x = x.view(-1, chunk_size, h).transpose(1, 2).contiguous()
    y = cumsum(flip(x, [2]) if reverse else x, 2)
    if reverse:
        y = flip(y, [2])
    y = y.transpose(1, 2).contiguous().view(-1, h)
    if layout is not None:
        y = index_select(y, 0, layout[1])
    if scale is not None:
        y = mul(y, scale)
    return y.view_as(g).to(output_dtype or g.dtype)


def _terms(g, A_log, dt_bias):
    x = g.float() if dt_bias is None else add(g.float(), dt_bias.float())
    return x, neg(exp(A_log.float().reshape(-1)))


def forward(
    g,
    A_log,
    chunk_size,
    scale=None,
    dt_bias=None,
    cu_seqlens=None,
    chunk_indices=None,
    output_dtype=torch.float,
):
    x, a = _terms(g, A_log, dt_bias)
    return scan(
        mul(a, softplus(x)),
        chunk_size,
        scale=scale,
        cu_seqlens=cu_seqlens,
        output_dtype=output_dtype or g.dtype,
    )


def backward(g, A_log, dt_bias, dyg):
    x, a = _terms(g, A_log, dt_bias)
    grad = mul(dyg.float(), a)
    dx = mul(grad, sigmoid(x))
    h = g.size(-1)
    da = sum_dim(mul(grad, softplus(x)).reshape(-1, h), [0])
    db = None if dt_bias is None else sum_dim(dx.reshape(-1, h), [0]).to(dt_bias)
    return dx.to(g.dtype), da.view_as(A_log).to(A_log), db
