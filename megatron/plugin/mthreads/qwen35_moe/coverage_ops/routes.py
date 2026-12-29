# Copyright (c) 2026, BAAI. All rights reserved.
import torch
import triton
from flag_gems.ops.cumsum import cumsum
from flag_gems.ops.index_select import index_select
from flag_gems.ops.nonzero import nonzero_kernel
from flag_gems.ops.remainder import remainder
from flag_gems.ops.segment_reduce import segment_reduce
from flag_gems.ops.sum import sum_dim


def prepare(mask):
    if mask.ndim != 2 or mask.dtype not in (torch.bool, torch.uint8) or mask.numel() >= 2**31:
        raise ValueError("routing mask")
    n, c = mask.shape
    if not n * c:
        return mask, None, torch.zeros(n + 1, dtype=torch.long, device=mask.device)
    binary = mask.bool()
    col = binary.T.contiguous().view(-1)
    prefix = cumsum(col.int(), 0, dtype=torch.int32)
    offsets = torch.zeros(n + 1, dtype=torch.long, device=mask.device)
    offsets[1:] = cumsum(sum_dim(binary.int(), [1], dtype=torch.int64), 0, dtype=torch.int64)
    return binary, (col, prefix), offsets


def positions(mask, scan, count):
    # Keep capacity independent of the host count to prevent a bad count causing OOB writes.
    a = torch.empty_like(scan, dtype=torch.long)
    size = torch.tensor([mask.numel()], device=mask.device, dtype=torch.int32)
    nonzero_kernel[lambda meta: (triton.cdiv(mask.numel(), meta["BLOCK_SIZE"]),)](
        mask, scan, a, mask.numel(), size, 1
    )
    return a[:count]


def finish(prepared, count):
    mask, data, offsets = prepared
    n, c = mask.shape
    if not 0 <= count <= n * c:
        raise ValueError("invalid count")
    if data is not None and torch.stack([data[1][-1].long(), offsets[-1]]).tolist() != [
        count,
        count,
    ]:
        raise ValueError("bad route count")
    if not count:
        flat = mask.new_empty((0,), dtype=torch.long)
        rows = flat.clone()
        order = flat.clone()
    else:
        col, prefix = data
        flat = positions(col, prefix, count)
        rows = remainder(flat, n)
        rm = mask.contiguous().view(-1)
        ids = positions(rm, cumsum(rm.int(), 0, dtype=torch.int32), count)
        ranks = prefix.view(c, n).T.contiguous().view(-1)
        order = index_select(ranks, 0, ids).long() - 1
    rows._fs_csr = (n, order, offsets)
    return flat, rows


def gather_sum(x, idx, n, csr=None):
    order, offs = csr if csr is not None else idx._fs_csr[1:]
    if not x.numel():
        return x.new_zeros((n, *x.shape[1:]))
    # Retain the original strided-input semantics. Contiguous production inputs
    # incur no full-size copy; the index_select temporaries are column-bounded.
    x = x.contiguous()
    width = x[0].numel()
    flat = x.view(x.shape[0], width)
    out = x.new_empty((n, *x.shape[1:]))
    result = out.view(n, width)
    for start in range(0, width, 128):
        end = min(start + 128, width)
        tile = flat[:, start:end].contiguous()
        gathered = index_select(tile, 0, order)
        del tile
        reduced = segment_reduce(gathered, "sum", offsets=offs)
        del gathered
        result[:, start:end].copy_(reduced)
        del reduced
    return out


def install():
    from megatron.plugin.mthreads.transformer.moe import route_compaction as rc
    from megatron.plugin.mthreads.transformer.moe import token_dispatcher as td

    rc.prepare, rc.finish = prepare, finish

    def reduce_rows(x, idx, n, csr=None):
        return gather_sum(x, idx, n, td._csr(idx, n) if csr is None else csr)

    td._gather_sum = reduce_rows
