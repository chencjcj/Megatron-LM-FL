# Copyright (c) 2026, BAAI. All rights reserved.
"""Run-local fresh-route stable compaction; never replay routes or change transport.

The mask is [rows, destinations]. Forward order is destination-major then row;
inverse CSR order is row-major then destination, exactly as stable argsort.
"""
import torch
import triton
import triton.language as tl


def install_bool_sum_guard(gems):
    """Promote boolean masks before FlagGems sum.dim_IntList on MUSA."""
    import functools

    original = gems.sum_dim

    @functools.wraps(original)
    def checked(inp, dim=None, keepdim=False, *, dtype=None):
        if inp.dtype == torch.bool and inp.device.type == "musa" and dtype in (None, torch.int64):
            inp = inp.to(torch.int32)
            dtype = torch.int64
        return original(inp, dim, keepdim, dtype=dtype)

    entries = [item for item in gems._FULL_CONFIG if item[0] == "sum.dim_IntList"]
    if len(entries) != 1 or entries[0][1] is not original:
        raise RuntimeError("Unexpected FlagGems sum registration")
    gems._FULL_CONFIG = tuple(
        (item[0], checked, *item[2:]) if item[0] == "sum.dim_IntList" else item
        for item in gems._FULL_CONFIG
    )
    gems.FULL_CONFIG_BY_FUNC["sum_dim"] = [item for item in gems._FULL_CONFIG if item[1] is checked]
    gems.sum_dim = checked


@triton.jit(do_not_specialize=["N", "S0", "S1"])
def _block_count(mask, counts, N, C: tl.constexpr, S0, S1, B: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)
    row, col = p % N, p // N
    selected = tl.load(mask + row * S0 + col * S1, p < N * C, other=0) != 0
    tl.store(counts + tl.program_id(0), tl.sum(selected.to(tl.int32), 0))


@triton.jit(do_not_specialize=["N", "S0", "S1"])
def _compact(mask, block_ends, flat, rows, positions, N, C: tl.constexpr, S0, S1, B: tl.constexpr):
    block = tl.program_id(0)
    p = block * B + tl.arange(0, B)
    row, col = p % N, p // N
    selected = tl.load(mask + row * S0 + col * S1, p < N * C, other=0) != 0
    base = tl.load(block_ends + block - 1, block > 0, other=0)
    dest = base + tl.cumsum(selected.to(tl.int32), 0) - 1
    tl.store(flat + dest, p.to(tl.int64), selected)
    tl.store(rows + dest, row.to(tl.int64), selected)
    tl.store(positions + row * C + col, tl.where(selected, dest + 1, 0), p < N * C)


@triton.jit(do_not_specialize=["N"])
def _inverse(positions, offsets, order, N, C: tl.constexpr, BC: tl.constexpr, BR: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.arange(0, BC)
    pos = tl.load(
        positions + rows[:, None] * C + cols[None, :],
        (rows[:, None] < N) & (cols[None, :] < C),
        other=0,
    )
    selected = pos > 0
    local = tl.cumsum(selected.to(tl.int32), 1) - 1
    start = tl.load(offsets + rows, rows < N, other=0)
    tl.store(order + start[:, None] + local, (pos - 1).to(tl.int64), selected)


def prepare(mask):
    """Fixed-shape GPU work; neither a host scalar read nor data-dependent size."""
    if mask.ndim != 2 or mask.dtype not in (torch.bool, torch.uint8):
        raise ValueError("Expected two-dimensional bool/uint8 routing mask")
    n, c = mask.shape
    offsets = torch.empty(n + 1, dtype=torch.int64, device=mask.device)
    offsets[:1].zero_()
    torch.cumsum(mask.sum(dim=1, dtype=torch.int64), 0, out=offsets[1:])
    blocks = triton.cdiv(n * c, 1024)
    counts = torch.empty(blocks, dtype=torch.int32, device=mask.device)
    if blocks:
        _block_count[(blocks,)](mask, counts, n, c, *mask.stride(), B=1024)
    ends = torch.cumsum(counts, 0, dtype=torch.int32)
    return mask, ends, offsets


def finish(prepared, count):
    """Allocate exact outputs with an already-known host count and attach inverse CSR."""
    mask, ends, offsets = prepared
    n, c = mask.shape
    if not 0 <= count <= n * c or n * c >= 2**31:
        raise ValueError("Invalid count or route matrix exceeds int32 indexing bound")
    if n * c:
        totals = torch.stack([ends[-1].long(), offsets[-1]]).tolist()
        if totals != [count, count]:
            raise RuntimeError(f"Inconsistent routing counts: allocated {count}, scans {totals}")
    flat = torch.empty(count, dtype=torch.int64, device=mask.device)
    rows = torch.empty_like(flat)
    order = torch.empty_like(flat)
    if n * c:
        positions = torch.empty((n, c), dtype=torch.int32, device=mask.device)
        _compact[(ends.numel(),)](mask, ends, flat, rows, positions, n, c, *mask.stride(), B=1024)
        _inverse[(triton.cdiv(n, 32),)](
            positions, offsets, order, n, c, triton.next_power_of_2(c), 32
        )
    rows._fs_csr = (n, order, offsets)
    return flat, rows


def compact(mask, count):
    return finish(prepare(mask), count)
