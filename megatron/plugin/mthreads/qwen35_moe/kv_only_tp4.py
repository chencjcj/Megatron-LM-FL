# Copyright (c) 2026, BAAI. All rights reserved.
"""TP4, KV2, head_dim=256, gated Qwen3.5 attention. Benchmark only.

New projection layout is [8 Q, 8 gates, K or V]. A pair shares only the
last head. All-gather backward MUST sum both ranks' gradients for K and V.
Never load a standard shard directly in this layout or save it as standard.
"""
import torch
import torch.distributed as dist


def pair_group(tp):
    ranks = dist.get_process_group_ranks(tp)
    start = dist.get_rank() // 4 * 4
    if ranks != list(range(start, start + 4)) or dist.get_world_size() % 4:
        raise ValueError("Contiguous ascending TP4 ranks required")
    local = None
    for first in range(0, dist.get_world_size(), 2):
        group = dist.new_group([first, first + 1])
        if first <= dist.get_rank() < first + 2:
            local = group
    if local is None or local.rank() != tp.rank() % 2:
        raise RuntimeError("Pair group mismatch")
    return local


def repack(shard, pair, reverse=False):
    """Collect one pair's weight/gradient shards and permute rows losslessly."""
    if pair.size() != 2 or shard.shape != (4352, 3072):
        raise ValueError("Expected two TP shards of [4352,3072]")
    buf = shard.new_empty((8704, 3072))
    dist.all_gather_into_tensor(buf, shard.contiguous(), group=pair)
    # Original pair layout: [Q0..15, G0..15, K, V].
    heads = buf.view(34, 256, 3072)
    if reverse:
        pieces = (heads[:8], heads[17:25], heads[8:16], heads[25:33], heads[16:17], heads[33:34])
        return torch.cat(pieces, dim=0).chunk(2)[pair.rank()].reshape_as(shard).clone()
    i = pair.rank() * 8
    kv = 32 + pair.rank()
    return torch.cat(
        [heads[i : i + 8], heads[16 + i : 24 + i], heads[kv : kv + 1]], dim=0
    ).reshape_as(shard)


def split_local(projected, pair):
    from megatron.core.tensor_parallel.mappings import (
        all_gather_last_dim_from_tensor_parallel_region,
    )

    if projected.ndim != 3 or projected.shape[-1] != 4352 or pair.size() != 2:
        raise ValueError("Expected gated TP4 projection")
    s, b, _ = projected.shape
    q, gate, kvpart = projected.split([2048, 2048, 256], dim=-1)
    kv = all_gather_last_dim_from_tensor_parallel_region(kvpart.contiguous(), group=pair)
    k, v = kv.view(s, b, 2, 256).split(1, dim=2)
    return q.view(s, b, 8, 256), k, v, gate.view(s, b, 8, 256)
