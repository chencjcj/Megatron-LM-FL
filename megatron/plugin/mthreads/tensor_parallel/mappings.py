# Copyright (c) 2026, BAAI. All rights reserved.
"""Padded uneven reduce-scatter override for MUSA / flagcx."""

import torch

from megatron.core.tensor_parallel import mappings


def _reduce_scatter_along_first_dim(
    input_: torch.Tensor,
    group,
    input_split_sizes=None,
    use_global_buffer: bool = False,
) -> torch.Tensor:
    """Pad uneven splits to equal size so ``reduce_scatter_tensor`` works on flagcx."""
    if (
        input_split_sizes is None
        or group is None
        or group.size() == 1
        or input_.device.type != "musa"
    ):
        return mappings._reduce_scatter_along_first_dim.__wrapped__(
            input_, group, input_split_sizes, use_global_buffer
        )
    world_size, rank = group.size(), group.rank()
    max_split = max(input_split_sizes)
    tail = input_.shape[1:]
    padded = input_.new_zeros((world_size * max_split,) + tuple(tail))
    offset = 0
    for r, size in enumerate(input_split_sizes):
        if size:
            padded[r * max_split : r * max_split + size].copy_(input_[offset : offset + size])
        offset += size
    output = input_.new_empty((max_split,) + tuple(tail))
    torch.distributed.reduce_scatter_tensor(output, padded, group=group)
    return output[: input_split_sizes[rank]]
