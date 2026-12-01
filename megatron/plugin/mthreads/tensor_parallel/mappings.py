# Copyright (c) BAAI Corporation.
"""Uneven reduce-scatter as a padded equal-size reduce-scatter.

With expert tensor parallelism > 1, the alltoall MoE dispatcher combines tokens with
``reduce_scatter_to_sequence_parallel_region(..., input_split_sizes=...)`` (the uneven
all-gather in dispatch has the same op in its backward). The core version uses the list
form of ``torch.distributed.reduce_scatter``, which flagcx rejects ("flagcx only support
same size reducescatter operation"). Pad every split to the largest one, run the
equal-size reduce-scatter and trim; the zero padding adds nothing to the sums.
"""

import torch

from megatron.core.tensor_parallel import mappings


def _reduce_scatter_along_first_dim(input_, group, input_split_sizes=None, use_global_buffer=False):
    """Same contract as the core ``_reduce_scatter_along_first_dim``."""
    if input_split_sizes is None or group is None or group.size() == 1:
        return mappings._reduce_scatter_along_first_dim.__wrapped__(
            input_, group, input_split_sizes, use_global_buffer
        )
    world_size, rank = group.size(), group.rank()
    max_split = max(input_split_sizes)
    tail = tuple(input_.shape[1:])
    padded = input_.new_zeros((world_size * max_split,) + tail)
    offset = 0
    for r, size in enumerate(input_split_sizes):
        if size:
            padded[r * max_split : r * max_split + size].copy_(input_[offset : offset + size])
        offset += size
    output = input_.new_empty((max_split,) + tail)
    torch.distributed.reduce_scatter_tensor(output, padded, group=group)
    return output[: input_split_sizes[rank]]
