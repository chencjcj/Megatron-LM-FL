# Copyright (c) 2026, BAAI. All rights reserved.
"""Bound temporary memory for MoE row selection with FlagGems."""

from megatron.plugin.mthreads._env import env_flag


def select_rows(x, ids):
    # FlagGems dim=0 materializes contiguous transposes of both input and output.
    if not env_flag("MG_FL_MUSA_GEMS_CHUNK_ROWS") or x.ndim != 2 or x.size(1) <= 256:
        return x.index_select(0, ids)
    result = x.new_empty((ids.numel(), x.size(1)))
    for src, dst in zip(x.split(256, dim=1), result.split(256, dim=1)):
        dst.copy_(src.index_select(0, ids))
    return result
