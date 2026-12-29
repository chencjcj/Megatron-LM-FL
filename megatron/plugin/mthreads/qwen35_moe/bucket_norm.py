# Copyright (c) 2026, BAAI. All rights reserved.
"""Use the parallel FlagGems reduction for very large flat FP32 buckets."""
from functools import wraps

import torch


def install(gems):
    original = gems.norm_scalaropt_dim

    @wraps(original)
    def norm(x, p, dim, keepdim=False):
        if (
            x.device.type == 'musa'
            and x.dtype == torch.float32
            and x.ndim == 1
            and x.is_contiguous()
            and x.numel() >= 2**24
            and p == 2
            and dim in ([0], [-1], (0,), (-1,))
            and not x.requires_grad
        ):
            # dim=None uses the two-pass L2 kernel, unlike the single-row dim=0 kernel.
            parts = [gems.norm(part, p=2, dim=None) for part in x.split(2**26)]
            return gems.norm(torch.stack(parts), p=2, dim=None, keepdim=keepdim)
        return original(x, p, dim, keepdim)

    entries = [e for e in gems._FULL_CONFIG if e[0] == 'norm.ScalarOpt_dim']
    if len(entries) != 1 or entries[0][1] is not original:
        raise RuntimeError('Unexpected FlagGems norm registration')
    gems._FULL_CONFIG = tuple(
        (e[0], norm, *e[2:]) if e is entries[0] else e for e in gems._FULL_CONFIG
    )
    gems.FULL_CONFIG_BY_FUNC['norm_scalaropt_dim'] = [e for e in gems._FULL_CONFIG if e[1] is norm]
    gems.norm_scalaropt_dim = norm
