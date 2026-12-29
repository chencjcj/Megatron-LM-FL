# Copyright (c) 2026, BAAI. All rights reserved.
"""Run-local 122B BF16 coverage replacements. Only enable in FlagGems trials."""
import torch

from . import gates, gdn, routes


def install():
    from megatron.core.transformer.moe import moe_utils

    original = moe_utils._topk_routing_map

    def routing_map(logits, top_indices):
        if logits.device.type != "musa":
            return original(logits, top_indices)
        values = torch.ones_like(top_indices, dtype=torch.int32)
        return torch.zeros_like(logits, dtype=torch.int32).scatter(1, top_indices, values).bool()

    moe_utils._topk_routing_map = routing_map
    gates.install()
    routes.install()
    gdn.install()
