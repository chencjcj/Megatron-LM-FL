# Copyright (c) 2026, BAAI. All rights reserved.
"""Run-local instance adapter; preserves MCore activation/gate and parameter identity.

Not installed globally. Explicit attach() validation rejects modes not covered
by the standalone shared-expert tests. State-dict keys remain unchanged.
"""
import os
from types import MethodType

import torch

from . import shared_weight_linear as impl


def attach(module):
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TERowParallelLinear,
    )
    from megatron.core.transformer.moe.shared_experts import SharedExpertMLP

    if not isinstance(module, SharedExpertMLP):
        raise TypeError("Only SharedExpertMLP supported")
    if getattr(module, "_local_shared_attached", False):
        raise ValueError("Already attached")
    cfg = module.config
    if (
        not cfg.sequence_parallel
        or cfg.moe_shared_expert_overlap
        or cfg.fp8
        or cfg.fp4
        or cfg.add_bias_linear
        or cfg.cpu_offloading
        or cfg.delay_wgrad_compute
        or not cfg.gradient_accumulation_fusion
        or cfg.tp_comm_overlap
        or cfg.params_dtype != torch.bfloat16
    ):
        raise ValueError("Unsupported shared-expert configuration")
    if not isinstance(module.linear_fc1, TEColumnParallelLinear) or not isinstance(
        module.linear_fc2, TERowParallelLinear
    ):
        raise TypeError("Expected TE column/row linears")
    if module.tp_group.size() != 4:
        raise ValueError("Only tested TP4 configuration supported")
    if getattr(module.linear_fc1.weight, "partition_stride", None) != 2:
        raise ValueError("FC1 must use gate/up stride2 sharding")
    if module.linear_fc1.weight.shape != (512, 3072) or module.linear_fc2.weight.shape != (
        3072,
        256,
    ):
        raise ValueError("Only tested H3072 shared F1024 supported")
    if module.linear_fc1.weight.device.type != "musa":
        raise ValueError("Only MUSA supported")
    originals = []
    for fc, linear in ((1, module.linear_fc1), (2, module.linear_fc2)):
        if (
            not hasattr(linear.weight, "main_grad")
            or linear.weight.main_grad.dtype != torch.float32
        ):
            raise ValueError("Attach only after FP32 main_grad allocation")
        originals.append((linear, linear.forward))

        def forward(self, hidden_states, *, _fc=fc):
            output = impl.LocalSharedLinear.apply(hidden_states, self.weight, _fc, self.tp_group)
            return output, None

        linear.forward = MethodType(forward, linear)
    if os.getenv("QWEN122B_GATE_2D") == "1" and module.use_shared_expert_gate:
        # Specialize this benchmark instance, not the shared Megatron core.
        originals.append((module, module.forward))

        def gated_forward(self, hidden_states):
            output, _ = super(SharedExpertMLP, self).forward(hidden_states)
            score = torch.nn.functional.linear(hidden_states, self.gate_weight).sigmoid()
            if output.ndim != 3 or output.shape[1] != 1 or score.shape != (*output.shape[:2], 1):
                raise RuntimeError("Expected a single packed microbatch")
            return (output.squeeze(1) * score.squeeze(1)).unsqueeze(1)

        module.forward = MethodType(gated_forward, module)
    module._local_shared_attached = True

    def restore():
        for linear, method in originals:
            linear.forward = method
        module._local_shared_attached = False

    return restore
