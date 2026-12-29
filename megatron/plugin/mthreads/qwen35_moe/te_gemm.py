# Copyright (c) 2026, BAAI. All rights reserved.
"""BF16 adapters: MT-TE 2.0 accepts explicit workspaces; TE-FL allocates them."""
from inspect import signature

from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm as _gemm
from transformer_engine.pytorch.module.grouped_linear import general_grouped_gemm as _grouped

_explicit = "workspace" in signature(_gemm).parameters
_grouped_explicit = "workspaces" in signature(_grouped).parameters
if _explicit:
    from transformer_engine.pytorch.module.base import get_workspace
if _grouped_explicit:
    from transformer_engine.pytorch.module.grouped_linear import get_multi_stream_cublas_workspace


def general_gemm(a, b, **kwargs):
    if _explicit:
        return _gemm(a, b, get_workspace(), **kwargs)
    return _gemm(a, b, **kwargs)


def general_grouped_gemm(a, b, out, dtype, **kwargs):
    if _grouped_explicit:
        return _grouped(a, b, out, dtype, get_multi_stream_cublas_workspace(), **kwargs)
    return _grouped(a, b, out, quantization_params=[None] * len(a), out_dtype=dtype, **kwargs)


def pin_s5000_gems_mm():
    """Avoid multistage BF16 MM autotune faults in 122B MoE wgrad on S5000."""
    from flag_gems.ops.mm import mm_kernel_general

    tuner = mm_kernel_general.fn
    safe = [
        cfg
        for cfg in tuner.configs
        if cfg.num_stages == 1
        and cfg.num_warps == 8
        and all(cfg.kwargs.get(k) == 64 for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K"))
    ]
    if len(safe) != 1 or mm_kernel_general._has_flagtune_tuner:
        raise RuntimeError("Unexpected FlagGems MM tuner; cannot pin S5000 configuration")
    tuner.configs = safe
