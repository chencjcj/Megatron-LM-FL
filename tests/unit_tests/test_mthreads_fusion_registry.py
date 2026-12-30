# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MUSA fusions plugin regression tests."""


import pytest

from megatron.plugin import decorators

_MUSA_LAZY_OVERRIDES = {
    "fused_bias_swiglu.swiglu": "megatron.plugin.mthreads.fusions.fused_bias_swiglu.swiglu",
    "fused_bias_swiglu.bias_swiglu_impl": (
        "megatron.plugin.mthreads.fusions.fused_bias_swiglu.bias_swiglu_impl"
    ),
    "fused_bias_swiglu.weighted_bias_swiglu_impl": (
        "megatron.plugin.mthreads.fusions.fused_bias_swiglu.weighted_bias_swiglu_impl"
    ),
    "fused_cross_entropy.fused_vocab_parallel_cross_entropy": (
        "megatron.plugin.mthreads.fusions.fused_cross_entropy." "fused_vocab_parallel_cross_entropy"
    ),
    "GPTModel._postprocess": (
        "megatron.plugin.mthreads.fusions.fused_cross_entropy.gpt_postprocess"
    ),
}


@pytest.mark.parametrize("method_key,impl_path", _MUSA_LAZY_OVERRIDES.items())
def test_musa_lazy_override_registration(method_key, impl_path):
    assert decorators._lazy_registry[method_key]["musa"] == impl_path
