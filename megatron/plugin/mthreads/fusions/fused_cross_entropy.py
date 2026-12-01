# Copyright (c) BAAI Corporation.
"""Fused vocab-parallel cross entropy through the triton kernels on MUSA.

The native fused version casts the whole [s, b, vocab / tp] logits to fp32 and keeps
the fp32 softmax alive until backward (4 GiB per microbatch for Qwen3.5 at seq 8192,
mbs 2, vocab 248320 / tp 4) and runs ~5 fp32 passes in forward and ~7 in backward.
The triton version keeps only the logits plus two fp32 values per token and does one
pass per direction.
"""

from megatron.core.fusions.triton_cross_entropy import triton_vocab_parallel_cross_entropy


def fused_vocab_parallel_cross_entropy(vocab_parallel_logits, target, tp_group):
    """Same contract as the core ``fused_vocab_parallel_cross_entropy``."""
    return triton_vocab_parallel_cross_entropy(vocab_parallel_logits, target, tp_group)
