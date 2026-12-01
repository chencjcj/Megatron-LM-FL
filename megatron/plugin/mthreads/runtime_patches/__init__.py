# Copyright (c) BAAI Corporation.
"""Runtime patches for Transformer-Engine (MT-TE), fla and triton on MUSA.

The ``@overridable`` registry only reaches functions in megatron core. These
patches fix or speed up code in the libraries Megatron calls into, so they replace
module attributes instead. ``PlatformMUSA.apply_runtime_patches`` applies them once
per process; it must run before the model is built (GatedDeltaNet and TE modules
bind some of the patched functions at construction).

Opt-in environment variables:
  MG_FL_MUSA_GDN_IMPL=fla|torch|torch_v2   GDN ops (default fla when importable)
  MG_FL_MUSA_ATTN_RECOMPUTE_CACHE=1        reuse the no-grad attention forward in recompute
  MG_FL_MUSA_UB_SKIP=<names>               userbuffer communicators not to create
  MG_FL_MUSA_FP8_DEDUP_RECOMPUTE_AMAX=1    one FP8 amax reduction per microbatch under recompute
"""

_APPLIED = False


def apply_musa_runtime_patches():
    """Apply all MUSA runtime patches. Idempotent."""
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True

    from megatron.plugin.mthreads.runtime_patches import (
        attention,
        gdn,
        te_fp8,
        te_modules,
        te_norm,
        te_userbuffers,
    )

    te_norm.apply_musa_te_layernorm_patch()
    te_norm.apply_musa_te_rmsnorm_zero_centered_patch()
    te_norm.apply_musa_hadamard_patch()
    te_modules.apply_musa_te_extra_state_patch()
    te_modules.apply_musa_te_grouped_linear_patch()
    te_userbuffers.apply_musa_ub_skip_patch()
    te_userbuffers.apply_musa_ub_saved_ln_out_fix()
    te_fp8.apply_fp8_recompute_amax_dedup_patch()
    attention.apply_musa_large_head_dim_attn_patch()
    gdn.apply_musa_gdn_patch()
