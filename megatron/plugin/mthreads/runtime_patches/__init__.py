# Copyright (c) 2026, BAAI. All rights reserved.
"""Centralized MUSA runtime patches for third-party libraries (MT-TE, fla, MCCL).

Called lazily from ``PlatformMUSA.apply_runtime_patches()`` (invoked during
``initialize_megatron()`` or explicitly by callers). All patch functions are
idempotent.

Environment variables (all optional; correctness patches apply automatically):

- ``FLAGSCALE_MUSA_S5000_OPT=1``:
    Preset enabling verified MTT S5000 throughput optimizations (pinned ``fla``
    GDN configs + unfused kkt/solve, in-kernel GDN fusion, fused gated RMSNorm,
    Triton SwiGLU, fused attention output gate, serialized TE TP collectives).
    Individual flags below override the preset when explicitly set (``0``/``1``).
- ``FLAGSCALE_MUSA_GDN_IMPL={torch,fla}`` (default: ``torch``)
- ``FLAGSCALE_MUSA_ATTN_BACKEND={sdpa,fla,fla_s5000}`` (default: ``sdpa``)
- ``FLAGSCALE_MUSA_ATTN_RECOMPUTE_CACHE=1``
- ``FLAGSCALE_MUSA_CE_IMPL={native,triton,fused_output}`` (default: ``native``)
- ``FLAGSCALE_MUSA_CE_INPLACE=1``, ``FLAGSCALE_MUSA_CE_CHUNK_ROWS=2048``
- ``FLAGSCALE_MUSA_MOE_DEDUP_A2A=1``, ``FLAGSCALE_MUSA_MOE_DEDUP_GATHER_SUM=1``
- ``FLAGSCALE_MUSA_MOE_GATHER_UNPERMUTE=1``
- ``FLAGSCALE_MUSA_TRITON_SWIGLU=1``, ``FLAGSCALE_MUSA_TRITON_WEIGHTED_SWIGLU=1``
- ``FLAGSCALE_MUSA_FUSED_ATTN_GATE=1``
- ``FLAGSCALE_MUSA_EAGER_COMM_INIT=1``
- ``FLAGSCALE_MUSA_SERIAL_TP_COMM=1``
- ``FLAGSCALE_MUSA_UB_SKIP=<comma-separated UB names>``
- ``FLAGSCALE_MUSA_FP8_DEDUP_RECOMPUTE_AMAX=1`` (also accepts
  ``MG_FL_MUSA_FP8_DEDUP_RECOMPUTE_AMAX=1``)
"""

from megatron.plugin.mthreads._env import env_flag, s5000_opt_enabled

_APPLIED = False


def apply_musa_runtime_patches() -> None:
    """Apply MUSA compatibility and opt-in throughput patches. Idempotent."""
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True

    from megatron.plugin.mthreads.runtime_patches.attention import apply_musa_attention_patch
    from megatron.plugin.mthreads.runtime_patches.collectives import (
        apply_musa_eager_comm_init_patch,
        apply_musa_serial_tp_comm_patch,
    )
    from megatron.plugin.mthreads.runtime_patches.gdn import (
        apply_musa_gdn_fused_patch,
        apply_musa_gdn_patch,
        apply_musa_hadamard_patch,
    )
    from megatron.plugin.mthreads.runtime_patches.te_compat import (
        apply_musa_te_extra_state_patch,
        apply_musa_te_fix_empty_bias_patch,
        apply_musa_te_grouped_linear_patch,
        apply_musa_te_layernorm_patch,
        apply_musa_te_rmsnorm_zero_centered_patch,
        apply_musa_ub_saved_ln_out_fix,
        apply_musa_ub_skip_patch,
    )
    from megatron.plugin.mthreads.runtime_patches.te_fp8 import apply_fp8_recompute_amax_dedup_patch

    s5000_opt = s5000_opt_enabled()

    # Always-on MT-TE / DSA compatibility fixes.
    apply_musa_te_grouped_linear_patch()
    apply_musa_te_layernorm_patch()
    apply_musa_te_rmsnorm_zero_centered_patch()
    apply_musa_te_extra_state_patch()
    apply_musa_te_fix_empty_bias_patch()
    apply_musa_ub_saved_ln_out_fix()
    apply_musa_ub_skip_patch()
    apply_fp8_recompute_amax_dedup_patch()
    apply_musa_hadamard_patch()

    # Attention & GDN backends / fusions.
    apply_musa_attention_patch()
    apply_musa_gdn_patch(
        pin_fla_configs=env_flag("FLAGSCALE_MUSA_FLA_CONFIGS", s5000_opt),
        unfused_kkt_solve=env_flag("FLAGSCALE_MUSA_FLA_UNFUSED_KKT_SOLVE", s5000_opt),
    )
    apply_musa_gdn_fused_patch(
        in_kernel=env_flag("FLAGSCALE_MUSA_GDN_IN_KERNEL_FUSE", s5000_opt),
        fused_gated_norm=env_flag("FLAGSCALE_MUSA_GDN_FUSED_GATED_NORM", s5000_opt),
    )

    # Collective optimizations.
    if env_flag("FLAGSCALE_MUSA_EAGER_COMM_INIT", False):
        apply_musa_eager_comm_init_patch()
    if env_flag("FLAGSCALE_MUSA_SERIAL_TP_COMM", s5000_opt):
        apply_musa_serial_tp_comm_patch()


__all__ = ["apply_musa_runtime_patches"]
