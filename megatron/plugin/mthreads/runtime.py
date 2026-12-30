# Copyright (c) 2026, BAAI. All rights reserved.
"""Centralized MUSA runtime patches for third-party libraries (MT-TE, fla, MCCL).

Called lazily from ``PlatformMUSA.apply_runtime_patches()`` (invoked during
``initialize_megatron()`` or explicitly by callers). All patch functions are
idempotent.
"""

from megatron.plugin.mthreads._env import env_flag, s5000_opt_enabled


def apply_musa_runtime_patches() -> None:
    """Apply MUSA compatibility and opt-in throughput patches. Idempotent."""
    # Each installer guards its own targets. A previous call may have run
    # before optional dependencies exposed all their entry points.

    from megatron.plugin.mthreads.distributed.collectives import apply_musa_serial_tp_comm_patch
    from megatron.plugin.mthreads.extensions.attention import apply_musa_attention_patch
    from megatron.plugin.mthreads.extensions.fla import (
        apply_musa_gdn_fused_patch,
        apply_musa_gdn_patch,
        apply_musa_hadamard_patch,
    )
    from megatron.plugin.mthreads.extensions.transformer_engine import (
        apply_musa_te_extra_state_patch,
        apply_musa_te_fix_empty_bias_patch,
        apply_musa_te_grouped_linear_patch,
        apply_musa_te_layernorm_patch,
        apply_musa_te_rmsnorm_zero_centered_patch,
        apply_musa_ub_saved_ln_out_fix,
        apply_musa_ub_skip_patch,
    )

    s5000_opt = s5000_opt_enabled()

    # Always-on MT-TE / DSA compatibility fixes.
    apply_musa_te_grouped_linear_patch()
    apply_musa_te_layernorm_patch()
    apply_musa_te_rmsnorm_zero_centered_patch()
    apply_musa_te_extra_state_patch()
    apply_musa_te_fix_empty_bias_patch()
    apply_musa_ub_saved_ln_out_fix()
    apply_musa_ub_skip_patch()
    apply_musa_hadamard_patch()

    # Attention & GDN backends / fusions.
    apply_musa_attention_patch()
    apply_musa_gdn_patch(
        pin_fla_configs=env_flag("MG_FL_MUSA_FLA_CONFIGS", s5000_opt),
        unfused_kkt_solve=env_flag("MG_FL_MUSA_FLA_UNFUSED_KKT_SOLVE", s5000_opt),
    )
    apply_musa_gdn_fused_patch(
        in_kernel=env_flag("MG_FL_MUSA_GDN_IN_KERNEL_FUSE", s5000_opt),
        fused_gated_norm=env_flag("MG_FL_MUSA_GDN_FUSED_GATED_NORM", s5000_opt),
    )

    # Collective optimizations.
    if env_flag("MG_FL_MUSA_SERIAL_TP_COMM", s5000_opt):
        apply_musa_serial_tp_comm_patch()


__all__ = ["apply_musa_runtime_patches"]
