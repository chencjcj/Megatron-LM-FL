# Copyright (c) 2026, BAAI. All rights reserved.
"""Environment flag helpers shared by MUSA plugin overrides and runtime patches."""

import os

# BF16 packed MoE throughput recipe. Keep the original S5000_OPT preset narrower:
# existing users of that switch must not silently change backends or collectives.
_S5000_MOE = {
    "MG_FL_MUSA_S5000_OPT": "1",
    "MG_FL_MUSA_GDN_IMPL": "fla",
    "MG_FL_MUSA_ATTN_BACKEND": "fla_s5000",
    "MG_FL_MUSA_ATTN_RECOMPUTE_CACHE": "1",
    "MG_FL_MUSA_CE_IMPL": "fused_output",
    "MG_FL_MUSA_MOE_DEDUP_A2A": "1",
    "MG_FL_MUSA_MOE_DEDUP_GATHER_SUM": "1",
    "MG_FL_MUSA_MOE_GATHER_UNPERMUTE": "1",
    "MG_FL_MUSA_TRITON_WEIGHTED_SWIGLU": "1",
    "MG_FL_MUSA_EAGER_COMM_INIT": "1",
}


def option(name: str, default: str | None = None) -> str | None:
    """Resolve canonical options, then legacy aliases, then profile defaults."""
    value = os.environ.get(name)
    if value is not None:
        return value
    if name.startswith("MG_FL_MUSA_"):
        legacy = (
            "FLAGSCALE_PREALLOC_CPU_GRADS"
            if name == "MG_FL_MUSA_PREALLOC_CPU_GRADS"
            else "FLAGSCALE_MUSA_" + name.removeprefix("MG_FL_MUSA_")
        )
        if legacy in os.environ:
            return os.environ[legacy]
        if os.environ.get("MG_FL_MUSA_PROFILE") == "s5000_moe":
            return _S5000_MOE.get(name, default)
    return default


def env_flag(name: str, default: bool = False) -> bool:
    """Return True when environment variable ``name`` is set to a truthy flag."""
    val = option(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes")


def s5000_opt_enabled() -> bool:
    """Return whether the MTT S5000 throughput preset is enabled."""
    return env_flag("MG_FL_MUSA_S5000_OPT", False)


def is_rank_0() -> bool:
    """Return True on rank 0 (or outside distributed runs)."""
    return int(os.environ.get("RANK", "0")) == 0
