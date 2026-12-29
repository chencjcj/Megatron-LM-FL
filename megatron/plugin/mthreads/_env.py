# Copyright (c) 2026, BAAI. All rights reserved.
"""Environment flag helpers shared by MUSA plugin overrides and runtime patches."""

import os


def env_flag(name: str, default: bool = False) -> bool:
    """Return True when environment variable ``name`` is set to a truthy flag."""
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes")


def s5000_opt_enabled() -> bool:
    """Return whether the MTT S5000 throughput preset is enabled."""
    return env_flag("FLAGSCALE_MUSA_S5000_OPT", False)


def is_rank_0() -> bool:
    """Return True on rank 0 (or outside distributed runs)."""
    return int(os.environ.get("RANK", "0")) == 0
