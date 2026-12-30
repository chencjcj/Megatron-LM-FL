# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MUSA preset and environment compatibility tests."""

import pytest

from megatron.plugin.mthreads import _env as musa_env


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, False),
        ("1", True),
        ("true", True),
        (" TRUE ", True),
        ("yes", True),
        ("0", False),
        ("false", False),
        ("", False),
        ("off", False),
    ],
)
def test_env_flag(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("TEST_MUSA_FLAG", raising=False)
    else:
        monkeypatch.setenv("TEST_MUSA_FLAG", value)
    assert musa_env.env_flag("TEST_MUSA_FLAG") is expected
    assert musa_env.env_flag("TEST_MUSA_FLAG", True) is (True if value is None else expected)


def test_s5000_moe_profile(monkeypatch):
    for name in (
        "MG_FL_MUSA_PROFILE",
        "FLAGSCALE_MUSA_GDN_IMPL",
        "MG_FL_MUSA_S5000_OPT",
        "MG_FL_MUSA_GDN_IMPL",
        "MG_FL_MUSA_MOE_DEDUP_A2A",
        "MG_FL_MUSA_CE_IMPL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MG_FL_MUSA_S5000_OPT", "1")
    assert not musa_env.env_flag("MG_FL_MUSA_MOE_DEDUP_A2A")
    assert musa_env.option("MG_FL_MUSA_CE_IMPL") is None
    monkeypatch.delenv("MG_FL_MUSA_S5000_OPT")
    monkeypatch.setenv("MG_FL_MUSA_PROFILE", "s5000_moe")
    assert musa_env.s5000_opt_enabled()
    assert musa_env.env_flag("MG_FL_MUSA_MOE_DEDUP_A2A")
    assert musa_env.option("MG_FL_MUSA_CE_IMPL") == "fused_output"
    assert musa_env.option("MG_FL_MUSA_GDN_IMPL") == "fla"
    monkeypatch.setenv("MG_FL_MUSA_MOE_DEDUP_A2A", "0")
    monkeypatch.setenv("MG_FL_MUSA_GDN_IMPL", "torch")
    assert not musa_env.env_flag("MG_FL_MUSA_MOE_DEDUP_A2A")
    assert musa_env.option("MG_FL_MUSA_GDN_IMPL") == "torch"


def test_s5000_opt_enabled_reads_preset(monkeypatch):
    monkeypatch.delenv("MG_FL_MUSA_S5000_OPT", raising=False)
    assert musa_env.s5000_opt_enabled() is False
    monkeypatch.setenv("MG_FL_MUSA_S5000_OPT", "1")
    assert musa_env.s5000_opt_enabled() is True


@pytest.mark.parametrize(
    "legacy,canonical",
    [
        ("FLAGSCALE_MUSA_GDN_IMPL", "MG_FL_MUSA_GDN_IMPL"),
        ("FLAGSCALE_MUSA_ATTN_RECOMPUTE_CACHE", "MG_FL_MUSA_ATTN_RECOMPUTE_CACHE"),
        ("FLAGSCALE_PREALLOC_CPU_GRADS", "MG_FL_MUSA_PREALLOC_CPU_GRADS"),
    ],
)
def test_legacy_options_do_not_override_explicit_settings(monkeypatch, legacy, canonical):
    monkeypatch.setenv("MG_FL_MUSA_PROFILE", "s5000_moe")
    monkeypatch.delenv(canonical, raising=False)
    monkeypatch.setenv(legacy, "0")
    assert musa_env.option(canonical) == "0"
    monkeypatch.setenv(canonical, "1")
    assert musa_env.option(canonical) == "1"
