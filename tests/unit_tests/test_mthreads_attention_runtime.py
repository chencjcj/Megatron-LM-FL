# Copyright (c) 2026, BAAI. All rights reserved.
"""CPU tests for MUSA runtime patch installation against mock MT-TE modules."""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from megatron.plugin.mthreads import runtime
from megatron.plugin.mthreads.extensions import attention
from megatron.plugin.mthreads.extensions import fla as gdn
from megatron.plugin.mthreads.extensions import transformer_engine as te_compat
from tests.unit_tests import test_mthreads_runtime as te_fixtures

fake_te = te_fixtures.fake_te


@pytest.fixture
def mock_installers(monkeypatch):
    monkeypatch.setenv("MG_FL_MUSA_EAGER_COMM_INIT", "0")
    monkeypatch.setenv("MG_FL_MUSA_SERIAL_TP_COMM", "0")
    for module in (te_compat, gdn):
        for name in dir(module):
            if name.startswith("apply_"):
                monkeypatch.setattr(module, name, Mock())


def test_runtime_retry_and_idempotence(monkeypatch, fake_te, mock_installers):
    monkeypatch.setenv("MG_FL_MUSA_ATTN_BACKEND", "invalid")
    with pytest.raises(ValueError, match="MG_FL_MUSA_ATTN_BACKEND"):
        runtime.apply_musa_runtime_patches()

    monkeypatch.setenv("MG_FL_MUSA_ATTN_BACKEND", "sdpa")
    monkeypatch.setattr(attention, "is_rank_0", lambda: True)
    monkeypatch.setattr(attention, "logger", Mock())
    fake_te.attention.flash_attn_func = None
    runtime.apply_musa_runtime_patches()
    assert fake_te.attention.flash_attn_func is None
    attention.logger.info.assert_not_called()

    original = Mock()
    fake_te.attention.flash_attn_varlen_func = original
    runtime.apply_musa_runtime_patches()
    wrapped = fake_te.attention.flash_attn_varlen_func
    assert wrapped is not original
    attention.logger.info.assert_called_once()
    runtime.apply_musa_runtime_patches()
    assert fake_te.attention.flash_attn_varlen_func is wrapped
    attention.logger.info.assert_called_once()

    fake_te.attention.flash_attn_func = original
    runtime.apply_musa_runtime_patches()
    assert fake_te.attention.flash_attn_func is not original
    assert fake_te.attention.flash_attn_varlen_func is wrapped


def test_retry_after_partial_installation(monkeypatch, fake_te, mock_installers):
    monkeypatch.setenv("MG_FL_MUSA_ATTN_BACKEND", "sdpa")
    monkeypatch.setenv("MG_FL_MUSA_SERIAL_TP_COMM", "1")
    fake_te.attention.flash_attn_func = Mock()
    fake_te.distributed.allreduce = Mock()
    gdn.apply_musa_gdn_patch.side_effect = [RuntimeError("not ready"), None, None]
    with pytest.raises(RuntimeError, match="not ready"):
        runtime.apply_musa_runtime_patches()
    wrapped = fake_te.attention.flash_attn_func
    runtime.apply_musa_runtime_patches()
    collective = fake_te.distributed.allreduce
    # Even with attention and serial TP installed, other installers may need a retry.
    te_compat.apply_musa_te_layernorm_patch.reset_mock()
    runtime.apply_musa_runtime_patches()
    te_compat.apply_musa_te_layernorm_patch.assert_called_once()
    assert fake_te.attention.flash_attn_func is wrapped
    assert fake_te.distributed.allreduce is collective


def test_packed_fla_without_flash_attention(monkeypatch, fake_te):
    monkeypatch.setenv("MG_FL_MUSA_ATTN_BACKEND", "fla_s5000")
    monkeypatch.setenv("MG_FL_MUSA_TEFL_PACKED_FLA", "1")
    assert attention.apply_musa_attention_patch()
    packed = fake_te.attention.s5000_packed_fla
    assert callable(packed)
    assert attention.apply_musa_attention_patch()
    assert fake_te.attention.s5000_packed_fla is packed


def test_late_attention_shares_recompute_cache(monkeypatch, fake_te):
    monkeypatch.setenv("MG_FL_MUSA_ATTN_BACKEND", "fla")
    monkeypatch.setenv("MG_FL_MUSA_ATTN_RECOMPUTE_CACHE", "1")
    monkeypatch.setattr(attention, "_FLA_CONFIGS_PATCHED", False)
    monkeypatch.setattr(attention, "_CACHED_ATTN_FN", None)
    monkeypatch.setattr(attention, "_install_checkpoint_cache_hooks", Mock())
    cached = Mock(side_effect=lambda q, *args, **kwargs: q)
    monkeypatch.setattr(attention, "_make_cached_attn", Mock(return_value=cached))
    for path in ("fla", "fla.ops", "fla.ops.attn", "fla.ops.attn.parallel"):
        module = ModuleType(path)
        monkeypatch.setitem(sys.modules, path, module)
        if "." in path:
            parent, name = path.rsplit(".", 1)
            setattr(sys.modules[parent], name, module)
    module.parallel_attn = Mock()

    q = torch.zeros(1, 2, 1, 256)
    fake_te.attention.flash_attn_func = Mock()
    assert attention.apply_musa_attention_patch()
    fake_te.attention.flash_attn_func(q, q, q, causal=True)
    fake_te.attention.flash_attn_varlen_func = Mock()
    assert attention.apply_musa_attention_patch()
    q = q.squeeze(0)
    cu = torch.tensor([0, 2])
    fake_te.attention.flash_attn_varlen_func(q, q, q, cu, cu, 2, 2, causal=True)
    assert cached.call_count == 2
    attention._make_cached_attn.assert_called_once()
    module.parallel_attn.assert_not_called()
